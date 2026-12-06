import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from config import BatchingConfig, BatchingStrategy


@dataclass
class PendingRequest:
    request_id: str
    text: str
    arrival_time: float = field(default_factory=time.perf_counter)
    future: Optional[asyncio.Future] = None
    dispatch_time: Optional[float] = None  # NEW: set when the batch is sent to a worker

    @property
    def est_tokens(self) -> int:
        # Fast heuristic (~4 chars per token) to avoid running the tokenizer on the gateway
        return max(1, len(self.text) // 4)


class Batcher:
    """Async request batcher supporting none, fixed, Clipper AIMD, and length-aware modes."""

    def __init__(self, cfg: BatchingConfig, slo_latency_ms: float) -> None:
        self.cfg = cfg
        self.slo_latency_ms = slo_latency_ms

        self._queue: Deque[PendingRequest] = deque()
        self._buckets: Dict[int, Deque[PendingRequest]] = {}
        self._bucket_edges: List[int] = sorted(cfg.length_buckets) + [10**9]
        for idx in range(len(self._bucket_edges)):
            self._buckets[idx] = deque()

        self._new_item_event = asyncio.Event()
        # FIX: AIMD now respects max_batch_size (it used to grow to aimd_max_batch=32 even when
        # the experiment config said max_batch_size=16).
        self._aimd_cap: int = min(cfg.aimd_max_batch, cfg.max_batch_size)
        self._target_batch_size: int = (
            min(cfg.aimd_initial_batch, self._aimd_cap)
            if cfg.strategy == BatchingStrategy.ADAPTIVE
            else cfg.max_batch_size
        )
        # Batch *processing* latency budget used by AIMD (Clipper section 4.3.1)
        self.processing_budget_ms: float = slo_latency_ms * cfg.aimd_latency_budget_frac

    @property
    def queue_length(self) -> int:
        if self.cfg.strategy == BatchingStrategy.LENGTH_AWARE:
            return sum(len(q) for q in self._buckets.values())
        return len(self._queue)

    @property
    def current_target_batch_size(self) -> int:
        if self.cfg.strategy == BatchingStrategy.NONE:
            return 1
        return self._target_batch_size

    def _bucket_index(self, est_tokens: int) -> int:
        for idx, edge in enumerate(self._bucket_edges):
            if est_tokens <= edge:
                return idx
        return len(self._bucket_edges) - 1

    def enqueue(self, req: PendingRequest) -> None:
        if self.cfg.strategy == BatchingStrategy.LENGTH_AWARE:
            b_idx = self._bucket_index(req.est_tokens)
            self._buckets[b_idx].append(req)
        else:
            self._queue.append(req)
        self._new_item_event.set()

    def drain_all(self) -> List[PendingRequest]:
        """Remove and return every queued request (used when a worker dies)."""
        out: List[PendingRequest] = list(self._queue)
        self._queue.clear()
        for q in self._buckets.values():
            out.extend(q)
            q.clear()
        return out

    def record_batch_latency(self, processing_ms: float, batch_size: int) -> None:
        """Clipper AIMD feedback hook called when a batch finishes.

        FIX: feed the batch's *processing* (inference) time, not the worst end-to-end request
        latency. End-to-end latency includes queueing, so under overload the old version kept
        halving the batch size -> lower throughput -> more queueing -> collapse to batch size 1
        (measured: avg batch 1.6, p50 1.7 s at 60 rps).
        """
        if self.cfg.strategy != BatchingStrategy.ADAPTIVE:
            return

        if processing_ms <= self.processing_budget_ms:
            # Additive Increase -- only when the batch was actually full; growing the target while
            # batches are flushed half-empty by the timeout says nothing about the larger size.
            if batch_size >= self._target_batch_size:
                self._target_batch_size = min(
                    self._aimd_cap,
                    self._target_batch_size + self.cfg.aimd_add_step,
                )
        else:
            # Multiplicative Decrease
            decayed = int(self._target_batch_size * self.cfg.aimd_mul_decay)
            self._target_batch_size = max(self.cfg.aimd_min_batch, decayed)

    async def get_next_batch(self) -> List[PendingRequest]:
        """Blocks until a batch is ready according to the configured strategy."""
        if self.cfg.strategy == BatchingStrategy.NONE:
            return await self._get_single()
        if self.cfg.strategy == BatchingStrategy.LENGTH_AWARE:
            return await self._get_length_aware_batch()
        return await self._get_fifo_batch()

    async def _get_single(self) -> List[PendingRequest]:
        while not self._queue:
            self._new_item_event.clear()
            await self._new_item_event.wait()
        return [self._queue.popleft()]

    async def _get_fifo_batch(self) -> List[PendingRequest]:
        """Handles both FIXED and ADAPTIVE (AIMD) strategies."""
        max_wait_s = self.cfg.max_wait_ms / 1000.0

        while True:
            if not self._queue:
                self._new_item_event.clear()
                await self._new_item_event.wait()
                continue

            target = self.current_target_batch_size
            oldest = self._queue[0]
            elapsed = time.perf_counter() - oldest.arrival_time

            if len(self._queue) >= target or elapsed >= max_wait_s:
                batch: List[PendingRequest] = []
                for _ in range(min(target, len(self._queue))):
                    batch.append(self._queue.popleft())
                return batch

            remaining = max(0.0, max_wait_s - elapsed)
            self._new_item_event.clear()
            try:
                await asyncio.wait_for(self._new_item_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass

    async def _get_length_aware_batch(self) -> List[PendingRequest]:
        """Flushes whichever length bucket hits max_batch_size or max_wait_ms first."""
        max_wait_s = self.cfg.max_wait_ms / 1000.0
        target = self.cfg.max_batch_size

        while True:
            now = time.perf_counter()
            ready_bucket: Optional[int] = None
            ready_head_time: float = float("inf")
            min_remaining: Optional[float] = None

            # FIX: the old loop flushed the FIRST ready bucket in index order, so under sustained
            # load the short-text bucket was always ready and long texts could starve. Now the
            # ready bucket whose head request is oldest wins.
            for b_idx, q in self._buckets.items():
                if not q:
                    continue
                elapsed = now - q[0].arrival_time
                if len(q) >= target or elapsed >= max_wait_s:
                    if q[0].arrival_time < ready_head_time:
                        ready_bucket, ready_head_time = b_idx, q[0].arrival_time
                    continue
                rem = max(0.0, max_wait_s - elapsed)
                if min_remaining is None or rem < min_remaining:
                    min_remaining = rem

            if ready_bucket is not None:
                q = self._buckets[ready_bucket]
                batch: List[PendingRequest] = []
                for _ in range(min(target, len(q))):
                    batch.append(q.popleft())
                return batch

            self._new_item_event.clear()
            if min_remaining is None:
                await self._new_item_event.wait()
            else:
                try:
                    await asyncio.wait_for(self._new_item_event.wait(), timeout=min_remaining)
                except asyncio.TimeoutError:
                    pass


if __name__ == "__main__":
    async def _smoke_test() -> None:
        # 1. Test Length-Aware bucketing
        cfg = BatchingConfig(
            strategy=BatchingStrategy.LENGTH_AWARE,
            max_batch_size=2,
            max_wait_ms=30.0,
            length_buckets=[20, 100],
        )
        batcher = Batcher(cfg, slo_latency_ms=250.0)
        batcher.enqueue(PendingRequest("r1", "Short good movie."))
        batcher.enqueue(PendingRequest("r2", "A" * 300))  # Medium bucket
        batcher.enqueue(PendingRequest("r3", "Another short one."))

        b1 = await batcher.get_next_batch()
        print("Length-aware batch 1 (expect r1, r3):", [r.request_id for r in b1])
        b2 = await batcher.get_next_batch()
        print("Length-aware batch 2 (expect r2):", [r.request_id for r in b2])

        # 2. Test Clipper AIMD adaptation (budget = 0.5 * 200 ms SLO = 100 ms processing time)
        aimd_cfg = BatchingConfig(
            strategy=BatchingStrategy.ADAPTIVE,
            max_batch_size=16,
            aimd_initial_batch=4,
            aimd_add_step=1,
            aimd_mul_decay=0.9,
        )
        aimd = Batcher(aimd_cfg, slo_latency_ms=200.0)
        aimd.record_batch_latency(60.0, batch_size=4)   # full + fast -> 5
        aimd.record_batch_latency(70.0, batch_size=5)   # full + fast -> 6
        aimd.record_batch_latency(40.0, batch_size=2)   # half-empty timeout flush -> stays 6
        print("AIMD after 2 full fast batches + 1 partial (expect 6):", aimd.current_target_batch_size)
        aimd.record_batch_latency(130.0, batch_size=6)  # over budget -> int(6*0.9) = 5
        print("AIMD after 1 slow batch (expect 5):", aimd.current_target_batch_size)
        for _ in range(40):
            aimd.record_batch_latency(10.0, batch_size=aimd.current_target_batch_size)
        print("AIMD capped at max_batch_size (expect 16):", aimd.current_target_batch_size)

        # 3. Length-aware must not starve a long request when the short bucket is always full
        la = Batcher(BatchingConfig(strategy=BatchingStrategy.LENGTH_AWARE, max_batch_size=2,
                                    max_wait_ms=5.0, length_buckets=[20, 100]), slo_latency_ms=250.0)
        la.enqueue(PendingRequest("long", "B" * 300))
        await asyncio.sleep(0.01)                       # long request is now past max_wait
        for i in range(4):
            la.enqueue(PendingRequest(f"s{i}", "short text"))
        b = await la.get_next_batch()
        print("Oldest ready bucket flushed first (expect ['long']):", [r.request_id for r in b])

    asyncio.run(_smoke_test())