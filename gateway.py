import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import psutil
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from autoscaler import Autoscaler, PoolMetricsSnapshot
from batching import Batcher, PendingRequest
from config import (
    AutoscalerConfig,
    BatchingConfig,
    BatchingStrategy,
    LoadBalancingStrategy,
    SystemConfig,
)
from load_balancer import LoadBalancer
from worker import _MP_CTX, WorkerHandle

# ---------------------------------------------------------------------------------------------
# ARCHITECTURE CHANGE (the important fix)
#
# Before: one global batcher formed batches on a timer and the dispatcher pushed every batch
#   straight into a worker's unbounded mp.Queue. The backlog therefore piled up *inside the
#   worker queues as many tiny batches*, and batching never grew with load (measured at 60 rps:
#   fixed batching with max 16 averaged 2.9 requests/batch).
#
# Now: the load balancer routes each *request* to a worker's own queue (early binding, the
#   setting where RR / JSQ / power-of-two actually differ), and each worker has its own Batcher
#   and dispatch task. A batch is formed only when that worker is free, so whatever queued up
#   while it was busy goes into the next batch (up to max_batch_size). This is how Clipper and
#   Triton-style dynamic batchers behave.
# ---------------------------------------------------------------------------------------------


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    score: float
    latency_ms: float      # gateway arrival -> result (excludes HTTP)
    queue_ms: float        # NEW: gateway arrival -> dispatched to worker
    inference_ms: float
    batch_size: int
    worker_id: str


def eligible_cpus() -> List[int]:
    """Every CPU this process is allowed to run on (cgroup/cpuset aware), even if the inherited
    affinity mask is narrower.

    FIX: psutil's cpu_affinity([]) "reset" reads this process's OWN current mask, so a gateway that
    inherited the launcher's 0-11 mask got 0-11 back and the worker pool 12-19 looked unavailable.
    Asking the kernel for all CPUs works: it intersects the request with what the cgroup allows.
    """
    try:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
    except OSError:
        pass
    return sorted(os.sched_getaffinity(0))


def resolve_reserved_cpus(wanted: List[int], available: List[int]) -> List[int]:
    """Reserved cores we actually own; falls back to the lowest owned cores (same count)."""
    owned = [c for c in wanted if c in available]
    return owned if owned else sorted(available)[: max(1, len(wanted))]


def _log(msg: str) -> None:
    print(f"[gateway] {msg}", file=sys.stderr, flush=True)


def _log_task_failure(task: asyncio.Task) -> None:
    # NEW: background tasks used to die silently (server then hangs with no error)
    if not task.cancelled() and task.exception() is not None:
        _log(f"background task {task.get_name()} crashed: {task.exception()!r}")


class ServingEngine:
    """Coordinates workers, per-worker batchers, load balancer, autoscaler, and telemetry."""

    def __init__(self, cfg: SystemConfig) -> None:
        self.cfg = cfg
        self.output_queue = _MP_CTX.Queue()
        self.workers: Dict[str, WorkerHandle] = {}
        self.batchers: Dict[str, Batcher] = {}              # NEW: one batcher per worker
        self._free_events: Dict[str, asyncio.Event] = {}    # NEW: "worker can take a batch"
        self._dispatch_tasks: Dict[str, asyncio.Task] = {}  # NEW: one dispatch loop per worker
        self._worker_counter: int = 0

        self.load_balancer = LoadBalancer(cfg.load_balancer)
        self.autoscaler = Autoscaler(
            cfg=cfg.autoscaler,
            get_metrics=self._get_pool_metrics,
            scale_up_cb=self.scale_up,
            scale_down_cb=self.scale_down,
        )

        # CPU pinning pool (Linux only)
        self._free_cpus: List[int] = []
        self._all_cpus: List[int] = []
        self._fallback_cpus: List[int] = []
        self._worker_cpus: Dict[str, List[int]] = {}
        if cfg.pin_cpus and hasattr(os, "sched_getaffinity"):
            # The launcher (run_experiments) is pinned to the gateway cores and we inherit that
            # mask, so first widen it to every CPU this process may use.
            self._all_cpus = eligible_cpus()
            # FIX: inside a Slurm job (or any cpuset) CPU 0 may not belong to us; pinning to it
            # crashed the gateway with EINVAL. Use the configured reserved cores we actually own,
            # else the lowest cores we own.
            self._reserved = resolve_reserved_cpus(cfg.reserved_cpus, self._all_cpus)
            pool = cfg.worker_cpus or self._all_cpus
            self._free_cpus = sorted(c for c in pool if c in self._all_cpus and c not in self._reserved)
            if cfg.worker_cpus and not self._free_cpus:
                # FIX: fail loudly instead of silently running workers on the gateway's cores
                raise RuntimeError(f"worker_cpus {cfg.worker_cpus} not available to this process "
                                   f"(usable CPUs: {self._all_cpus}, reserved: {self._reserved})")
            # where a worker goes if the pool has no free cores left: share the pool (keeps workers
            # off the gateway's cores and on one core type), or all cores if no pool was given
            self._fallback_cpus = (list(self._free_cpus) if cfg.worker_cpus else []) or self._all_cpus

        # Active batches: batch_id -> (worker_id, list of PendingRequest)
        self._pending_batches: Dict[str, Tuple[str, List[PendingRequest]]] = {}
        # FIX: (timestamp, latency) pairs; p95 is over the last latency_window_s seconds. The old
        # "last 100 requests" window went stale after a burst (at 6 rps it took ~17 s to forget
        # burst latencies), which blocked scale-down long after the burst ended.
        self._recent_latencies: Deque[Tuple[float, float]] = deque()

        # Telemetry for evaluation
        self.cold_starts: List[Dict[str, Any]] = []
        self.time_series: List[Dict[str, Any]] = []
        self.batch_log: List[Dict[str, Any]] = []   # NEW: per-batch size/inference/padding
        self.cpu_core_seconds: float = 0.0          # allocated cores x time (the "cost")
        self.cpu_used_core_seconds: float = 0.0     # NEW: measured CPU actually used
        self.instance_seconds: float = 0.0
        self._arrivals_since_sample: int = 0
        self.total_arrived: int = 0     # NEW (demo /status): requests received since reset
        self.total_completed: int = 0   # NEW (demo /status): requests answered since reset

        self._running: bool = False
        self._tasks: List[asyncio.Task] = []

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._running = True
        if self.cfg.pin_cpus and hasattr(os, "sched_setaffinity") and self._all_cpus:
            os.sched_setaffinity(0, set(self._reserved))  # keep gateway off worker cores
        self._tasks = [
            asyncio.create_task(self._result_listener_loop(), name="result_listener"),
            asyncio.create_task(self._metrics_sampler_loop(), name="metrics_sampler"),
        ]
        for t in self._tasks:
            t.add_done_callback(_log_task_failure)

        # Spawn initial worker pool
        for threads in self.cfg.worker_threads:
            self._spawn_worker(num_threads=threads)

        # Wait until at least one worker is ready before serving
        while not any(w.is_ready for w in self.workers.values()):
            if all(w.process is not None and not w.process.is_alive() for w in self.workers.values()):
                raise RuntimeError("All workers died during startup (see stderr log)")
            await asyncio.sleep(0.1)

        self.autoscaler.start()

    async def stop(self) -> None:
        self._running = False
        await self.autoscaler.stop()

        for task in list(self._tasks) + list(self._dispatch_tasks.values()):
            task.cancel()
        self.output_queue.put(None)  # Unblock result listener

        for w in list(self.workers.values()):
            w.stop()
        self.workers.clear()

    # ------------------------------------------------------------------ pool management
    def _alloc_cpus(self, n: int) -> Tuple[Optional[List[int]], bool]:
        """Returns (cpu_ids for the worker's affinity, whether they were reserved for it)."""
        if not self.cfg.pin_cpus or not hasattr(os, "sched_setaffinity"):
            return None, False
        if len(self._free_cpus) < n:
            _log(f"WARNING: wanted {n} free cores to pin a worker, only {len(self._free_cpus)} "
                 "left -> this worker runs unpinned")
            # The gateway pinned itself to reserved_cpus and children inherit that mask, so an
            # "unpinned" worker must explicitly get its CPUs back (the shared pool, or all cores).
            return self._fallback_cpus, False
        ids, self._free_cpus = self._free_cpus[:n], self._free_cpus[n:]
        return ids, True

    def _spawn_worker(self, num_threads: int) -> WorkerHandle:
        worker_id = f"worker-{self._worker_counter}"
        self._worker_counter += 1
        cpu_ids, reserved = self._alloc_cpus(num_threads)
        handle = WorkerHandle(
            worker_id=worker_id,
            model_name=self.cfg.model_name,
            max_seq_length=self.cfg.max_seq_length,
            num_threads=num_threads,
            output_queue=self.output_queue,
            cpu_ids=cpu_ids,
        )
        self.workers[worker_id] = handle
        self.batchers[worker_id] = Batcher(self.cfg.batching, slo_latency_ms=self.cfg.slo_latency_ms)
        self._free_events[worker_id] = asyncio.Event()
        if reserved:
            self._worker_cpus[worker_id] = cpu_ids
        handle.start()
        task = asyncio.create_task(self._worker_dispatch_loop(handle), name=f"dispatch-{worker_id}")
        task.add_done_callback(_log_task_failure)
        self._dispatch_tasks[worker_id] = task
        return handle

    def _forget_worker(self, worker_id: str) -> None:
        self.workers.pop(worker_id, None)
        self.batchers.pop(worker_id, None)
        self._free_events.pop(worker_id, None)
        task = self._dispatch_tasks.pop(worker_id, None)
        if task:
            task.cancel()
        cpus = self._worker_cpus.pop(worker_id, None)
        if cpus:
            self._free_cpus = sorted(self._free_cpus + cpus)

    async def scale_up(self) -> bool:
        non_draining = [w for w in self.workers.values() if not w.is_draining]
        if len(non_draining) >= self.cfg.autoscaler.max_workers:
            return False
        self._spawn_worker(num_threads=self.cfg.default_worker_threads)
        return True

    async def scale_down(self) -> bool:
        ready = [w for w in self.workers.values() if w.is_ready and not w.is_draining]
        if len(ready) <= self.cfg.autoscaler.min_workers:
            return False
        # Drain the least-loaded ready worker
        victim = min(ready, key=self._worker_load)
        victim.is_draining = True  # LB stops routing to it; its own queue keeps being served
        asyncio.create_task(self._drain_and_remove(victim))
        return True

    async def _drain_and_remove(self, worker: WorkerHandle) -> None:
        # FIX: must also wait for the worker's own queue to empty, not just in-flight batches
        batcher = self.batchers.get(worker.worker_id)
        while worker.in_flight_requests > 0 or (batcher is not None and batcher.queue_length > 0):
            await asyncio.sleep(0.05)
        self._forget_worker(worker.worker_id)
        await asyncio.to_thread(worker.stop)

    def _fail_worker(self, worker: WorkerHandle, reason: str) -> None:
        """NEW: a worker process died -> fail its queued and in-flight requests fast."""
        _log(f"{worker.worker_id} (pid {worker.pid}) died: {reason}")
        failed: List[PendingRequest] = []
        batcher = self.batchers.get(worker.worker_id)
        if batcher:
            failed.extend(batcher.drain_all())
        for batch_id, (wid, reqs) in list(self._pending_batches.items()):
            if wid == worker.worker_id:
                failed.extend(reqs)
                self._pending_batches.pop(batch_id, None)
        for r in failed:
            if r.future and not r.future.done():
                r.future.set_exception(RuntimeError(f"{worker.worker_id} died"))
        self._forget_worker(worker.worker_id)

    def _worker_load(self, w: WorkerHandle) -> int:
        b = self.batchers.get(w.worker_id)
        return (b.queue_length if b else 0) + w.in_flight_requests

    def _recent_p95(self) -> float:
        cutoff = time.perf_counter() - self.cfg.autoscaler.latency_window_s
        while self._recent_latencies and self._recent_latencies[0][0] < cutoff:
            self._recent_latencies.popleft()
        if not self._recent_latencies:
            return 0.0
        return float(np.percentile([lat for _, lat in self._recent_latencies], 95))

    def _get_pool_metrics(self) -> PoolMetricsSnapshot:
        all_active = [w for w in self.workers.values() if not w.is_draining]
        ready = [w for w in all_active if w.is_ready]
        total_queue = sum(self._worker_load(w) for w in self.workers.values())
        return PoolMetricsSnapshot(
            total_workers=len(all_active),
            ready_workers=len(ready),
            queue_depth=total_queue,
            recent_p95_ms=self._recent_p95(),
        )

    # ------------------------------------------------------------------ request path
    async def predict(self, text: str) -> PredictResponse:
        loop = asyncio.get_running_loop()
        req = PendingRequest(
            request_id=uuid.uuid4().hex[:12],
            text=text,
            future=loop.create_future(),
        )
        self._arrivals_since_sample += 1
        self.total_arrived += 1

        worker = self.load_balancer.select_worker(list(self.workers.values()), self._worker_load)
        while worker is None:  # every worker is booting/draining (rare; e.g. right at startup)
            await asyncio.sleep(0.01)
            worker = self.load_balancer.select_worker(list(self.workers.values()), self._worker_load)

        self.batchers[worker.worker_id].enqueue(req)
        # FIX: bounded wait instead of awaiting forever
        return await asyncio.wait_for(req.future, timeout=self.cfg.request_timeout_s)

    async def _worker_dispatch_loop(self, w: WorkerHandle) -> None:
        batcher = self.batchers[w.worker_id]
        free = self._free_events[w.worker_id]
        limit = self.cfg.max_inflight_batches_per_worker

        while self._running:
            # 1. Wait until this worker is ready and below its in-flight limit ...
            while not w.is_ready or w.in_flight_batches >= limit:
                free.clear()
                await free.wait()
            # 2. ... and only THEN form the batch, so the backlog that built up while the worker
            #    was busy goes into this batch.
            batch = await batcher.get_next_batch()
            batch = [r for r in batch if r.future is not None and not r.future.done()]
            if not batch:  # every request in it already timed out
                continue

            now = time.perf_counter()
            for r in batch:
                r.dispatch_time = now
            batch_id = uuid.uuid4().hex[:12]
            self._pending_batches[batch_id] = (w.worker_id, batch)
            w.submit_batch(
                batch_id=batch_id,
                request_ids=[r.request_id for r in batch],
                texts=[r.text for r in batch],
            )

    async def _result_listener_loop(self) -> None:
        while self._running:
            msg = await asyncio.to_thread(self.output_queue.get)
            if msg is None:
                break

            msg_type = msg.get("type")
            if msg_type == "ready":
                w = self.workers.get(msg["worker_id"])
                if w:
                    w.is_ready = True
                    w.cold_start_ms = msg["cold_start_ms"]
                    self.cold_starts.append({
                        "timestamp": time.time(),
                        "worker_id": w.worker_id,
                        "num_threads": w.num_threads,
                        "cpu_ids": w.cpu_ids,
                        "affinity": msg.get("affinity"),
                        "cold_start_ms": msg["cold_start_ms"],
                    })
                    self._free_events[w.worker_id].set()
                continue

            if msg_type not in ("result", "error"):
                continue

            entry = self._pending_batches.pop(msg["batch_id"], None)
            if not entry:
                continue
            worker_id, requests = entry
            w = self.workers.get(worker_id)
            if w:
                w.mark_batch_done(msg["batch_size"])
                ev = self._free_events.get(worker_id)
                if ev:
                    ev.set()

            if msg_type == "error":
                _log(f"{worker_id} batch failed: {msg['error']}")
                for req in requests:
                    if req.future and not req.future.done():
                        req.future.set_exception(RuntimeError(msg["error"]))
                continue

            # FIX: AIMD feedback = batch *processing* time (Clipper), not end-to-end latency
            batcher = self.batchers.get(worker_id)
            if batcher:
                batcher.record_batch_latency(msg["inference_ms"], msg["batch_size"])

            now = time.perf_counter()
            self.total_completed += len(requests)
            self.batch_log.append({
                "t": time.time(),
                "worker_id": worker_id,
                "batch_size": msg["batch_size"],
                "inference_ms": msg["inference_ms"],
                "padded_len": msg.get("padded_len"),
                "padding_frac": msg.get("padding_frac"),
                "target_batch_size": batcher.current_target_batch_size if batcher else None,
            })
            for req, res in zip(requests, msg["results"]):
                lat_ms = (now - req.arrival_time) * 1000.0
                self._recent_latencies.append((now, lat_ms))
                if req.future and not req.future.done():
                    req.future.set_result(
                        PredictResponse(
                            label=res["label"],
                            score=res["score"],
                            latency_ms=round(lat_ms, 2),
                            queue_ms=round(((req.dispatch_time or now) - req.arrival_time) * 1000.0, 2),
                            inference_ms=msg["inference_ms"],
                            batch_size=msg["batch_size"],
                            worker_id=worker_id,
                        )
                    )

    async def _metrics_sampler_loop(self) -> None:
        proc_cache: Dict[int, psutil.Process] = {}
        last = time.perf_counter()
        while self._running:
            await asyncio.sleep(1.0)
            now = time.perf_counter()
            dt, last = now - last, now  # FIX: integrate over the real interval, not "1.0"

            # NEW: detect dead worker processes instead of hanging their requests
            for w in list(self.workers.values()):
                if w.process is not None and not w.process.is_alive() and not w.is_draining:
                    self._fail_worker(w, f"exit code {w.process.exitcode}")

            # Draining workers still hold their cores until stopped -> they count toward cost
            alive = list(self.workers.values())
            active = [w for w in alive if not w.is_draining]
            ready = [w for w in active if w.is_ready]

            total_threads = sum(w.num_threads for w in alive)
            self.cpu_core_seconds += total_threads * dt
            self.instance_seconds += len(alive) * dt

            cpu_pct = 0.0
            for w in alive:
                if w.pid:
                    try:
                        if w.pid not in proc_cache:
                            proc_cache[w.pid] = psutil.Process(w.pid)
                            proc_cache[w.pid].cpu_percent(interval=None)
                        else:
                            cpu_pct += proc_cache[w.pid].cpu_percent(interval=None)
                    except psutil.NoSuchProcess:
                        proc_cache.pop(w.pid, None)
            self.cpu_used_core_seconds += (cpu_pct / 100.0) * dt

            snap = self._get_pool_metrics()
            self.time_series.append({
                "timestamp": time.time(),
                "arrival_rps": round(self._arrivals_since_sample / dt, 2),  # NEW: offered load
                "active_workers": len(active),
                "ready_workers": len(ready),
                "total_threads": total_threads,
                "queue_depth": snap.queue_depth,
                "recent_p95_ms": round(snap.recent_p95_ms, 2),
                "cpu_percent": round(cpu_pct, 2),
                "target_batch_size": {wid: b.current_target_batch_size for wid, b in self.batchers.items()},
            })
            self._arrivals_since_sample = 0

    def reset_metrics(self) -> None:
        self.time_series.clear()
        self.batch_log.clear()
        self.autoscaler.events.clear()
        self._recent_latencies.clear()
        self._arrivals_since_sample = 0
        self.total_arrived = 0
        self.total_completed = 0
        self.cpu_core_seconds = 0.0
        self.cpu_used_core_seconds = 0.0
        self.instance_seconds = 0.0

    def status(self, window_s: float = 5.0) -> Dict[str, Any]:
        """NEW: light live snapshot for demo.py's dashboard (per-worker queues, recent batches)."""
        now = time.time()
        recent: List[Dict[str, Any]] = []
        for b in reversed(self.batch_log):
            if now - b["t"] > window_s:
                break
            recent.append(b)
        slots = sum((b.get("padded_len") or 0) * b["batch_size"] for b in recent)
        wasted = sum((b.get("padding_frac") or 0.0) * (b.get("padded_len") or 0) * b["batch_size"]
                     for b in recent)
        affinity = {c["worker_id"]: c.get("affinity") for c in self.cold_starts}
        workers = []
        for w in self.workers.values():
            b = self.batchers.get(w.worker_id)
            workers.append({
                "id": w.worker_id,
                "threads": w.num_threads,
                "ready": w.is_ready,
                "draining": w.is_draining,
                "queued": b.queue_length if b else 0,
                "in_flight": w.in_flight_requests,
                "target_batch": b.current_target_batch_size if b else None,
                "cores": affinity.get(w.worker_id),
            })
        return {
            "t": now,
            "arrived": self.total_arrived,
            "completed": self.total_completed,
            "recent_p95_ms": round(self._recent_p95(), 1),
            "recent_batch_size": round(float(np.mean([b["batch_size"] for b in recent])), 2) if recent else None,
            "recent_padding_frac": round(wasted / slots, 3) if slots else None,
            "workers": workers,
            "scaling_events": self.autoscaler.export_events(),
        }

    def export_metrics(self) -> Dict[str, Any]:
        return {
            "cpu_core_seconds": round(self.cpu_core_seconds, 2),
            "cpu_used_core_seconds": round(self.cpu_used_core_seconds, 2),
            "instance_seconds": round(self.instance_seconds, 2),
            "cold_starts": self.cold_starts,
            "scaling_events": self.autoscaler.export_events(),
            "time_series": self.time_series,
            "batches": self.batch_log,
        }


def _load_config_from_env() -> SystemConfig:
    raw = os.environ.get("SERVING_CONFIG_JSON")
    if not raw:
        return SystemConfig()
    data = json.loads(raw)
    defaults = SystemConfig()
    known = {
        "model_name", "max_seq_length", "slo_latency_ms", "worker_threads", "default_worker_threads",
        "load_balancer", "max_inflight_batches_per_worker", "pin_cpus", "reserved_cpus", "worker_cpus",
        "request_timeout_s", "batching_strategy", "max_batch_size", "max_wait_ms",
        "aimd_latency_budget_frac", "length_buckets", "autoscaler_enabled", "min_workers",
        "max_workers", "scale_up_queue_threshold", "scale_down_queue_threshold",
        "scale_up_latency_ms", "cooldown_s", "latency_window_s",
    }
    unknown = set(data) - known
    if unknown:  # NEW: a typo in an experiment config used to be silently ignored
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return SystemConfig(
        model_name=data.get("model_name", defaults.model_name),
        max_seq_length=data.get("max_seq_length", defaults.max_seq_length),
        slo_latency_ms=data.get("slo_latency_ms", 250.0),
        worker_threads=data.get("worker_threads", [2]),
        default_worker_threads=data.get("default_worker_threads", 2),
        load_balancer=LoadBalancingStrategy(data.get("load_balancer", "round_robin")),
        max_inflight_batches_per_worker=data.get("max_inflight_batches_per_worker", 1),
        pin_cpus=data.get("pin_cpus", False),
        reserved_cpus=data.get("reserved_cpus", [0]),
        worker_cpus=data.get("worker_cpus"),
        request_timeout_s=data.get("request_timeout_s", 60.0),
        batching=BatchingConfig(
            strategy=BatchingStrategy(data.get("batching_strategy", "none")),
            max_batch_size=data.get("max_batch_size", 16),
            max_wait_ms=data.get("max_wait_ms", 20.0),
            aimd_latency_budget_frac=data.get("aimd_latency_budget_frac", 0.5),
            length_buckets=data.get("length_buckets", [64, 192, 512]),
        ),
        autoscaler=AutoscalerConfig(
            enabled=data.get("autoscaler_enabled", False),
            min_workers=data.get("min_workers", 1),
            max_workers=data.get("max_workers", 4),
            scale_up_queue_threshold=data.get("scale_up_queue_threshold", 12),
            scale_down_queue_threshold=data.get("scale_down_queue_threshold", 2),
            scale_up_latency_ms=data.get("scale_up_latency_ms", 200.0),
            cooldown_s=data.get("cooldown_s", 8.0),
            latency_window_s=data.get("latency_window_s", 5.0),
        ),
    )


engine: Optional[ServingEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    cfg = _load_config_from_env()
    engine = ServingEngine(cfg)
    await engine.start()
    yield
    await engine.stop()


app = FastAPI(title="DistilBERT Model Serving Gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    snap = engine._get_pool_metrics()
    return {
        "status": "ok" if snap.ready_workers > 0 else "starting",
        "ready_workers": snap.ready_workers,
        "total_workers": snap.total_workers,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    try:
        return await engine.predict(req.text)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request timed out in gateway")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/status")
async def status():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine.status()


@app.get("/metrics")
async def metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine.export_metrics()


@app.post("/metrics/reset")
async def reset_metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    engine.reset_metrics()
    return {"status": "reset"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    # Pass the app object (not "gateway:app") so the module isn't imported a second time
    # FIX: keep idle connections open longer than the client keeps them (httpx: 5 s by default,
    # load generator: 2 s). With both at 5 s, the client occasionally reused a connection at the
    # instant the server closed it -> httpx.ReadError (crashed the full run at 65/177).
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_keep_alive=30)
