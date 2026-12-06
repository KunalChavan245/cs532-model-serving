import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

from config import AutoscalerConfig


@dataclass
class ScalingEvent:
    timestamp: float
    action: str              # "scale_up" | "scale_down"
    reason: str
    workers_before: int
    workers_after: int
    queue_depth: int
    recent_latency_ms: float


@dataclass
class PoolMetricsSnapshot:
    total_workers: int       # Ready + booting (non-draining)
    ready_workers: int
    queue_depth: int         # Batcher queue + worker in-flight requests
    recent_p95_ms: float     # Recent window p95 latency


class Autoscaler:
    """Queue- and latency-driven autoscaler with cooldown and event logging."""

    def __init__(
        self,
        cfg: AutoscalerConfig,
        get_metrics: Callable[[], PoolMetricsSnapshot],
        scale_up_cb: Callable[[], Awaitable[bool]],
        scale_down_cb: Callable[[], Awaitable[bool]],
    ) -> None:
        self.cfg = cfg
        self._get_metrics = get_metrics
        self._scale_up_cb = scale_up_cb
        self._scale_down_cb = scale_down_cb

        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self._last_scale_time: float = 0.0
        self.events: List[ScalingEvent] = []

    def start(self) -> None:
        if not self.cfg.enabled or self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.cfg.check_interval_s)
            await self.evaluate_once()

    async def evaluate_once(self) -> Optional[ScalingEvent]:
        """Evaluates metrics once and triggers at most one scaling action."""
        now = time.perf_counter()
        if (now - self._last_scale_time) < self.cfg.cooldown_s:
            return None

        snap = self._get_metrics()

        # 1. Check scale-up conditions
        high_queue = snap.queue_depth >= self.cfg.scale_up_queue_threshold
        high_latency = snap.recent_p95_ms >= self.cfg.scale_up_latency_ms

        if (high_queue or high_latency) and snap.total_workers < self.cfg.max_workers:
            reason = (
                f"queue={snap.queue_depth}>={self.cfg.scale_up_queue_threshold}"
                if high_queue
                else f"p95={snap.recent_p95_ms:.1f}ms>={self.cfg.scale_up_latency_ms}ms"
            )
            ok = await self._scale_up_cb()
            if ok:
                self._last_scale_time = now
                event = ScalingEvent(
                    timestamp=time.time(),
                    action="scale_up",
                    reason=reason,
                    workers_before=snap.total_workers,
                    workers_after=snap.total_workers + 1,
                    queue_depth=snap.queue_depth,
                    recent_latency_ms=round(snap.recent_p95_ms, 2),
                )
                self.events.append(event)
                return event

        # 2. Check scale-down conditions (with hysteresis on latency)
        low_queue = snap.queue_depth <= self.cfg.scale_down_queue_threshold
        low_latency = snap.recent_p95_ms < (self.cfg.scale_up_latency_ms * 0.6)

        if low_queue and low_latency and snap.total_workers > self.cfg.min_workers:
            reason = f"queue={snap.queue_depth}<={self.cfg.scale_down_queue_threshold}"
            ok = await self._scale_down_cb()
            if ok:
                self._last_scale_time = now
                event = ScalingEvent(
                    timestamp=time.time(),
                    action="scale_down",
                    reason=reason,
                    workers_before=snap.total_workers,
                    workers_after=snap.total_workers - 1,
                    queue_depth=snap.queue_depth,
                    recent_latency_ms=round(snap.recent_p95_ms, 2),
                )
                self.events.append(event)
                return event

        return None

    def export_events(self) -> List[Dict]:
        return [
            {
                "timestamp": e.timestamp,
                "action": e.action,
                "reason": e.reason,
                "workers_before": e.workers_before,
                "workers_after": e.workers_after,
                "queue_depth": e.queue_depth,
                "recent_latency_ms": e.recent_latency_ms,
            }
            for e in self.events
        ]


if __name__ == "__main__":
    async def _smoke_test() -> None:
        state = {"workers": 1, "queue": 0, "p95": 40.0}

        async def up() -> bool:
            state["workers"] += 1
            return True

        async def down() -> bool:
            state["workers"] -= 1
            return True

        cfg = AutoscalerConfig(
            enabled=True,
            min_workers=1,
            max_workers=3,
            check_interval_s=0.1,
            scale_up_queue_threshold=10,
            scale_down_queue_threshold=2,
            scale_up_latency_ms=200.0,
            cooldown_s=0.5,
        )
        scaler = Autoscaler(
            cfg=cfg,
            get_metrics=lambda: PoolMetricsSnapshot(
                total_workers=state["workers"],
                ready_workers=state["workers"],
                queue_depth=state["queue"],
                recent_p95_ms=state["p95"],
            ),
            scale_up_cb=up,
            scale_down_cb=down,
        )

        # Simulate traffic spike
        state["queue"] = 18
        ev1 = await scaler.evaluate_once()
        print("Spike event:", ev1)

        # Immediate re-check should be blocked by cooldown
        ev_blocked = await scaler.evaluate_once()
        print("During cooldown (expect None):", ev_blocked)

        # Wait past cooldown, simulate traffic drop
        await asyncio.sleep(0.55)
        state["queue"] = 1
        state["p95"] = 50.0
        ev2 = await scaler.evaluate_once()
        print("Scale-down event:", ev2)

    asyncio.run(_smoke_test())