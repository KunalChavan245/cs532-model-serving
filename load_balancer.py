import random
from typing import Callable, List, Optional

from config import LoadBalancingStrategy
from worker import WorkerHandle


def _default_load(w) -> int:
    return w.in_flight_requests


class LoadBalancer:
    """Routes requests to ready workers using Round Robin, JSQ, or Power of Two Choices.

    CHANGED: the gateway now routes individual *requests* into per-worker queues (each worker
    batches its own queue), and passes load_fn = queued + in-flight requests for that worker.
    """

    def __init__(self, strategy: LoadBalancingStrategy) -> None:
        self.strategy = strategy
        self._rr_index: int = 0

    def select_worker(
        self,
        workers: List[WorkerHandle],
        load_fn: Callable[[WorkerHandle], int] = _default_load,
    ) -> Optional[WorkerHandle]:
        active = [w for w in workers if w.is_ready and not w.is_draining]
        if not active:
            return None

        if len(active) == 1:
            return active[0]

        if self.strategy == LoadBalancingStrategy.ROUND_ROBIN:
            worker = active[self._rr_index % len(active)]
            self._rr_index = (self._rr_index + 1) % len(active)
            return worker

        if self.strategy == LoadBalancingStrategy.JSQ:
            loads = {w.worker_id: load_fn(w) for w in active}
            min_load = min(loads.values())
            candidates = [w for w in active if loads[w.worker_id] == min_load]
            return random.choice(candidates)

        if self.strategy == LoadBalancingStrategy.POWER_OF_TWO:
            w1, w2 = random.sample(active, 2)
            l1, l2 = load_fn(w1), load_fn(w2)
            if l1 < l2:
                return w1
            if l2 < l1:
                return w2
            return random.choice([w1, w2])

        raise ValueError(f"Unsupported load balancing strategy: {self.strategy}")


if __name__ == "__main__":
    # Standalone smoke test simulating heterogeneous workers (1 slow/backed-up, 2 fast/idle)
    from dataclasses import dataclass

    @dataclass
    class MockWorker:
        worker_id: str
        in_flight_requests: int
        is_ready: bool = True
        is_draining: bool = False

    mock_pool = [
        MockWorker("worker-0 (1-core, busy)", in_flight_requests=14),
        MockWorker("worker-1 (4-core, light)", in_flight_requests=2),
        MockWorker("worker-2 (4-core, idle)", in_flight_requests=0),
        MockWorker("worker-3 (booting)", in_flight_requests=0, is_ready=False),
    ]

    for strat in LoadBalancingStrategy:
        lb = LoadBalancer(strat)
        picks = [lb.select_worker(mock_pool).worker_id for _ in range(6)]
        print(f"\nStrategy: {strat.value}")
        for i, p in enumerate(picks, 1):
            print(f"  Pick {i}: {p}")