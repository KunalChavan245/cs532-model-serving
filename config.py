from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class BatchingStrategy(str, Enum):
    NONE = "none"
    FIXED = "fixed"
    ADAPTIVE = "adaptive"          # Clipper AIMD + max wait timeout
    LENGTH_AWARE = "length_aware"  # Bucket by token/char length


class LoadBalancingStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    JSQ = "jsq"                    # Join Shortest Queue
    POWER_OF_TWO = "power_of_two"  # Sample 2 workers, pick shorter queue


@dataclass
class BatchingConfig:
    strategy: BatchingStrategy = BatchingStrategy.NONE
    max_batch_size: int = 16       # Hard cap for ALL strategies (AIMD included)
    max_wait_ms: float = 20.0      # Max time a request waits to form a batch
    # Clipper AIMD parameters.
    # FIX: Clipper adapts on *batch evaluation* latency (not end-to-end latency, which includes
    # queueing) and backs off by 10%, not 50%. The processing budget is a fraction of the
    # end-to-end SLO because a request can wait for one in-progress batch and then run in its own.
    aimd_initial_batch: int = 2
    aimd_min_batch: int = 1
    aimd_max_batch: int = 32
    aimd_add_step: int = 1
    aimd_mul_decay: float = 0.9
    aimd_latency_budget_frac: float = 0.5
    # Length-aware bucketing (estimated tokens, ~4 chars/token). Anything above the last edge
    # goes in its own bucket; those inputs are all truncated to max_seq_length anyway.
    length_buckets: List[int] = field(default_factory=lambda: [64, 192, 512])


@dataclass
class AutoscalerConfig:
    enabled: bool = False
    min_workers: int = 1
    max_workers: int = 4
    check_interval_s: float = 1.0
    scale_up_queue_threshold: int = 12
    scale_down_queue_threshold: int = 2
    scale_up_latency_ms: float = 200.0
    cooldown_s: float = 8.0        # Prevents thrashing during cold starts
    latency_window_s: float = 5.0  # NEW: p95 is computed over this sliding time window


@dataclass
class SystemConfig:
    # NEW: overridable from SERVING_CONFIG_JSON (e.g. a local path for offline testing)
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    max_seq_length: int = 512
    slo_latency_ms: float = 250.0  # Target latency for SLO attainment
    # Worker pool setup: list length = initial worker count, values = CPU threads per worker
    # Example heterogeneous setup: [4, 2, 1, 1]
    worker_threads: List[int] = field(default_factory=lambda: [2])
    default_worker_threads: int = 2
    load_balancer: LoadBalancingStrategy = LoadBalancingStrategy.ROUND_ROBIN
    batching: BatchingConfig = field(default_factory=BatchingConfig)
    autoscaler: AutoscalerConfig = field(default_factory=AutoscalerConfig)
    # NEW: a worker is "busy" while it has this many batches outstanding. With 1, the next
    # batch is formed only when the worker frees up, so backlog turns into bigger batches.
    max_inflight_batches_per_worker: int = 1
    # NEW: pin each worker to its own cores (Linux only). Cores in reserved_cpus are left for
    # the gateway + load generator. Needed for a fair heterogeneous load-balancing experiment.
    pin_cpus: bool = False
    reserved_cpus: List[int] = field(default_factory=lambda: [0])
    # NEW: pool of cores workers are pinned to (default: every core except reserved_cpus).
    # On hybrid Intel CPUs use only one core type, e.g. the E-cores, so "1 thread" always
    # means the same speed and never a hyperthread sibling of another worker's core.
    worker_cpus: Optional[List[int]] = None
    request_timeout_s: float = 60.0  # NEW: never hang a client forever if a worker dies
    host: str = "127.0.0.1"
    port: int = 8000


def parse_cpu_list(spec: str) -> List[int]:
    """'12-19' -> [12..19]; '0-3,8,10-11' -> [0,1,2,3,8,10,11] (same syntax as taskset/lscpu)."""
    cpus: List[int] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))
