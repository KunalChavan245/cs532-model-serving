import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Use 'spawn' to guarantee clean OpenMP/PyTorch thread isolation per worker
_MP_CTX = mp.get_context("spawn")


def _worker_loop(
    worker_id: str,
    model_name: str,
    max_seq_length: int,
    num_threads: int,
    input_queue: mp.Queue,
    output_queue: mp.Queue,
    cpu_ids: Optional[List[int]] = None,
) -> None:
    """Entry point for each isolated DistilBERT worker process."""
    t_start = time.perf_counter()

    # NEW: pin this process to its own cores (Linux only). Without pinning, a "1-thread" and a
    # "4-thread" worker still share all cores with each other, the gateway and the load generator,
    # so the heterogeneous load-balancing experiment measures OS scheduling noise.
    if cpu_ids and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_ids))
    pinned_to = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None

    # 1. Pin CPU threads BEFORE importing torch
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)

    # 2. Load tokenizer and model on CPU
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    id2label = model.config.id2label

    # 3. Warmup pass so first real request isn't penalized by lazy init
    with torch.inference_mode():
        dummy = tokenizer(["warmup text"], padding=True, truncation=True, return_tensors="pt")
        _ = model(**dummy)

    cold_start_ms = (time.perf_counter() - t_start) * 1000.0
    output_queue.put({
        "type": "ready",
        "worker_id": worker_id,
        "pid": os.getpid(),
        "num_threads": num_threads,
        "affinity": pinned_to,  # NEW: cores the worker ACTUALLY runs on (verified, not requested)
        "cold_start_ms": round(cold_start_ms, 2),
    })

    # 4. Main inference loop
    while True:
        task: Optional[Tuple[str, List[str], List[str]]] = input_queue.get()
        if task is None:  # Poison pill for graceful shutdown
            break

        batch_id, request_ids, texts = task
        t_infer = time.perf_counter()

        # FIX: an exception used to kill the worker silently, leaving every queued client hanging
        # until its HTTP timeout. Now the batch fails fast and the worker keeps serving.
        try:
            inputs = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )
            padded_len = int(inputs["input_ids"].shape[1])
            real_tokens = int(inputs["attention_mask"].sum())
            with torch.inference_mode():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                scores, pred_ids = torch.max(probs, dim=-1)
        except Exception as exc:  # noqa: BLE001
            output_queue.put({
                "type": "error",
                "worker_id": worker_id,
                "batch_id": batch_id,
                "request_ids": request_ids,
                "batch_size": len(texts),
                "error": repr(exc),
            })
            continue

        inference_ms = (time.perf_counter() - t_infer) * 1000.0

        results = [
            {"label": id2label[int(pid)], "score": round(float(sc), 4)}
            for pid, sc in zip(pred_ids.tolist(), scores.tolist())
        ]

        output_queue.put({
            "type": "result",
            "worker_id": worker_id,
            "batch_id": batch_id,
            "request_ids": request_ids,
            "results": results,
            "batch_size": len(texts),
            "inference_ms": round(inference_ms, 2),
            # NEW: padding waste = share of computed token slots that were [PAD]. This is the
            # number that explains why length-aware batching helps (or doesn't).
            "padded_len": padded_len,
            "padding_frac": round(1.0 - real_tokens / (padded_len * len(texts)), 4),
        })


@dataclass
class WorkerHandle:
    """Gateway-side handle for managing a single worker process and its queue."""
    worker_id: str
    model_name: str
    max_seq_length: int
    num_threads: int
    output_queue: Any  # Shared mp.Queue back to gateway
    cpu_ids: Optional[List[int]] = None
    input_queue: Any = field(default_factory=_MP_CTX.Queue)
    process: Optional[mp.Process] = None
    pid: Optional[int] = None
    is_ready: bool = False
    is_draining: bool = False
    cold_start_ms: float = 0.0
    in_flight_requests: int = 0
    in_flight_batches: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    def start(self) -> None:
        self.process = _MP_CTX.Process(
            target=_worker_loop,
            args=(
                self.worker_id,
                self.model_name,
                self.max_seq_length,
                self.num_threads,
                self.input_queue,
                self.output_queue,
                self.cpu_ids,
            ),
            daemon=True,
        )
        self.process.start()
        self.pid = self.process.pid

    def submit_batch(self, batch_id: str, request_ids: List[str], texts: List[str]) -> None:
        self.in_flight_requests += len(request_ids)
        self.in_flight_batches += 1
        self.input_queue.put((batch_id, request_ids, texts))

    def mark_batch_done(self, batch_size: int) -> None:
        self.in_flight_requests = max(0, self.in_flight_requests - batch_size)
        self.in_flight_batches = max(0, self.in_flight_batches - 1)

    def stop(self, timeout: float = 5.0) -> None:
        self.is_draining = True
        if self.process and self.process.is_alive():
            self.input_queue.put(None)
            self.process.join(timeout=timeout)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()


if __name__ == "__main__":
    # Quick standalone smoke test
    from config import SystemConfig

    cfg = SystemConfig()
    out_q = _MP_CTX.Queue()
    worker = WorkerHandle(
        worker_id="worker-0",
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        num_threads=2,
        output_queue=out_q,
    )
    print("Starting worker...")
    worker.start()

    ready_msg = out_q.get()
    print(f"Worker ready: {ready_msg}")

    worker.submit_batch(
        batch_id="b-1",
        request_ids=["r-1", "r-2"],
        texts=[
            "This movie was an absolute masterpiece!",
            "Terrible pacing and boring dialogue.",
        ],
    )
    res = out_q.get()
    print(f"Inference result: {res}")

    worker.stop()
    print("Worker stopped cleanly.")