# What changed and why (review before running experiments)

Measured on a 2-core sandbox with a same-architecture DistilBERT stand-in (66,955,010 params,
random weights), so absolute numbers will differ on your machines; the *direction* will not.

## Must-fix (these would have invalidated results)

| # | File | Problem | Fix | Measured effect @ 60 rps, 1 worker |
|---|------|---------|-----|---|
| 1 | gateway.py | Batches were formed on a 20 ms timer and pushed straight into the worker's unbounded `mp.Queue`, so the backlog piled up as many tiny batches and batch size never grew with load. | Per-worker queues + per-worker batcher; a batch is formed only when that worker is free (`max_inflight_batches_per_worker=1`). LB now routes *requests*. | fixed-16: avg batch 2.9 → 5.3, p99 543 → 272 ms, SLO 33% → 98% |
| 2 | batching.py | AIMD fed back *end-to-end* latency (includes queueing) and halved on a miss, so overload → smaller batches → more queueing → collapse to batch 1. | Feed batch *processing* time vs a budget (0.5 × SLO), back off 10% (Clipper §4.3.1), only grow on full batches, cap at `max_batch_size`. | adaptive: avg batch 1.6 → 4.9, p50 1707 → 92 ms, SLO 29% → 99% |
| 3 | run_experiments.py | One gateway reused for all 3 repeats: autoscaled workers, AIMD state and the latency window leaked from run 1 into runs 2–3. | Fresh gateway per run. | — |
| 4 | run_experiments.py | Single low rate per experiment (exp1 at 14 rps ≈ 30% of batch-1 capacity). At that load batching can only add latency. | Load sweeps as multiples of measured capacity (`profile_model.py` prints them). Plot latency/goodput vs offered load. | at 14 rps: fixed batching p50 28 → 48 ms vs no batching (worse), at 60 rps: far better |
| 5 | load_generator.py | SLO attainment divided by *successful* requests only, so timeouts/errors inflated it under overload. | Failures count as misses. | — |
| 6 | load_generator.py | Azure replay took a raw 60 s slice and could only thin it; a sparse slice silently replayed at a lower rate than requested. | Compress a 30 min source window into the run, rescale per-bin rates to the target mean, Poisson arrivals per bin. Picks the burstiest window unless `azure_offset_s` is given. | synthetic trace: asked 26 rps → old gave 1.4, new 25.7 |
| 7 | req.txt | Wrong project (SAM3/geospatial + CUDA). Missing fastapi, uvicorn, httpx, psutil, datasets. | New `requirements.txt` (CPU torch). | — |

## Should-fix (robustness / measurement quality)

- **Length-aware starvation**: flushed the first ready bucket in index order → long texts could starve under load. Now the ready bucket with the oldest head wins.
- **Latency measured from scheduled send time** (open-loop, no coordinated omission); `send_lag_ms` shows if the load generator itself is the bottleneck. Requests in the first 2 s are excluded as warmup.
- **Throughput** = completions inside the window per second (old version divided by elapsed time including the drain tail). Added **goodput** (SLO-meeting req/s) — the best single ranking metric.
- **Worker crash** used to hang every queued request until the client timeout. Now: worker catches inference errors; dead processes are detected within ~1 s and their requests fail fast (tested by `kill -9` on a worker mid-load: 2 requests failed, the rest went to the surviving worker).
- **Autoscaler p95 window** was "last 100 requests" → stale after a burst at low rates, blocking scale-down. Now a 5 s time window.
- **CPU pinning** (`pin_cpus`, Linux): without it, the [4, 2, 1]-thread workers share every core with each other, the gateway and the load generator, so exp3 measures OS scheduling. Needs 4+2+1+1 = 8 cores; otherwise use e.g. [2, 1, 1].
- **gateway stderr** went to an unread PIPE (could block once 64 KB of logs accumulate); now per-run log files in `results/logs/`.
- **Config typos** (e.g. `worker_thread`) were silently ignored → now an error.
- New telemetry: `queue_ms` per request, per-batch padding waste, measured CPU core-seconds, arrival rate in the time series.
- exp4 gains a `static_4w` baseline (cost vs latency trade-off), runs 90 s to show scale-down.
- Plots: latency/goodput/SLO vs offered load; no dual y-axis; color + marker per strategy.

## How to run

See `RUNNING.md`.

## Settings tuned after profiling on the target laptop (Intel hybrid, workers on E-cores 12-19)

`profile_model.py` on 2 E-cores: SST-2 throughput peaks at batch 2 (37 req/s vs 27.6 at batch 1) and
falls *below* batch 1 from batch 8 up (padding to the longest sentence outweighs the gain); IMDb
batching only hurts (5.7 req/s at batch 1 → 1.8 at batch ≥ 4, every batch padded to 512 tokens).
- exp1: added `fixed_bs4` (fixed batching, cap 4) next to `fixed` (cap 16) — hand-tuned cap vs AIMD.
- exp2: SLO 400 → 1000 ms (a single 512-token review takes ~550 ms on an E-core).
- exp3: batch cap 8 → 4, so latency differences come from routing rather than oversized batches.
- Run order: repeats are now the outer loop within each experiment, with configs shuffled per round
  (fixed seed), so slow drift such as a laptop warming up is spread over all strategies instead of
  landing on whichever runs last. Results are saved after every run.
- exp1 plot adds throughput and average batch size panels.
- Robustness for long runs: gateway keeps idle connections 30 s (client 2 s), removing a keep-alive
  race that crashed one full run; /metrics calls use a fresh connection with retries; a failed run
  is retried once and then skipped instead of aborting the suite; `--resume` continues an
  interrupted suite, skipping runs that already have results.
- Plots mark client-limited points (load generator > 1 s behind schedule) with hollow markers.
