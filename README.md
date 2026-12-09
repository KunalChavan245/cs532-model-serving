# Efficient CPU Model Serving for Text Classification

**COMPSCI 532 (Systems for Data Science), UMass Amherst — course project**

A small model-serving system for sentiment classification with a pretrained
DistilBERT (fine-tuned on SST-2), built to study **how to serve many concurrent
requests efficiently on CPUs**. No training: the focus is batching, load balancing
and autoscaling, and how each trades latency against throughput and cost.

- **Model:** [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
- **Stack:** Python, FastAPI + uvicorn, PyTorch, Hugging Face Transformers, `multiprocessing`
- **Hardware:** CPU only — no GPU or cluster required

---

## Architecture

```mermaid
flowchart LR
    LG["Load generator<br/>open-loop: constant / Poisson /<br/>bursty / Azure trace"] -->|HTTP POST /predict| GW
    subgraph GW["Gateway (FastAPI)"]
        LB["Load balancer<br/>RR / JSQ / Power-of-2"]
        Q1["Queue + batcher<br/>worker 0"]
        Q2["Queue + batcher<br/>worker 1"]
        QN["Queue + batcher<br/>worker N"]
        AS["Autoscaler<br/>queue depth / p95"]
        LB --> Q1 & Q2 & QN
    end
    Q1 -->|batch when worker is free| W1["Worker process 0<br/>DistilBERT, k threads<br/>pinned cores"]
    Q2 --> W2["Worker process 1"]
    QN --> WN["Worker process N"]
    AS -. spawn / drain .-> W1 & W2 & WN
```

1. The **load generator** sends requests on a fixed schedule (open loop), so a slow
   server cannot slow the arrivals down and hide its own queueing.
2. The **load balancer** assigns each request to one worker's queue.
3. Each worker has its own **batcher**. A batch is formed only when that worker
   becomes free, so requests that pile up while it is busy are served together
   (up to the batch-size cap).
4. **Workers** are separate processes, each with its own copy of the model, a fixed
   number of PyTorch threads, and (on Linux) their own pinned CPU cores.
5. The **autoscaler** adds a worker when the queue or recent p95 latency is high,
   and drains one when both are low, with a cooldown between actions.

## What we compare

| Dimension | Strategies |
|---|---|
| **Batching** | none · fixed size (+ timeout) · adaptive (Clipper-style AIMD on batch processing time) · length-aware (bucket by text length) |
| **Load balancing** | round robin · join shortest queue (JSQ) · power of two choices |
| **Autoscaling** | static 1 worker · autoscaled 1→4 workers · static 4 workers |

### Experiments

| # | Question | Setup | Traffic |
|---|---|---|---|
| 1 | How does each batching strategy trade latency for throughput? | 1 worker × 2 threads; load sweep from 0.25× to 2× measured capacity | SST-2, Poisson |
| 2 | Does grouping similar-length texts reduce padding waste? | 1 worker; fixed vs length-aware vs none | 50/50 SST-2 + IMDb, Poisson |
| 3 | Which load balancer copes with unequal workers? | 3 workers with 4 / 2 / 1 threads, each on its own cores | SST-2, Poisson |
| 4 | Can autoscaling follow a traffic spike at lower cost? | static 1w vs autoscaled 1→4 vs static 4w | bursty (low → spike → low) and the Azure Functions 2021 trace |

Each configuration is repeated 3 times with fresh gateway state; plots show the mean with ±1 std error bars.

### Metrics

| Metric | Definition |
|---|---|
| Throughput | successful completions per second inside the measurement window |
| **Goodput** | requests per second that met the latency SLO |
| p50 / p95 / p99 | end-to-end latency, measured from each request's *scheduled* send time |
| SLO attainment | % of all requests (failures count as misses) under the latency target |
| Cost | allocated core-seconds (and measured CPU core-seconds) per 1,000 requests |
| Padding waste | share of computed token slots that were `[PAD]` |

---

## Repository layout

| File | Purpose |
|---|---|
| `gateway.py` | FastAPI gateway: routing, per-worker batching and dispatch, telemetry, worker failure handling |
| `worker.py` | Worker process: loads DistilBERT, runs batched inference, reports latency and padding |
| `batching.py` | Batchers: none, fixed, adaptive (AIMD), length-aware |
| `load_balancer.py` | Round robin, JSQ, power of two choices |
| `autoscaler.py` | Queue/latency-driven autoscaler with cooldown and event log |
| `config.py` | All tunables (batch caps, SLOs, thresholds, CPU pinning) |
| `load_generator.py` | Open-loop load generator; SST-2 / IMDb / mixed texts; constant, Poisson, bursty, Azure-trace arrivals |
| `profile_model.py` | Latency and throughput vs batch size; measures the capacity used to set experiment rates |
| `run_experiments.py` | Runs all experiments (`--only`, `--quick`, `--dry-run`, CPU-pool options) |
| `plot_results.py` | Figures in `results/plots/` |
| `run_all.sh` | One-command pipeline: profile → experiments → plots |
| `demo.py` | Live demo with a terminal dashboard (batching, load balancing, autoscaling) |
| `DEMO.md` | **Demo guide**: setup, talk track, likely questions, backup recording |
| `unity_job.sbatch` | Slurm job for the UMass Unity cluster |
| `RUNNING.md` | **Detailed run guide**: where to run, setup, checks, troubleshooting |
| `CHANGES.md` | Design decisions and fixes made during code review, with measured effects |

---

## Quick start

Linux recommended (CPU pinning uses `sched_setaffinity`). See **[RUNNING.md](RUNNING.md)** for the full guide.

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Download model + datasets once (also caches them for offline runs)
python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; \
m='distilbert-base-uncased-finetuned-sst-2-english'; T.from_pretrained(m); M.from_pretrained(m)"
python -c "from datasets import load_dataset as L; L('nyu-mll/glue','sst2',split='validation'); L('stanfordnlp/imdb',split='test')"

# 3. Smoke test
SERVING_CONFIG_JSON='{"worker_threads":[2],"batching_strategy":"fixed"}' python gateway.py --port 8000 &
sleep 15 && curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text":"a wonderful, moving film"}'; kill %1

# 4. Profile this machine, check the plan, run
python profile_model.py --threads 2          # -> results/profile.csv, results/capacity.json
python run_experiments.py --dry-run          # configs, core warnings, time estimate
./run_all.sh quick                           # ~25 min pipeline check
./run_all.sh full                            # ~2.5-3 h, 3 repeats per config
```

**Hybrid Intel CPUs (P-cores + E-cores):** pin workers to one core type, e.g.

```bash
cat /sys/devices/cpu_core/cpus /sys/devices/cpu_atom/cpus     # e.g. 0-11 and 12-19
WORKER_CPUS=12-19 GATEWAY_CPUS=0-11 ./run_all.sh full
```

Every run line prints `worker cores=...`, reported by each worker process itself, so you can confirm the pinning.

**Live demo:** `python demo.py all` walks through batching, load balancing and autoscaling with a
live dashboard (~6 min). See **[DEMO.md](DEMO.md)** for the talk track.

---

## Results

> **Setup:** all runs on one laptop: a 14-core / 20-thread Intel hybrid CPU, with workers pinned
> to the efficiency cores (12–19) and the gateway plus load generator on the performance cores
> (0–11). 177 runs in total: 59 configurations × 3 repeats, each repeat with a fresh gateway.
> Repeats run in interleaved, shuffled rounds, and every strategy gets the same random arrivals
> in a given repeat, so comparisons within a repeat are paired. Plots show mean ± 1 std.
> Raw numbers: [`results/summary.csv`](results/summary.csv).

### Key findings

1. **On CPU, batching barely helps short texts and hurts long ones.** Small batches gain about
   2% throughput; batches of 16 lose 14%, because padding fills 43% of the computed tokens.
   No batching gives the best latency. Adaptive (AIMD) batching settles near the best batch
   size without being told it.
2. **Mixing short and long texts makes fixed batching collapse, and it can tip into an
   unrecoverable state.** Length-aware batching cuts padding waste from 38–65% to 2–23%.
3. **Round robin falls apart with unequal workers.** JSQ and power-of-two choices keep
   90–99% of requests within the latency target where round robin manages 65–69%.
4. **Autoscaling closes about 74% of the gap to an always-on 4-worker pool at about half its
   cost.** Worker cold start (about 6 s) plus the cooldown between scale-ups limits the rest.

### Profiling: latency vs batch size (milestone)

Measured with `profile_model.py` on a 14-core / 20-thread Intel hybrid laptop CPU,
one worker with 2 threads pinned to 2 efficiency cores. Each batch is random texts,
padded to its longest member.

| Batch size | SST-2 batch (ms) | SST-2 req/s | IMDb batch (ms) | IMDb req/s |
|---:|---:|---:|---:|---:|
| 1 | 36.2 | 27.6 | 175.3 | 5.7 |
| 2 | 53.7 | **37.2** | 704.7 | 2.8 |
| 4 | 122.5 | 32.7 | 2,204.6 | 1.8 |
| 8 | 332.0 | 24.1 | 4,391.8 | 1.8 |
| 16 | 724.4 | 22.1 | 8,713.4 | 1.8 |
| 32 | 1,362.2 | 23.5 | 17,423.5 | 1.8 |

On this CPU, batching helps short texts only up to batch size 2, and long texts not
at all. A single sequence already gives the matrix multiplications one row per token,
so most of the gain batching brings on GPUs is missing, while padding to the longest
text in the batch adds wasted work. That makes the batch-size cap, and how it is
chosen, a central question for experiments 1 and 2.

### Experiment 1: batching strategies (SST-2, 1 worker)

![Experiment 1](results/plots/exp1_batching.png)

| Strategy | Throughput ceiling | Batch size under load | Within SLO at 20.9 req/s | p50 at 7 req/s | Padding waste |
|---|---:|---:|---:|---:|---:|
| none | 26.5 req/s | 1 | **90.7%** | **44 ms** | 0% |
| adaptive (AIMD) | **27.1 req/s** | ~3.7 | 83.3% | 66 ms | 29% |
| fixed, cap 4 | 26.8 req/s | 4 | 79.5% | 66 ms | 31% |
| fixed, cap 16 | 22.9 req/s | 16 | 73.1% | 66 ms | 43% |
| length-aware, cap 16 | 23.1 req/s | 16 | 72.4% | 66 ms | 43% |

- **Small batches add only ~2% throughput; batches of 16 lose 14%.** This matches the profile:
  short sequences already use the CPU's matrix units well at batch size 1, so padding to the
  longest sentence in a batch costs more than batching saves.
- **No batching has the lowest latency at every load.** Batching costs ~22 ms at low load,
  since a request waits up to 20 ms for others to join it.
- **The ranking at 20.9 req/s (none > adaptive > fixed-4 > fixed-16 ≈ length-aware) is the same
  in all three repeats.** Absolute values differ between repeats because the random arrival
  count differs (22.0, 21.5 and 19.75 req/s realised for a 20.9 target), and near capacity
  small rate changes matter a lot.
- **Adaptive batching avoided the large-batch penalty on its own**, settling at ~3.7 requests,
  next to the hand-tuned cap of 4.
- On SST-2 alone, length-aware behaves like fixed: almost every sentence falls in the same
  length bucket. Experiment 2 is where it matters.

### Experiment 2: fixed vs length-aware batching (mixed SST-2 + IMDb, SLO 1 s)

![Experiment 2](results/plots/exp2_length_aware.png)

| Within SLO | 3.0 req/s | 4.7 req/s | 6.5 req/s | 8.3 req/s | Padding waste |
|---|---:|---:|---:|---:|---:|
| none | **99.3%** | **94.3%** | 32.2% | 15.6% | 0% |
| length-aware | 97.8% | 84.2% | 25.3% | 9.8% | 2–23% |
| fixed | 50.1% (92 / 0 / 58) | 0% | 0% | 0% | 38–65% |

- **Fixed batching wastes 38–65% of compute on padding and fails from 4.7 req/s**, with request
  timeouts at 6.5 and 8.3 req/s.
- **Length-aware batching keeps padding at 2–23%** and stays close to no batching below capacity.
- **No batching is still best**, since long sequences gain nothing from batching on CPU.
- **Fixed batching is bistable.** At just 3 req/s the three repeats scored 92%, 0% and 58%. Once
  one batch contains a long review it takes ~3.6 s; ~10 new requests arrive meanwhile, so the
  next batch is full, and full batches serve only ~1.8 req/s, less than the 3 req/s arriving.
  The system never recovers: repeat 2 locked into full batches (average 7.8), repeat 1 never
  tipped (1.4). Length-aware's long-text bucket shows the same at 6.5 req/s (59% / 3% / 14%).
  This is a metastable failure, not measurement noise.

### Experiment 3: load balancing with heterogeneous workers (4 / 2 / 1 threads)

![Experiment 3](results/plots/exp3_load_balancing.png)

| | 41.7 req/s | 62.6 req/s | 83.4 req/s (past capacity) |
|---|---:|---:|---:|
| JSQ | **98.8%** (p99 0.25 s) | **93.3%** (p99 0.41 s) | 8.0%, throughput 80.3 req/s |
| power of two | 98.3% (p99 0.28 s) | 89.9% (p99 0.49 s) | 5.5%, throughput 79.7 req/s |
| round robin | 68.7% (p99 3.0 s) | 65.1% (p99 17.8 s) | 32.3%, throughput 65.1 req/s |

- **Round robin is far worse below capacity.** It sends a third of all traffic to the 1-thread
  worker, which falls behind. Spread between repeats is only 1–3 points, so this is solid.
- **JSQ and power of two are nearly equal;** with three workers, sampling two is almost the
  same as checking all three. JSQ pulls slightly ahead as load rises.
- **Total capacity is ~80 req/s**, about 2.9× one 2-thread worker, consistent with 7 cores.
- **Past capacity, round robin's higher SLO score is misleading.** JSQ completes more requests
  (80 vs 65 req/s) but spreads the delay so evenly that almost every request is a little late.
  Round robin abandons the slow worker's share (p99 33 s) while the fast workers stay on time.
  Beyond capacity, routing cannot help; admission control or load shedding is needed.

### Experiment 4: autoscaling under bursty traffic

![Experiment 4 summary](results/plots/exp4_autoscaling_summary.png)
![Experiment 4 time series](results/plots/exp4_autoscaling_timeseries.png)

| | Within SLO | p95 | Cost (core-s per 1k requests) |
|---|---:|---:|---:|
| static 1 worker | 10.7 ± 0.8% | 23.1 s | 93 |
| autoscaled 1→4 | 76.8 ± 18.6% | 2.2 s | 182 |
| static 4 workers | 100% | 109 ms | 353 |

- **Autoscaling recovers ~74% of the SLO gap at about half the cost of four always-on workers.**
- The time series (repeat 1) shows the mechanics. The burst starts at 27 s. The autoscaler adds a
  worker at 27, 35 and 43 s (one per 8 s cooldown), and each takes ~6 s to load the model. The
  queue peaks near 147 requests at 33 s and drains by 44 s; latency is back under the SLO by
  ~48 s. The fourth worker arrives after the queue has cleared and is removed at 53 s, and the
  pool returns to one worker after the burst.
- **Reaction delay (detection + cold start + cooldown) is what costs SLO attainment.** The spread
  between repeats (63%, 98%, 70%) fits this: the best repeat also cost the most (412 vs 342 and
  358 core-seconds), consistent with a worker coming up earlier relative to the burst.
  Scaling by more than one worker when the queue is deep, or keeping a warm spare, are natural
  improvements.

### Limitations

- **Client-limited points.** At experiment 1's highest rate (55.6 req/s, 2× capacity), and in one
  length-aware run at 41.7 req/s, the load generator fell 3–20 s behind schedule. Those points
  (hollow markers) understate server throughput and are excluded from the throughput claims.
  All strategies have already failed at those rates, so no conclusion depends on them.
- **Hardware-specific.** Results are for laptop efficiency cores; on GPUs, batching behaves very
  differently.
- **Three repeats** are enough for experiments 1–3 but leave experiment 4's autoscaled result
  with a wide spread.
- The Azure Functions trace variant of experiment 4 is implemented
  (`--only exp4_autoscaling_azure --azure-csv ...`) but was not part of this run.

---

## Connection to the course

The project draws on the model serving, parallelism and resource management topics,
and in particular on **Clipper** (Crankshaw et al., NSDI 2017): adaptive batching with
additive-increase / multiplicative-decrease on the batch processing latency, and the
throughput-latency trade-off it navigates.

## Data and references

- SST-2 — [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) (validation split, 872 sentences)
- IMDb — [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) (test split)
- Azure Functions 2021 invocation trace — [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)
- D. Crankshaw et al., *Clipper: A Low-Latency Online Prediction Serving System*, NSDI 2017

## Team

<!-- Add team member names and roles -->
- Kunal Chavan
- Tanmay Mahajan
- Rohan Mali
- Aditi Pathak
