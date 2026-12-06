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

---

## Results

> Final numbers and figures are added after the full experiment run.
> Figures: `results/plots/exp1_batching.png`, `exp2_length_aware.png`,
> `exp3_load_balancing.png`, `exp4_autoscaling_summary.png`, `exp4_autoscaling_timeseries.png`.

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
- _teammate_
- _teammate_
- _teammate_
