# Running the experiments

## Where to run

**Requirements for valid numbers**

| | Why |
|---|---|
| **Linux** (or WSL2 on Windows) | CPU pinning uses `sched_setaffinity`, which macOS and native Windows don't have. |
| **≥ 10 free physical cores** | exp1/exp2 need 3 (one 2-thread worker + 1 core for gateway and load generator); exp3 needs 8 (4+2+1+1); exp4 needs 9 (4 workers × 2 + 1). `python run_experiments.py --dry-run` prints a WARNING for every config your machine can't fit. |
| **~8 GB RAM**, 2–3 h uninterrupted | Full suite ≈ 52 configs × 3 runs. |
| **One machine for everything** | Gateway and load generator talk over localhost. Rates are calibrated per machine, so don't mix results from different machines in one plot. |
| **Nothing else heavy running** | Browser, IDE indexing, Zoom, another teammate's job: all show up as latency noise. |

**Options, best first**

1. **Unity cluster (UMass Research Computing)**, as a batch job: `sbatch unity_job.sbatch`. Slurm gives the job dedicated cores, which is the cleanest environment you can get. You need a Unity account attached to a PI group (instructor or research advisor). Interactive sessions of up to ~8 cores usually start right away; exp4 needs 9, so use the batch script (12 cores).
2. **A teammate's Linux desktop/workstation** with ≥ 10 physical cores (`lscpu`: cores per socket × sockets).
3. **A cloud VM** (any provider), compute-optimised, Ubuntu. vCPUs are usually hyperthreads, so get **≥ 24 vCPUs** (≈ 12 physical cores) and stop it when done.
4. **A Mac**: fine for development, the smoke test, `profile_model.py`, exp1 and exp2 (single worker, no pinning). Not for exp3/exp4: no pinning, and Apple's performance vs efficiency cores make "2 threads" mean different speeds.

Avoid: Google Colab (2 vCPUs), cluster login nodes, laptops on battery or with sleep enabled.

## How to run

### 1. Setup (once per machine)
```bash
git clone <your repo> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheel (small)
pip install -r requirements.txt
```

### 2. Pre-download model + datasets (once)
So the first gateway start doesn't time out and cold-start numbers don't include downloads.
On Unity do this on the **login node**, with `HF_HOME` pointing at your work directory.
```bash
python - <<'PY'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
m = "distilbert-base-uncased-finetuned-sst-2-english"
AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)
print(len(load_dataset("nyu-mll/glue", "sst2", split="validation")),
      len(load_dataset("stanfordnlp/imdb", split="test")))   # expect: 872 25000
PY
```

### 2b. Hybrid Intel CPU (P-cores + E-cores)? Pick the worker cores
`lscpu` showing e.g. 14 cores but 20 CPUs means a hybrid chip: some cores have 2 hardware
threads (P-cores), some have 1 (E-cores). Pin all workers to ONE core type, otherwise "4 threads"
lands on hyperthread siblings and P/E speed differences leak into every comparison:
```bash
cat /sys/devices/cpu_core/cpus /sys/devices/cpu_atom/cpus   # P-core CPUs, then E-core CPUs, e.g. 0-11 and 12-19
export WORKER_CPUS=12-19 GATEWAY_CPUS=0-11                 # workers on the 8 E-cores, gateway + load gen on P-cores
```
8 E-cores (no hyperthreads) fit exp3 (4+2+1 = 7) and exp4 (4 x 2 = 8), and every experiment
uses the same core type, so one capacity calibration fits all. `run_all.sh` picks these variables
up automatically; for manual runs use `profile_model.py --cpus $WORKER_CPUS` and
`run_experiments.py --worker-cpus $WORKER_CPUS --gateway-cpus $GATEWAY_CPUS`.
State the CPU model and "workers pinned to E-cores" in the report.

### 3. Smoke test (2 min)
```bash
SERVING_CONFIG_JSON='{"worker_threads":[2],"batching_strategy":"fixed"}' python gateway.py --port 8000 &
sleep 15; curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"text":"a wonderful, moving film"}'
kill %1
```
Expect `"label":"POSITIVE"` with a score near 1.0 (the real model, unlike the stand-in used in review).

### 4. Profile + dry run
```bash
python profile_model.py --threads 2 --cpus "$WORKER_CPUS"   # milestone item 1 table -> results/profile.csv
                                                            # + results/capacity.json (rates for the sweeps)
python run_experiments.py --dry-run --worker-cpus "$WORKER_CPUS" --gateway-cpus "$GATEWAY_CPUS"
# (no hybrid CPU? drop the --cpus / --worker-cpus / --gateway-cpus flags)
```
If you change machines, delete `results/capacity.json` and profile again.

### 5. Quick pipeline check (~20 min), then look at the plots
```bash
./run_all.sh quick
```

### 6. Full run inside tmux (survives SSH disconnects / closing the laptop lid on a remote box)
```bash
tmux new -s exp
./run_all.sh full                       # everything, 3 runs each (~2-2.5 h)
# or one group at a time -- results/summary.csv merges groups:
./run_all.sh full --only exp1_batching
# detach: Ctrl-b then d      reattach: tmux attach -t exp
```
On Unity instead: `sbatch unity_job.sbatch` (pass extra args after it, e.g. `--only exp1_batching`).

### 7. Azure trace (exp4 with real traffic shape)
Download `AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar` from
<https://github.com/Azure/AzurePublicDataset> (`data/` folder), extract it into `data/`
(`unrar x` / `7z x`, or The Unarchiver on a Mac), then:
```bash
./run_all.sh full --only exp4_autoscaling_azure --azure-csv data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt
```
This is its own group (`exp4_autoscaling_azure`), so it doesn't overwrite the bursty exp4 results.
The chosen trace window is printed (`[azure] using source window offset=...`); note it for the report.

### 8. Plots
`./run_all.sh` already runs `python plot_results.py` at the end → `results/plots/`.

## Check before trusting the numbers
- No `WARNING: this config wants N cores` lines for the groups you report.
- `err=0` at loads below capacity.
- `lag` (max send lag) stays under ~50 ms. If not, the load generator is CPU-starved: give it a
  second reserved core (`"reserved_cpus": [0, 1]` in exp3/exp4 configs) or close other programs.
- `grep -l Traceback results/logs/*.log` prints nothing.
- Error bars (std over 3 runs) are small next to the differences you're claiming.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Gateway exited early (log: ...)` | Read that log file; the traceback is there. |
| `address already in use` | Leftover gateway: `pkill -f gateway.py`, or `--port 8010`. |
| Hangs at model download on a cluster node | Pre-download on the login node (step 2); the job sets `HF_HUB_OFFLINE=1`. |
| `No capacity numbers` | Run `python profile_model.py` first. |
| `HfUriError: Repository id must be 'namespace/name'` | Old dataset names; this version already uses `nyu-mll/glue` and `stanfordnlp/imdb`. |
| `WARNING: capacity.json was not measured on these worker cores` | `rm results/capacity.json` and profile again with `--cpus` = your worker pool. |
