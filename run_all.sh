#!/usr/bin/env bash
# Usage:
#   ./run_all.sh quick                 # ~20 min pipeline check (1 run, 10 s per config)
#   ./run_all.sh full                  # real results: 3 runs per config (~2-2.5 h)
#   ./run_all.sh full --only exp1_batching             # one experiment group at a time
#   ./run_all.sh full --azure-csv data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt
# Env vars: PYTHON (default python3), MODEL (local model path, optional),
#           WORKER_CPUS / GATEWAY_CPUS (core pools, e.g. WORKER_CPUS=12-19 GATEWAY_CPUS=0-11)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
# Model + datasets are pre-downloaded (RUNNING.md step 2): don't depend on the network mid-run.
# Set HF_HUB_OFFLINE=0 if you haven't downloaded them yet.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
MODE=${1:-quick}; shift || true
MODEL_ARGS=(); PIN_ARGS=(); PROFILE_PIN=()
[[ -n "${MODEL:-}" ]] && MODEL_ARGS=(--model "$MODEL")
[[ -n "${WORKER_CPUS:-}" ]] && PIN_ARGS+=(--worker-cpus "$WORKER_CPUS") && PROFILE_PIN=(--cpus "$WORKER_CPUS")
[[ -n "${GATEWAY_CPUS:-}" ]] && PIN_ARGS+=(--gateway-cpus "$GATEWAY_CPUS")

echo "== $(date) | host $(uname -n) | $(nproc) cores available | mode $MODE"
if [[ ! -f results/capacity.json ]]; then
  echo "== Profiling the model on this machine (writes results/capacity.json)"
  $PY profile_model.py --threads 2 "${MODEL_ARGS[@]}" "${PROFILE_PIN[@]}"
fi

if [[ "$MODE" == "quick" ]]; then
  $PY run_experiments.py --quick "${MODEL_ARGS[@]}" "${PIN_ARGS[@]}" "$@"
else
  $PY run_experiments.py --runs 3 "${MODEL_ARGS[@]}" "${PIN_ARGS[@]}" "$@"
fi
$PY plot_results.py
echo "== Done $(date). Plots in results/plots/, numbers in results/summary.csv"
