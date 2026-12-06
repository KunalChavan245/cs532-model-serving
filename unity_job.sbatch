#!/bin/bash
# Slurm batch job for the UMass Unity cluster (or any Slurm cluster).
# Submit:   sbatch unity_job.sbatch            (logs -> serving-<jobid>.out)
# Watch:    squeue --me ;  tail -f serving-<jobid>.out
#SBATCH --job-name=serving-exp
#SBATCH --partition=cpu           # check the CPU partition name in Unity's docs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12        # exp4 needs 9 cores (4 workers x 2 threads + 1 for gateway/loadgen)
#SBATCH --hint=nomultithread      # one thread per PHYSICAL core, so "2 threads" means 2 real cores
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=serving-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Load Python here if needed (see `module avail python` on Unity), then:
source .venv/bin/activate
# Keep the Hugging Face cache out of the small home quota (point this at your work/scratch dir).
# Use the SAME HF_HOME you used when pre-downloading on the login node (RUNNING.md step 2).
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # compute nodes: read the cache, don't download

lscpu | grep -E "Model name|^CPU\(s\)|Thread" || true
./run_all.sh full "$@"
