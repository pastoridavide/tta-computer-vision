#!/bin/bash
# Run drift-adapter (TDA + cache-retention policies on CTTA streams). Submit from the repo root:
#   sbatch cluster/run_drift.sh                                   # CIFAR-10-C, continual, all policies
#   sbatch cluster/run_drift.sh --protocol recurring --rounds 5 --n-per-domain 2000
#   sbatch cluster/run_drift.sh --dataset imagenetc --n-per-domain 5000
#   sbatch cluster/run_drift.sh --set drift.kappa=0.2 drift.delta=0.1 --policies entropy,drift
# Extra arguments go to drift_runner.py and override the defaults below (last value wins).
#SBATCH --job-name=drift
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6   # QOS stud: max 12 CPUs per user, so two of these jobs run together
#SBATCH --time=04:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

# One DataLoader worker per CPU, no extra threads (docs/cluster/05-submit-jobs.md)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate tta

# Run info, so each result file says how it was produced
echo "date:     $(date)"
echo "node:     $(hostname)"
echo "commit:   $(git rev-parse --short HEAD)"
echo "args:     $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

# CLIP outputs are cached in drift-adapter/features/ (gitignored): a second job on the same
# stream (e.g. a hyperparameter sweep) skips CLIP and only replays the caches.
# Summary of all drift jobs: python drift-adapter/scripts/collect_drift.py -> results/drift_summary.csv
cd drift-adapter
python drift_runner.py --dataset cifar10c --protocol continual --data-root ../dataset/ \
    --backbone ViT-B/16 --feature-cache features "$@"

module purge
