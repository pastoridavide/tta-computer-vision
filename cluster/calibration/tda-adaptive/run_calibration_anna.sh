#!/bin/bash
# Run drift-adapter: CLIP zero-shot, original TDA (tda/tda_runner.py) and original DOTA (dota/dota.py)
# plus our forgetting variants of both, on the same CTTA stream, for every dataset in DATASETS.
# Methods (default: all): clip tda tda-decay tda-adaptive dota dota-decay.
# Submit from the repo root:
#   sbatch cluster/run_drift_adapter.sh                                   # 3 datasets, continual, all methods
#   sbatch cluster/run_drift_adapter.sh --protocol recurring --rounds 3 --n-per-domain 2000
#   sbatch cluster/run_drift_adapter.sh --datasets cifar10c               # one dataset only
#   sbatch cluster/run_drift_adapter.sh --methods tda,tda-adaptive --set retention.tda-adaptive.kappa=0.2
#   sbatch cluster/run_drift_adapter.sh --methods dota,dota-decay --set retention.dota-decay.memory=2000
#   sbatch cluster/run_drift_adapter.sh --datasets cifar10c --stream-seed 0,1,2   # every run once per seed (3x time)
#   sbatch cluster/run_drift_adapter.sh --datasets imagenetc --methods tda-adaptive --stream-seed 0,1,2 \
#       --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]'      # greedy calibration: 3 x 5 = 15 passes
#   sbatch cluster/run_drift_adapter.sh --datasets cifar10c --grid-mode oat \
#       --grid tda-decay 'lam0=[1e-4,3e-4,3e-3]' --grid tda-adaptive 'kappa=[0.05,0.2]'   # one at a time
# Extra arguments go to drift_adapter_runner.py and override the defaults below (last value wins).
# Default: 5,000 images per domain (CoTTA's ImageNet-C size; CIFAR-C has 10,000, ImageNet-C 50,000).
# Time, from jobs 755663 and 760641-760644 (tqdm rates in the .err): continual = 75,000 images per
# method and dataset. CIFAR-C: ~8-9 min per TDA-family method (clip included), ~12-14 min per DOTA
# method; ImageNet-C: ~7.5 min clip, ~20 min per TDA method, ~28 min per DOTA method. All 6 methods
# on the 3 datasets: ~4 h. recurring --rounds 3 --n-per-domain 2000 (90,000 per method): ~4.8 h.
# Every --grid value is one more full pass of its method per stream seed (same time as the method
# above; ImageNet-C TDA pass ~20 min): check that the plan printed at the top of the .out fits in
# --time (10 h here; QOS stud allows up to 1 day: raise #SBATCH --time for longer plans).
#SBATCH --job-name=drift_adapter
#SBATCH --account=3383378
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6   # QOS stud: max 12 CPUs per user, so two of these jobs run together
#SBATCH --time=10:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
cd /home/3383378/tta-computer-vision
DATASETS="cifar10c/cifar100c/imagenetc"

# One DataLoader worker per CPU, no extra threads (docs/cluster/05-submit-jobs.md)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1


# Run info, so each result file says how it was produced
echo "date:     $(date)"
echo "node:     $(hostname)"
echo "commit:   $(git rev-parse --short HEAD)"
echo "datasets: ${DATASETS}"
echo "args:     $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

# Everything goes to stdout, i.e. results/drift_adapter_<jobID>.out, like TDA and DOTA
# (--log-path '' disables the extra .log and results.jsonl).
cd drift-adapter
/home/3383378/envs/cv_project/bin/python -u drift_adapter_runner.py --datasets "${DATASETS}" --protocol continual --n-per-domain 5000 \
    --data-root ../dataset/ --backbone ViT-B/16 --log-path '' "$@"

