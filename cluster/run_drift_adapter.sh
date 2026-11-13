#!/bin/bash
# Run drift-adapter: CLIP zero-shot, original TDA (tda/tda_runner.py) and original DOTA (dota/dota.py)
# plus our forgetting variants of both, on the same CTTA stream, for every dataset in DATASETS.
# Methods (default: all): clip tda fifo decay adaptive oracle dota dota-decay dota-oracle.
# Submit from the repo root:
#   sbatch cluster/run_drift_adapter.sh                                   # 3 datasets, continual, all methods
#   sbatch cluster/run_drift_adapter.sh --protocol recurring --rounds 3 --n-per-domain 2000
#   sbatch cluster/run_drift_adapter.sh --datasets cifar10c               # one dataset only
#   sbatch cluster/run_drift_adapter.sh --methods tda,adaptive --set retention.adaptive.kappa=0.2
#   sbatch cluster/run_drift_adapter.sh --methods dota,dota-decay --set retention.dota-decay.memory=2000
# Extra arguments go to drift_adapter_runner.py and override the defaults below (last value wins).
# Default: 5,000 images per domain (CoTTA's ImageNet-C size; CIFAR-C has 10,000, ImageNet-C 50,000).
# Time, from jobs 755663/755664 (TDA family: ~150 images/s on CIFAR-C, ~63 on ImageNet-C): continual
# = 75,000 images per method and dataset, ~8 min per method on CIFAR-C, ~20 min on ImageNet-C, so
# ~3.6 h for the 6 TDA-family methods and ~5.5 h for all 9 if DOTA runs at the same speed (not
# measured yet on these streams; DOTA's per-class covariances are 1,000 x 512 x 512 on ImageNet-C);
# recurring --rounds 3 --n-per-domain 2000 (90,000 per method): ~4.3 h for 6 methods, ~6.5 h for 9.
#SBATCH --job-name=drift_adapter
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6   # QOS stud: max 12 CPUs per user, so two of these jobs run together
#SBATCH --time=10:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

DATASETS="cifar10c/cifar100c/imagenetc"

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
echo "datasets: ${DATASETS}"
echo "args:     $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

# Everything goes to stdout, i.e. results/drift_adapter_<jobID>.out, like TDA, DOTA and latent-hole
# (--log-path '' disables the extra .log and results.jsonl).
cd drift-adapter
python drift_adapter_runner.py --datasets "${DATASETS}" --protocol continual --n-per-domain 5000 \
    --data-root ../dataset/ --backbone ViT-B/16 --log-path '' "$@"

module purge
