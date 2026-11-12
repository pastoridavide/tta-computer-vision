#!/bin/bash
# Run drift-adapter: original TDA (tda/tda_runner.py), CLIP zero-shot and our cache-retention
# variants on the same CTTA stream, for every dataset in DATASETS. Submit from the repo root:
#   sbatch cluster/run_drift_adapter.sh                                   # 3 datasets, continual, all methods
#   sbatch cluster/run_drift_adapter.sh --protocol recurring --rounds 3 --n-per-domain 2000
#   sbatch cluster/run_drift_adapter.sh --datasets cifar10c               # one dataset only
#   sbatch cluster/run_drift_adapter.sh --methods tda,adaptive --set retention.adaptive.kappa=0.2
# Extra arguments go to drift_adapter_runner.py and override the defaults below (last value wins).
# Default: 5,000 images per domain (CoTTA's ImageNet-C size; CIFAR-C has 10,000, ImageNet-C 50,000).
# Time at ~165 images/s (TDA on the cluster): continual, 3 datasets x 15 x 5,000 x 6 methods
# = 1.35M images, ~2.5 h; recurring --rounds 3 --n-per-domain 2000: 1.6M images, ~3 h.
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
