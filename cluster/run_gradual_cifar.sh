#!/bin/bash
# Isolated gradual CIFAR-C trial. Submit from the repository root:
#   sbatch cluster/run_gradual_cifar.sh
# Repeat later with --stream-seed 1 and --stream-seed 2; no sweep runs automatically.
# Short pilot: --datasets cifar10c --corruptions gaussian_noise --n-per-domain 200
# Extra arguments override the Python defaults; --set should come last.
# Default: five methods x two datasets x 270,000 predictions = 2.7M predictions.
# Historical TDA-family throughput suggests ~5 hours, plus overhead; not measured yet.
#SBATCH --job-name=gradual_cifar
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --time=10:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

# Fail on a Python error instead of masking it with the final module command.
set -e
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
module load miniconda3
eval "$(conda shell.bash hook)"
conda activate tta

echo "date:     $(date)"
echo "node:     $(hostname)"
echo "commit:   $(git rev-parse --short HEAD)"
echo "args:     $*"
echo "experiment: gradual CIFAR-C; isolated runner and retention settings"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Unique structured results go under results/gradual_cifar/, independently of
# the historical results/summary.csv. The runner prints the exact directory.
cd drift-adapter
python gradual_cifar_runner.py --data-root ../dataset/ \
    --log-path ../results/gradual_cifar "$@"
module purge
