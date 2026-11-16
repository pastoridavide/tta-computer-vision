#!/bin/bash
# HPC counterpart of notebooks/gradual_cifar_colab.ipynb.
# Adapted from run_gradual_cifar.sh / run_drift_adapter.sh: no notebook,
# GitHub token, dataset download or Google Drive mount runs on the compute node.
# Submit from the repository root (~/cv-project on the configured cluster):
#   sbatch cluster/run_gradual_cifar_hpc.sh
# Short pilot with ALL seven methods:
#   sbatch cluster/run_gradual_cifar_hpc.sh --datasets cifar10c --corruptions gaussian_noise --n-per-domain 200
# DOTA-only comparison, including the same-stream frozen CLIP reference:
#   sbatch cluster/run_gradual_cifar_hpc.sh --methods clip,dota,dota-decay
# Extra runner arguments override the defaults below; put --set overrides last.
# Full default: 7 methods x 2 datasets x 270,000 images = 3.78M predictions.
# Reserve more time than the earlier five-method launch; actual runtime depends
# on the allocated GPU. This remains below the documented one-day stud limit.
#SBATCH --job-name=gradual_cifar_hpc
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --time=20:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

set -e
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate tta

# Reproduce the original drift-adapter job headers. Actual method settings,
# effective configs and the stream description are printed by the Python runner.
echo "date:     $(date)"
echo "node:     $(hostname)"
echo "commit:   $(git rev-parse --short HEAD)"
echo "args:     $*"
echo "experiment: gradual CIFAR-C HPC; TDA and DOTA memory retention"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Abort before inference if the CPU regression checks fail. These do not load
# CLIP weights or datasets; they also check the DOTA routing and discounted fit.
python drift-adapter/test_gradual_cifar.py

# Like the Colab launch, one Python process shares each exact stream across all
# methods. Slurm owns this process, so closing SSH does not stop the submitted job.
# Pre-existing data and cached CLIP weights are used from the cluster setup.
cd drift-adapter
python -u gradual_cifar_runner.py \
    --datasets cifar10c/cifar100c \
    --methods clip,tda,decay,decay-slow,adaptive,dota,dota-decay \
    --protocol gradual --rounds 1 --n-per-domain 2000 \
    --stream-seed 0 --order standard --backbone ViT-B/16 \
    --data-root ../dataset/ --log-path ../results/gradual_cifar_hpc "$@"

# Completed method/dataset results are saved immediately. There are no model
# checkpoints within an unfinished method. Do not run the old result collector:
# this runner writes its own summary.csv, segments.csv and results.jsonl.
module purge
