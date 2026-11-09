#!/bin/bash
# Run TDA on the cluster. Submit from the repo root:  sbatch cluster/run_tda.sh
#SBATCH --job-name=tda
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

DATASETS="caltech101/dtd/eurosat/ucf101"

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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

# tda_runner.py always calls wandb.log: keep --wandb-log, but with wandb offline
export WANDB_MODE=disabled
cd tda
python tda_runner.py --config configs --wandb-log \
    --datasets "${DATASETS}" --backbone ViT-B/16 --data-root ../dataset/

module purge
