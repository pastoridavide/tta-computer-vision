#!/bin/bash
# Run DOTA on the cluster. Submit from the repo root:  sbatch cluster/run_dota.sh
#SBATCH --job-name=dota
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

# dota.py writes results only through logging, and its own logging setup can be
# silently skipped. Set up logging to stdout first (it lands in the .out file),
# then run dota.py unchanged.
cd dota
python -c "
import logging, sys, runpy
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
sys.argv = ['dota.py', '--config', 'configs/vit', '--log-path', '../results',
            '--datasets', '${DATASETS}', '--backbone', 'ViT-B/16', '--data-root', '../dataset/']
runpy.run_path('dota.py', run_name='__main__')
"

module purge
