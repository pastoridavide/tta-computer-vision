#!/bin/bash
# Run Latent Hole on the cluster. Submit from the repo root:  sbatch cluster/run_latent_hole.sh
# Extra arguments are passed to latent_hole.py as yaml overrides, e.g.
#   sbatch cluster/run_latent_hole.sh --tau 100 --steps 3
#SBATCH --job-name=latent_hole
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6   # QOS stud: max 12 CPUs per user, so two of these jobs run together
#SBATCH --time=01:00:00
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

# The 5 lightest cross-domain datasets (all on the cluster). The same stream also reports
# CLIP zero-shot and DOTA, so no separate baseline job is needed for comparison.
DATASETS="caltech101/dtd/eurosat/oxford_flowers/ucf101"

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

# Everything goes to stdout, i.e. results/latent_hole_<jobID>.out, like TDA and DOTA
# (--log-path '' disables latent-hole's extra .log and results.jsonl).
# Summary of all jobs: python cluster/collect_results.py -> results/summary.csv
cd latent-hole
python latent_hole.py --config configs --log-path '' \
    --datasets "${DATASETS}" --backbone ViT-B/16 --data-root ../dataset/ "$@"

module purge
