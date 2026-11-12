#!/bin/bash
# Run Latent Hole on the cluster. Submit from the repo root:  sbatch cluster/run_latent_hole.sh
# Extra arguments are passed to latent_hole_runner.py as yaml overrides, e.g.
#   sbatch cluster/run_latent_hole.sh --tau 100 --steps 3
#SBATCH --job-name=latent_hole
#SBATCH --account=3222225
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6   # QOS stud: max 12 CPUs per user, so two of these jobs run together
#SBATCH --time=06:00:00     # all datasets; ImageNet-R/A use 64 AugMix views per image (slow)
#SBATCH --output=results/%x_%j.out
#SBATCH --error=results/%x_%j.err

# Every dataset currently on the cluster: the 5 light cross-domain ones first (same order as
# the earlier jobs), then the other cross-domain ones, then OOD (ImageNet-A, -R) last because
# they are the slowest. sun397, ImageNet, -V2, -Sketch are not on the cluster (see CLAUDE.md).
# The same stream also reports CLIP zero-shot and DOTA, so no separate baseline job is needed.
# Quick run on fewer datasets: pass e.g. --datasets eurosat/dtd after the script (the last
# --datasets wins; the header's "datasets:" line then still shows this list, "args:" the real one).
DATASETS="caltech101/dtd/eurosat/oxford_flowers/ucf101/oxford_pets/fgvc/stanford_cars/food101/A/R"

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
python latent_hole_runner.py --config configs --log-path '' \
    --datasets "${DATASETS}" --backbone ViT-B/16 --data-root ../dataset/ "$@"

module purge
