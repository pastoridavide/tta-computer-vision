#!/bin/bash
# OOD benchmark. Run from latent-hole/: bash scripts/run_ood.sh <DATA_ROOT>
python latent_hole_runner.py --config configs --log-path ./log --backbone ViT-B/16 \
    --datasets I/A/V/R/S --data-root "${1:-./dataset/}" "${@:2}"
