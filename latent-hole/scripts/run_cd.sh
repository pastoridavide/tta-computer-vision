#!/bin/bash
# Cross-Domain benchmark. Run from latent-hole/: bash scripts/run_cd.sh <DATA_ROOT>
python latent_hole_runner.py --config configs --log-path ./log --backbone ViT-B/16 \
    --datasets caltech101/dtd/eurosat/fgvc/food101/oxford_flowers/oxford_pets/stanford_cars/sun397/ucf101 \
    --data-root "${1:-./dataset/}" "${@:2}"
