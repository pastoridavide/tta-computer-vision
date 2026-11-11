#!/bin/bash
# Download the corruption benchmarks into ~/cv-project/dataset/ (run on the LOGIN node, from the
# repo root; wget is not in the cluster docs but is how the other datasets were downloaded).
#
#   bash drift-adapter/scripts/download_data.sh cifar10c            # 2.9 GB
#   bash drift-adapter/scripts/download_data.sh cifar100c           # 2.9 GB
#   bash drift-adapter/scripts/download_data.sh imagenetc           # severity 5 only, 10.6 GB
#
# Check free space first with `lquota` (home quota 50 GB). Tars are extracted while downloading,
# so no extra space is needed for the archive. The 4 "extra" corruptions of CIFAR-C
# (speckle_noise, gaussian_blur, spatter, saturate) are deleted: no protocol uses them.
set -euo pipefail

DATA="${DATA_ROOT:-dataset}"
mkdir -p "$DATA"

CORRUPTIONS="gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur
snow frost fog brightness contrast elastic_transform pixelate jpeg_compression"
EXTRA="speckle_noise gaussian_blur spatter saturate"

cifar() {   # $1 = folder name, $2 = Zenodo record
    if [ -f "$DATA/$1/labels.npy" ]; then echo "$1 already present"; return; fi
    wget -O - "https://zenodo.org/records/$2/files/$1.tar?download=1" | tar -x -C "$DATA"
    for c in $EXTRA; do rm -f "$DATA/$1/$c.npy"; done
    echo "$1: $(ls "$DATA/$1" | wc -l) files, $(du -sh "$DATA/$1" | cut -f1)"
}

imagenetc() {   # HF mirror WNJXYK/TTA-ImageNet-C, one parquet per corruption (severity 5)
    local base="https://huggingface.co/datasets/WNJXYK/TTA-ImageNet-C/resolve/main/data"
    for c in $CORRUPTIONS; do
        local dir="$DATA/imagenet-c/data/$c/severity_5"
        if [ -f "$dir/data-00000.parquet" ]; then echo "$c already present"; continue; fi
        mkdir -p "$dir"
        wget -c -O "$dir/data-00000.parquet.part" "$base/$c/severity_5/data-00000.parquet"
        mv "$dir/data-00000.parquet.part" "$dir/data-00000.parquet"
    done
    echo "imagenet-c: $(du -sh "$DATA/imagenet-c" | cut -f1)"
}

for d in "$@"; do
    case "$d" in
        cifar10c)  cifar CIFAR-10-C 2535967 ;;
        cifar100c) cifar CIFAR-100-C 3555552 ;;
        imagenetc) imagenetc ;;
        *) echo "unknown dataset $d (cifar10c | cifar100c | imagenetc)"; exit 1 ;;
    esac
done
