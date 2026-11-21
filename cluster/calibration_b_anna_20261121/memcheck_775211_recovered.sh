#!/bin/bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /home/3383378/tta-computer-vision/drift-adapter

/home/3383378/envs/cv_project/bin/python -u - <<'PY'
import functools
import runpy
import sys
import ctta_datasets.loader as stream_loader

stream_loader.build_stream_loader = functools.partial(
    stream_loader.build_stream_loader, workers=0
)

print("Memory check: CTTA DataLoader workers=0", flush=True)

sys.argv = [
    "drift_adapter_runner.py",
    "--datasets", "imagenetc",
    "--protocol", "gradual",
    "--gradual-steps", "5",
    "--rounds", "1",
    "--order", "standard",
    "--n-per-domain", "5000",
    "--stream-seed", "3",
    "--methods", "tda-adaptive",
    "--data-root", "../dataset/",
    "--backbone", "ViT-B/16",
    "--log-path", "",
]

runpy.run_path("drift_adapter_runner.py", run_name="__main__")
PY
