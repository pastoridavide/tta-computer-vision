# Latent Hole — test-time adaptation of CLIP

Course project for Deep Learning for Computer Vision (paper #25 of the project list).

We study **training-free test-time adaptation (TTA)** of CLIP: the backbone stays frozen and only
the inference-time adaptation step changes. We reproduce two published methods as baselines and
build our own method, **latent-hole**, on the same backbone.

| Method | Paper | Official code |
|---|---|---|
| TDA | *Efficient Test-Time Adaptation of Vision-Language Models*, Karmanov et al., CVPR 2024 | [kdiAAA/TDA](https://github.com/kdiAAA/TDA) |
| DOTA | *DOTA: Distributional Test-time Adaptation of Vision-Language Models*, Han et al., NeurIPS 2025 | [skylineeeeen/DOTA](https://github.com/skylineeeeen/DOTA) |
| latent-hole | ours | this repo |

Both papers are in `docs/paper/`.

## Second study: drift-adapter

`drift-adapter/` tests TDA on **continual test-time adaptation** streams (CIFAR-10-C, CIFAR-100-C,
ImageNet-C with continual, recurring and gradual domain orders), where the test distribution keeps
changing. It compares TDA's entropy-based cache with caches that forget (FIFO, fixed decay, and our
drift-driven decay) at the same memory budget. TDA runs from the original `tda/tda_runner.py`
(only the data loader is swapped); our variants are a copy of it with a different retention rule.
See `drift-adapter/README.md`.

## Repo layout

Each method lives in its own **self-contained** folder, with its own copy of the shared code
(`clip/`, `datasets/`, `utils.py`). This duplicates some code but keeps the baselines identical to
the published versions and avoids import conflicts.

```
tda/           official TDA code, unchanged          → python tda_runner.py
dota/          official DOTA code, unchanged         → python dota.py
latent-hole/   our method (DOTA's online Gaussians, embedding shift) → python latent_hole.py
drift-adapter/ second study: TDA cache retention under continual shift → python tda_ctta.py
docs/paper/    TDA and DOTA papers
docs/cluster/  Bocconi HPC cluster documentation (local only, not versioned)
notebooks/     Colab / Kaggle launch notebooks (local only, not versioned)
```

Inside each method folder:

| Path | What it is |
|---|---|
| `clip/` | OpenAI CLIP code (older snapshot shipped with TDA/DOTA) |
| `datasets/` | loaders for the OOD (ImageNet, -A, -V2, -R, -Sketch) and Cross-Domain benchmarks |
| `utils.py` | zero-shot classifier, logits/entropy, data loaders |
| `configs/` | per-dataset hyperparameters from the papers (DOTA: `configs/vit/`) |
| `scripts/` | original benchmark launch scripts |
| `docs/DATASETS.md` | expected dataset folder structure (CoOp format) |

`git diff tda-original -- tda/` shows any change to the TDA code (the tag `tda-original` is the
untouched upstream code; `upstream` remote = official TDA repo).

## Running

Experiments need a CUDA GPU, so nothing runs locally. There are two ways to run:

**1. Colab / Kaggle (quick tests).** Upload `notebooks/test_colab.ipynb` or
`notebooks/test_kaggle.ipynb`. The notebook clones this repo, installs the dependencies, downloads
the datasets from Hugging Face and runs the methods. The repo is private, so it needs a `GITHUB_TOKEN`
secret (read-only).

**2. Bocconi HPC cluster (full runs).** No notebooks: we copy only the method folder we need to the
cluster and submit a Slurm job (partition/QOS `stud`, A100 GPUs). See `docs/cluster/`.

Either way, a run is launched from inside the method folder:

```bash
cd tda
python tda_runner.py --config configs --wandb-log --datasets eurosat/caltech101/ucf101 \
       --backbone ViT-B/16 --data-root /path/to/data/

cd dota
mkdir -p log
python dota.py --config configs/vit --log-path ./log --datasets eurosat/caltech101/ucf101 \
       --backbone ViT-B/16 --data-root /path/to/data/

cd latent-hole   # logs to stdout + ./log, also reports CLIP zero-shot and DOTA on the same stream
python latent_hole.py --config configs --log-path ./log --datasets eurosat/caltech101/ucf101 \
       --backbone ViT-B/16 --data-root /path/to/data/ [--eta 0.5 --steps 1 --tau 1 ...]
```

Dataset names: `I`, `A`, `V`, `R`, `S` (OOD benchmark) and `caltech101`, `dtd`, `eurosat`, `fgvc`,
`food101`, `oxford_flowers`, `oxford_pets`, `stanford_cars`, `sun397`, `ucf101` (Cross-Domain).

### Datasets

Hugging Face user [`koorye`](https://huggingface.co/koorye) mirrors all datasets except ImageNet in
the CoOp format the loaders expect (`split_zhou_*.json` included), e.g. `koorye/EuroSAT` →
`eurosat.tar.gz`. Extract the archives into one folder and pass it as `--data-root`. The ImageNet
validation set has to come from elsewhere (e.g. the Kaggle "ImageNet Object Localization" competition).
CLIP weights are downloaded automatically into `~/.cache/clip` on the first run.

### Known issues of the original code (worked around, not patched)

- **TDA crashes without wandb**: `tda_runner.py` calls `wandb.log` even without `--wandb-log`.
  Run with `--wandb-log` and `WANDB_MODE=disabled`.
- **DOTA prints no results**: it writes them with `logging` to a file in `--log-path`, which it does
  not create, and its `basicConfig` is silently ignored if a library logged first. Create the folder
  and configure logging before launching `dota.py` (the notebooks do this through `runpy`).
- **`cls_acc` fails on recent numpy** (`float()` of a 1-element array): fixed only in
  `latent-hole/utils.py`; for TDA/DOTA use a numpy version where it still works if it shows up.
- **`requirements.txt` pins Python 3.7-era versions** that no longer install. Install only what the
  code imports: `torch torchvision ftfy regex tqdm pyyaml sortedcontainers wandb gdown`.

## latent-hole

Same online class Gaussians as DOTA (means and covariances updated with CLIP's zero-shot
probabilities as soft labels). DOTA adds the LDA scores of the Gaussians to CLIP's logits; we
instead treat the mixture `p(x) = Σ_k π_k N(x; μ_k, Σ_k)` as a landscape in the embedding space,
move the image embedding uphill and classify the moved embedding with CLIP's text classifier:

```
x' = normalize(x + η · P · ∇log p(x)),   logits = 100 · x' @ clip_weights
∇log p(x) = Σ_k r_k(x) Λ_k (μ_k − x),     r_k = softmax_k((log N(x; μ_k, Σ_k) + log π_k) / τ)
```

With a shared covariance (as in DOTA) the gradient is `Λ (m − x)` with `m = Σ_k r_k μ_k`, and the
`r_k` are a softmax of DOTA's own scores. Options (yaml in `latent-hole/configs/`, overridable from
the command line): step size `eta` with a linear `warmup` (images per class), number of `steps`,
temperature `tau`, preconditioner `precond` (`sigma`: natural gradient, `x + η(m − x)`;
`identity`: plain gradient rescaled by the mean eigenvalue of `Λ`), `cov` (`shared` or `class`),
`use_prior` (`π_k ∝ c_k`). Each run appends a line to `log/results.jsonl`.

## Reference results (ViT-B/16, from the papers)

| | EuroSAT | Caltech101 | UCF101 | Cross-Domain avg | OOD avg (I/A/V/R/S) |
|---|---|---|---|---|---|
| CLIP zero-shot | 50.42 | 93.55 | 65.16 | 64.59 | 61.20 |
| TDA | 58.00 | 94.24 | 70.66 | 67.53 | 65.01 |
| DOTA | 62.78 | 94.16 | 72.54 | 69.71 | 65.95 |

CLIP zero-shot and TDA from the TDA paper, DOTA from the DOTA paper. The DOTA paper reports the OOD
average without ImageNet-V2 (66.31); the value above is recomputed on all five datasets
(I 70.69, A 61.50, V2 64.50, R 81.21, S 51.84) to compare with TDA.
