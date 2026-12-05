# Adapting to a Changing World: Temporal Forgetting for CLIP

**Across synthetic corruption streams and chronological satellite imagery.**

Vision-language models such as CLIP enable zero-shot image classification, but their predictions may become less reliable as conditions change. Training-free Test-time adaptation methods use unlabeled test images to adapt during inference;  under continual distribution shifts, however, this memory may retain outdated evidence. 

We study temporal forgetting in two training-free adaptation methods that keep CLIP's backbone frozen: TDA, which stores selected examples in a cache, and DOTA, which maintains class-level distributional statistics. We introduce age-aware cache replacement for TDA and discounted statistical updates for DOTA. Forgetting parameters are calibrated on ImageNet-C and transferred unchanged to CIFAR-C corruption streams, a chronological fMoW satellite stream, and 15 stationary benchmarks. 

TDA-decay improves accuracy over TDA by 0.91–1.17 percentage points across the synthetic streams and by 0.92 points on fMoW, with improvements on every evaluated seed, but loses 0.34 points on stationary benchmarks on average. DOTA-decay produces only small changes on synthetic streams, reduces fMoW accuracy by 0.32 points, and is nearly neutral on stationary benchmarks. These results suggest that temporal forgetting can benefit example-based memory under changing conditions, but its value depends on the memory representation and must be weighed against performance on stable domains.

> Team project for **Deep Learning for Computer Vision**, Bocconi University. Main experiments were run on the **Bocconi HPC cluster**; fMoW experiments were run on **Kaggle**. The repository includes implementations, configurations, launch notebooks, Slurm instructions, and saved experiment logs. See [Reproducibility status](#saved-results-and-reproducibility-status) for the current scope of the submitted materials.

## Research questions

1. Do TDA and DOTA still improve over zero-shot CLIP when the input distribution changes?
2. Can temporal forgetting improve adaptation on changing streams?
3. What does forgetting cost when the target distribution remains fixed?

## Key findings

| Finding | Evidence |
|---|---|
| **The original adapters remain useful under synthetic shifts.** | TDA and DOTA improve over CLIP in all four CIFAR dataset–protocol combinations. |
| **Age-aware replacement improves TDA on changing streams.** | TDA-decay gains 0.91–1.17 percentage points on CIFAR-C and 0.92 points on fMoW, with positive gains on every evaluated seed. |
| **Forgetting has a stationary cost.** | TDA-decay loses 0.34 points on average across 15 stationary benchmarks and is worse than TDA on 13 of them. |
| **Discounting DOTA's statistics gives different outcomes.** | Changes on CIFAR-C range from −0.02 to +0.16 points; fMoW accuracy decreases by 0.32 points; the stationary mean decreases by 0.03 points. |

These findings concern the two tested forgetting rules and transferred parameter settings. Their comparison does not isolate memory representation as the sole cause of the different outcomes.

### Selected results

Accuracy changes relative to each method's own baseline, in **percentage points**:

| Evaluation | TDA-decay − TDA | DOTA-decay − DOTA |
|---|---:|---:|
| CIFAR-10-C, continual | +1.03 | −0.02 |
| CIFAR-10-C, gradual | +1.17 | −0.02 |
| CIFAR-100-C, continual | +0.91 | +0.15 |
| CIFAR-100-C, gradual | +1.17 | +0.16 |
| fMoW, accuracy over all images | +0.92 | −0.32 |
| Stationary benchmarks, mean over 15 datasets | −0.34 | −0.03 |

CIFAR-C and fMoW results are averaged over five stream seeds. Stationary results use one paired run per dataset and weight datasets equally. Differences are computed before rounding. Saved results are under [`results/test/`](results/test/).

## Methods and experimental design

All reported experiments use **CLIP ViT-B/16**, with no backbone updates or backpropagation. Online adaptation uses unlabeled images and CLIP predictions; labels are used for evaluation and offline calibration.

| Method | Memory and update |
|---|---|
| `clip` | Zero-shot CLIP baseline, implemented with TDA's caches disabled. |
| `tda` | Positive and negative example caches, selected through the original entropy-based rule. |
| `tda-decay` | Age-aware replacement using the retention score `r_j × exp(−λ₀ × age_j)`, where `r_j` is one minus the baseline's normalized entropy. Age affects replacement; retained entries keep their original contribution to prediction. |
| `dota` | Online class-level means and covariance statistics fitted using CLIP's soft class assignments. |
| `dota-decay` | Discounts the fitting count before statistical updates, with `γ = 1 − 1/M`. The cumulative count used for fusion with CLIP is preserved. |

The variants retain their respective baselines' scoring functions, configurations, and update order: TDA updates its caches before the current adapted prediction; DOTA predicts before updating its statistics. Memory persists across domain changes and starts fresh for each run. Positive and negative TDA caches retain their baseline capacities of three and two entries per class.

**Calibration.** We select `λ₀ = 0.0001` and `M = 20000` on ImageNet-C by maximizing the equal-weight mean of continual and gradual accuracies, each averaged across five seeds. These values are frozen for the evaluation datasets.

**Protocols.** Continual streams visit 15 corruptions at severity 5. Gradual streams use severities `1 → 3 → 5 → 3 → 1` within each corruption. Each segment contains 5,000 images, giving 75,000 and 375,000 predictions per stream, respectively. A seed determines the sampled image IDs and display order; methods receive the same stream. The synthetic protocols share the sampled underlying image IDs across corruptions and severity stages.

**Exploratory code.** The repository also supports recurring streams and `tda-adaptive`, a drift-dependent retention rule. These are additional experiments outside the report's main comparison.

## Data

Datasets and downloaded CLIP weights are not included in the repository. Prepare datasets under a common directory and pass it with `--data-root`.

| Dataset | Role | Expected layout under the data root |
|---|---|---|
| ImageNet-C | Calibration; 1,000 classes | `imagenet-c/data/<corruption>/severity_<s>/*.parquet` |
| CIFAR-10-C / CIFAR-100-C | Synthetic evaluation; 10 / 100 classes | `CIFAR-10-C/` and `CIFAR-100-C/`, containing corruption arrays and `labels.npy` |
| fMoW | Temporal evaluation; 62 classes, 141,696 images from 2002–2017 | `fmow_v1.1/fmow.pkl` and `fmow_v1.1/images/rgb_img_<id>.png` |
| Stationary benchmarks | Ten cross-domain datasets and five ImageNet benchmarks | TDA's dataset layouts and splits |

The fMoW stream uses **Wild-Time mode 2 with WILDS fMoW v1.1 images**, following the year-ordered BayesTTA protocol. Seeds change only the within-year ordering. We report both accuracy over all images and the unweighted mean of yearly accuracies.

Download instructions and layouts are documented in:

- [`drift-adapter/README.md`](drift-adapter/README.md#2-datasets-and-streams) for CIFAR-C, ImageNet-C, and fMoW;
- [`tda/docs/DATASETS.md`](tda/docs/DATASETS.md) for the stationary benchmarks.

The reduced gradual ImageNet-C protocol requires severities **1, 3, and 5** on disk. The notebook's default ImageNet-C download covers severity 5; obtain the additional severities using the detailed instructions before running gradual calibration. CLIP weights are downloaded automatically on first use.

## Repository structure

```text
tta-computer-vision/
├── README.md
├── tda/                       # Upstream TDA implementation, configurations, and loaders
├── dota/                      # Upstream DOTA implementation, configurations, and loaders
├── drift-adapter/
│   ├── drift_adapter_runner.py # Shared experiment runner and diagnostics
│   ├── drift_tda_methods.py    # TDA retention variants
│   ├── drift_dota_methods.py   # DOTA discounting variant
│   ├── ctta_datasets/          # Dataset readers and deterministic stream construction
│   └── configs/               # Dataset settings and retention defaults
├── cluster/
│   ├── environment.yml        # Environment used on the Bocconi cluster
│   └── run_drift_adapter.sh    # Slurm launcher
├── notebooks/                 # Colab/Kaggle launch notebooks and their generator
└── results/
    ├── calibration/           # Calibration logs and available summary exports
    ├── test/                  # Final evaluation logs and Slurm preparation files
    └── archive/               # Earlier experiments, separate from final evaluation
```

The detailed [runner manual](drift-adapter/README.md) documents arguments, configuration overrides, diagnostics, and implementation details.

## Running the experiments

### 1. Set up the environment

Clone the repository and create the cluster environment:

```bash
git clone https://github.com/pastoridavide/tta-computer-vision.git
cd tta-computer-vision

# On Bocconi HPC, load the Conda module first:
module load miniconda3
conda env create -f cluster/environment.yml
conda activate tta
```

The cluster environment specifies Python 3.10, PyTorch 1.11, torchvision 0.12, and NumPy 1.26.4. The inherited `tda/requirements.txt` and `dota/requirements.txt` contain older upstream dependency lists; use the provided cluster environment or notebook installation procedure for this project.

Model inference requires a **CUDA-capable GPU**. Dataset preparation can run on a CPU and requires sufficient storage. Initial model and dataset downloads also require internet access. On another CUDA-equipped Linux machine, create the environment without the cluster-specific `module load` step.

### 2. Run a small execution check

After preparing CIFAR-10-C, run the following **inside a GPU allocation or GPU-enabled notebook session**. It evaluates five methods on two corruption segments of 200 images each; it is an execution check, not the full report protocol.

```bash
cd drift-adapter
python drift_adapter_runner.py \
  --datasets cifar10c \
  --protocol continual \
  --corruptions gaussian_noise,snow \
  --n-per-domain 200 \
  --stream-seed 0 \
  --methods clip,tda,tda-decay,dota,dota-decay \
  --set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000 \
  --data-root ../dataset/ \
  --log-path ./log
cd ..
```

Replace `../dataset/` with your data directory if necessary.

### 3. Submit the report experiments on HPC

The exact Slurm commands and preparation notes are committed with the results:

| Experiment | Preparation file |
|---|---|
| ImageNet-C calibration | [`calibration_jobs.txt`](results/calibration/imagenetc/calibration_jobs.txt) |
| CIFAR-C evaluation | [`test_ctta_dataset_jobs.txt`](results/test/ctta_dataset/test_ctta_dataset_jobs.txt) |
| Stationary benchmarks | [`test_benchmark_dataset_jobs.txt`](results/test/benchmark_dataset/test_benchmark_dataset_jobs.txt) |

Submit commands from the repository root, using your own Slurm allocation and data location. For example, one CIFAR-10-C continual evaluation with all five seeds is:

```bash
mkdir -p results
# Replace YOUR_ACCOUNT with your Slurm allocation.
sbatch --account=YOUR_ACCOUNT --time=24:00:00 \
  cluster/run_drift_adapter.sh \
  --datasets cifar10c \
  --protocol continual --severity 5 \
  --n-per-domain 5000 --order standard \
  --stream-seed 0,1,2,3,4 \
  --methods clip,tda,tda-decay,dota,dota-decay \
  --set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000
```

The preparation files split longer experiments across jobs and also include the exploratory adaptive method. The report's main comparison uses the five methods listed above.

**Use the explicit report settings.** The retention configuration contains untuned calibration starting points (`λ₀ = 0.001`, `M = 5000`), and the runner's default gradual schedule has nine stages. Reproducing the report requires the overrides above and `--gradual-steps 5` for gradual streams.

### 4. Colab or Kaggle

Open [`test_colab.ipynb`](notebooks/test_colab.ipynb) or [`test_kaggle.ipynb`](notebooks/test_kaggle.ipynb), enable a GPU, and edit the `RUNS` dictionary in the configuration cell. The key for the shared runner is **`drift_adapter`**.

For example, one complete fMoW stream can be launched with:

```python
RUNS = {
    'drift_adapter': {
        'datasets': ['fmow'],
        'args': [
            '--protocol', 'continual',
            '--n-per-domain', '0',
            '--stream-seed', '0',
            '--methods', 'clip,tda,tda-decay,dota,dota-decay',
            '--set',
            'retention.tda-decay.lam0=0.0001',
            'retention.dota-decay.memory=20000',
        ],
    },
}
```

Repeat with seeds 0–4 for the full fMoW evaluation. The notebooks download or locate the datasets, install dependencies, and save `.out`/`.err` logs. ImageNet downloads through Hugging Face require an authorized `HF_TOKEN`. Automatically downloaded data are cleaned up after execution; attached Kaggle datasets are preserved. Download the result logs before ending the session.

The notebooks are generated by [`generate_notebooks.py`](notebooks/generate_notebooks.py). Make persistent notebook changes in that generator and regenerate both platform versions.

## Saved results and reproducibility status

Slurm runs produce `results/drift_adapter_<jobID>.out` and `.err` files. Completed runs are organized under `results/calibration/` and `results/test/`; fMoW logs are under [`results/test/ctta_dataset/fmow/`](results/test/ctta_dataset/fmow/).

Logs record configurations, seed/protocol settings, accuracies, and provenance. For CTTA streams, hashes of sampled rows and display order help check that comparisons use matching streams. Diagnostics include per-segment accuracies, accuracy windows, positive-cache provenance, retention statistics, and timings.

**Current scope:** the repository includes the inference code, launch instructions, saved logs, and calibration summary exports. The full local result-collection and table/figure-generation workflow is not yet included in Git. Saved outputs can be inspected directly, but regenerating all paper tables and plots currently requires those additional post-processing scripts. Earlier files under `results/archive/` are historical experiments and should be kept separate from the final report results.

For interpreting the reported diagnostics:

- First/last-window comparisons use 1,000 images at each end of the **14 post-initial corruption domains** in continual CIFAR-C streams.
- The stale-cache statistic measures the **positive cache**, sampled every 100 images in the reported runs. An earlier-domain entry is not necessarily harmful.
- Paired gains are computed before rounding. Standard deviations across seeds describe sensitivity to stream sampling/order, not uncertainty over independently collected datasets.

## Limitations

- **Transferred settings:** one forgetting parameter per adapter is selected on ImageNet-C. Both selected values lie at the slow-forgetting edge of the tested grids.
- **Scope of the comparison:** the adapters use different memory representations and different forgetting mechanisms; the experiments do not isolate either factor on its own.
- **Data dependence:** synthetic streams reuse underlying images across corruptions/severities; fMoW ordering seeds reuse the same images, and yearly class-frequency changes were not measured.
- **Stationary evaluation:** one paired run is used per dataset. The reported ImageNet-A evaluation contains 6,862 of 7,500 images.
- **Calibration overlap:** the clean ImageNet control shares underlying validation images with ImageNet-C, so it is not an evaluation on independent base images.
- **Runtime:** logged timings depend on hardware, warm-up, and data loading. The cluster and Kaggle experiments use different software/hardware environments.

## Authors and acknowledgements

**Davide Pastori, Sara Pulidori, and Anna Ciapparelli** — Bocconi University.

Developed as coursework for *Deep Learning for Computer Vision*. The project builds on the authors' official TDA and DOTA implementations and adopts the chronological fMoW protocol and prompts used by BayesTTA. The upstream licenses are retained in [`tda/LICENSE`](tda/LICENSE) and [`dota/LICENSE`](dota/LICENSE).

## References

- **CLIP:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- **TDA:** Karmanov et al., *Efficient Test-Time Adaptation of Vision-Language Models*, CVPR 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Karmanov_Efficient_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2024_paper.html) · [Code](https://github.com/kdiAAA/TDA).
- **DOTA:** Han et al., *Distributional Test-Time Adaptation of Vision-Language Models*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d24189d251aa453b6d2eb3421ec48bcc-Abstract-Conference.html) · [Code](https://github.com/skylineeeeen/DOTA).
- **BayesTTA:** Cui et al., *Continual-Temporal Test-Time Adaptation for Vision-Language Models via Gaussian Discriminant Analysis*, 2025. [Paper](https://arxiv.org/abs/2507.08607).
- **Corruption benchmarks:** Hendrycks and Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019.
- **Continual protocols:** Wang et al., *Continual Test-Time Domain Adaptation*, CVPR 2022.
- **fMoW:** Christie et al., *Functional Map of the World*, CVPR 2018.
