# Adapting to a Changing World: Temporal Forgetting for CLIP

**Across synthetic corruption streams and chronological satellite imagery.**

Vision-language models such as CLIP enable zero-shot image classification, but their predictions may become less reliable as conditions change. Memory-based, training-free test-time adaptation uses unlabeled test images to adjust predictions during inference. Under continual distribution shifts, this memory may retain outdated evidence.

We study temporal forgetting in two training-free adaptation methods that keep CLIP's backbone frozen: TDA, which stores selected examples in a cache, and DOTA, which maintains class-level distributional statistics. We introduce age-aware cache replacement for TDA and discounted statistical updates for DOTA. Forgetting parameters are calibrated on ImageNet-C and transferred unchanged to CIFAR-C corruption streams, a chronological fMoW satellite stream, and 15 stationary benchmarks. 

TDA-decay improves accuracy over TDA by 0.91–1.17 percentage points across the synthetic streams and by 0.92 points on fMoW, with improvements on every evaluated seed, but loses 0.34 points on stationary benchmarks on average. DOTA-decay produces only small changes on synthetic streams, reduces fMoW accuracy by 0.32 points, and is nearly neutral on stationary benchmarks. These results suggest that temporal forgetting can benefit example-based memory under changing conditions, but its value depends on the memory representation and must be weighed against performance on stable domains.

> Team project for **Deep Learning for Computer Vision**, Bocconi University. Main experiments were run on the **Bocconi HPC cluster**; fMoW experiments were run on **Kaggle**. The repository includes implementations, configurations, launch instructions, saved logs, paper figures and CSV tables, and a [results-reproduction notebook](results/reproduce_results.ipynb). Start with [Reproducing the reported results](#reproducing-the-reported-results) to rebuild the analysis from saved logs on a CPU.

## Research questions

1. Do TDA and DOTA still improve over zero-shot CLIP when the input distribution changes?
2. Can temporal forgetting improve adaptation on changing streams?
3. What does forgetting cost when the target distribution remains fixed?

## Results

Accuracy changes relative to each method's own baseline, in **percentage points**:

| Evaluation | TDA-decay − TDA | DOTA-decay − DOTA |
|---|---:|---:|
| CIFAR-10-C, continual | +1.03 | −0.02 |
| CIFAR-10-C, gradual | +1.17 | −0.02 |
| CIFAR-100-C, continual | +0.91 | +0.15 |
| CIFAR-100-C, gradual | +1.17 | +0.16 |
| fMoW, accuracy over all images | +0.92 | −0.32 |
| Stationary benchmarks, mean over 15 datasets | −0.34 | −0.03 |

CIFAR-C and fMoW results are averaged over five stream seeds. Stationary results use one paired run per dataset and weight datasets equally. Paired differences are computed before rounding. [Full synthetic accuracies](results/paper/tables/synthetic_results.csv) include zero-shot CLIP and both adapter baselines, which improve over CLIP in all four CIFAR dataset–protocol combinations.

### Behavior after a domain change

<p align="center">
  <img src="results/paper/figures/first_last.png" width="480" alt="Paired accuracy gains for TDA-decay and DOTA-decay on the first and last 1,000 images after corruption changes on CIFAR-10-C and CIFAR-100-C.">
</p>

Mean paired accuracy gains on the first and last 1,000 images of each of the **14 post-initial corruption domains** in continual CIFAR-C streams. Error bars show standard deviation across five seeds. TDA-decay's gains are larger late in each domain; DOTA-decay shows smaller changes.

Across CIFAR-C and fMoW, earlier-domain examples occupy 78–92% of TDA's positive cache on average, compared with 5–27% for TDA-decay. This diagnostic measures cache turnover; an older entry is not necessarily harmful.

### Chronological satellite stream: fMoW

![Accuracy across the chronological fMoW stream and image-weighted mean accuracy for TDA, TDA-decay, DOTA, and DOTA-decay.](results/paper/figures/fmow.png)

The stream contains 141,696 images from 2002–2017. Curves show yearly accuracy, with standard-deviation bands across five within-year orderings. The right panel reports accuracy weighted over all images. TDA-decay improves over TDA by 0.92 points, while DOTA-decay loses 0.32 points; **DOTA remains the strongest method overall**. See the [yearly results and image counts](results/paper/tables/fmow_yearly_results.csv).

### Stationary control

![Mean top-1 accuracy on ten cross-domain datasets, five ImageNet benchmarks, and all fifteen stationary datasets.](results/paper/figures/benchmarks.png)

Group means weight datasets equally, using one paired run per dataset. TDA-decay loses 0.34 points overall and is worse than TDA on 13 of 15 datasets, with the largest loss on EuroSAT (−1.57). DOTA-decay is nearly neutral (−0.03). The figure's “Out-of-distribution” panel groups the five ImageNet benchmarks, including clean ImageNet. [Full per-dataset results](results/paper/tables/stationary_benchmarks.csv) are available as CSV.

These findings concern the two tested forgetting rules and transferred parameter settings. Their comparison does not isolate memory representation as the sole cause of the different outcomes.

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

**Calibration.** We select `λ₀ = 0.0001` and `M = 20000` on ImageNet-C by maximizing the equal-weight mean of continual and gradual accuracies, each averaged across five seeds. These values are frozen for the evaluation datasets. See the [complete calibration grid](results/paper/tables/calibration_results.csv) and [hyperparameters](results/paper/tables/hyperparameters.csv).

**Protocols.** Continual streams visit 15 corruptions at severity 5. Gradual streams use severities `1 → 3 → 5 → 3 → 1` within each corruption. Each segment contains 5,000 images, giving 75,000 and 375,000 predictions per stream, respectively. A seed determines the sampled image IDs and display order; methods receive the same stream. The synthetic protocols share the sampled underlying image IDs across corruptions and severity stages.

![Continual streams change corruption abruptly at severity 5; gradual streams vary severity through 1, 3, 5, 3, and 1 within each corruption.](results/paper/figures/protocols.png)

The diagram illustrates three of the 15 corruptions using ImageNet-C examples.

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
    ├── reproduce_results.ipynb # Rebuild numerical tables, diagnostics, and result plots from logs
    ├── paper/
    │   ├── figures/           # Protocol illustration and three result figures
    │   └── tables/            # Five CSV tables accompanying the report
    ├── calibration/           # Calibration logs and available summary exports
    ├── test/                  # Final evaluation logs and Slurm preparation files
    └── archive/               # Earlier experiments, separate from final evaluation
```

The detailed [runner manual](drift-adapter/README.md) documents arguments, configuration overrides, diagnostics, and implementation details.

## Reproducing the reported results

[`results/reproduce_results.ipynb`](results/reproduce_results.ipynb) parses the saved `.out` logs directly and rebuilds the numerical results and three result plots. **No GPU, datasets, or CLIP weights are needed for this analysis.**

Clone the repository and create a small CPU environment:

```bash
git clone https://github.com/pastoridavide/tta-computer-vision.git
cd tta-computer-vision

conda create -n tta-results python=3.10 numpy pandas matplotlib jupyterlab
conda activate tta-results
jupyter lab results/reproduce_results.ipynb
```

Open the notebook and run all cells. It accepts a working directory of either the repository root or `results/`, and reconstructs:

- ImageNet-C calibration grids and the selected forgetting parameters;
- CIFAR-C baseline accuracies, paired gains, and first/last-window comparisons;
- fMoW yearly accuracies, image counts, and aggregate results;
- stationary benchmark results and group means;
- stale-cache diagnostics and numerical claims from the report.

The notebook generates the first/last-window, fMoW, and stationary benchmark plots inline. Its final section checks **399 reported values** against the reconstructed results, using explicit tolerances for rounding. Historical runs under `results/archive/` are excluded.

**Output files.** The notebook displays tables and plots in its cells. It does not automatically overwrite the committed CSVs or PNGs under [`results/paper/`](results/paper/). Those files provide the paper's exported figures and rounded tables; the notebook recomputes results from the unrounded run records. The stream-protocol diagram is a separate illustration of the experimental setup.

## Running new experiments

The following steps rerun model inference and require the datasets and a CUDA-capable GPU. After cloning the repository, work from its root directory.

### 1. Set up the environment

Create the cluster environment:

```bash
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

The Colab and Kaggle launch notebooks are generated by [`generate_notebooks.py`](notebooks/generate_notebooks.py). Make persistent changes to those launch notebooks in the generator and regenerate both platform versions. The separate results-reproduction notebook is under `results/`.

## Saved logs and paper assets

Slurm runs produce `results/drift_adapter_<jobID>.out` and `.err` files. Completed runs are organized under `results/calibration/` and `results/test/`; fMoW logs are under [`results/test/ctta_dataset/fmow/`](results/test/ctta_dataset/fmow/).

Logs record configurations, seed/protocol settings, accuracies, and provenance. For CTTA streams, hashes of sampled rows and display order help check that comparisons use matching streams. Diagnostics include per-segment accuracies, accuracy windows, positive-cache provenance, retention statistics, and timings.

Use the [results-reproduction notebook](results/reproduce_results.ipynb) to analyze these logs. The report assets are organized under [`results/paper/`](results/paper/):

| CSV table | Contents |
|---|---|
| [`synthetic_results.csv`](results/paper/tables/synthetic_results.csv) | CLIP, TDA, DOTA, and decay variants on the four CIFAR-C dataset–protocol combinations. |
| [`stationary_benchmarks.csv`](results/paper/tables/stationary_benchmarks.csv) | All 15 stationary datasets and three group means. |
| [`hyperparameters.csv`](results/paper/tables/hyperparameters.csv) | Baseline settings and selected forgetting values. |
| [`calibration_results.csv`](results/paper/tables/calibration_results.csv) | The complete ImageNet-C forgetting-parameter grids. |
| [`fmow_yearly_results.csv`](results/paper/tables/fmow_yearly_results.csv) | Yearly accuracies, image counts, and unweighted yearly and image-weighted summaries. |

Accuracy columns ending in `_pct` use percent; changes ending in `_pp` use percentage points. Values retain the paper's rounding, so a printed change may differ by 0.01 from subtracting two separately rounded accuracies. In the stationary CSV, filter `row_type=dataset` before computing dataset averages, to avoid counting the summary rows again.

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

**Sara Pulidori, Anna Ciapparelli, and Davide Pastori** — Bocconi University.

Developed as coursework for *Deep Learning for Computer Vision*. The project builds on the authors' official TDA and DOTA implementations and adopts the chronological fMoW protocol and prompts used by BayesTTA. The upstream licenses are retained in [`tda/LICENSE`](tda/LICENSE) and [`dota/LICENSE`](dota/LICENSE).

## References

- **CLIP:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- **TDA:** Karmanov et al., *Efficient Test-Time Adaptation of Vision-Language Models*, CVPR 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Karmanov_Efficient_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2024_paper.html) · [Code](https://github.com/kdiAAA/TDA).
- **DOTA:** Han et al., *Distributional Test-Time Adaptation of Vision-Language Models*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d24189d251aa453b6d2eb3421ec48bcc-Abstract-Conference.html) · [Code](https://github.com/skylineeeeen/DOTA).
- **BayesTTA:** Cui et al., *Continual-Temporal Test-Time Adaptation for Vision-Language Models via Gaussian Discriminant Analysis*, 2025. [Paper](https://arxiv.org/abs/2507.08607).
- **Corruption benchmarks:** Hendrycks and Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019.
- **Continual protocols:** Wang et al., *Continual Test-Time Domain Adaptation*, CVPR 2022.
- **fMoW:** Christie et al., *Functional Map of the World*, CVPR 2018.
