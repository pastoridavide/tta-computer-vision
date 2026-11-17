# drift-adapter: TDA and DOTA memory retention under continual distribution shift

Second study of the project. Instead of i.i.d. test sets, the test stream **changes distribution
over time** (continual test-time adaptation, CTTA): the frozen CLIP sees, one image at a time, a
sequence of corruption domains that can change gradually and come back later.

**Question.** TDA keeps a cache entry only because it has low entropy, regardless of age. After a
domain shift the cache may stay full of confident but stale entries from the previous domain. Does a
cache that forgets (with a fixed or a drift-driven decay) adapt better, at the same memory budget?
The same question for DOTA, whose per-class Gaussians are cumulative means over the whole stream
(every new image moves them by ~1/t): does a DOTA that forgets follow the domains better?

## How TDA and DOTA are reused

- **`tda` is the original code.** `drift_adapter_runner.py` imports `tda/tda_runner.py` (never copied) and calls
  its `main()`. The only thing it replaces is `build_test_data_loader`, so that dataset names like
  `cifar10c` return a stream loader from `ctta_datasets/`, as a new file in `tda/datasets/` would.
  CLIP loading, seeds, config handling, caches and prints are all TDA's.
- **Single-domain datasets.** The CoOp/OOD names of TDA/DOTA (`I A V R S caltech101 dtd eurosat fgvc
  food101 oxford_flowers oxford_pets stanford_cars sun397 ucf101`) are also accepted: they get TDA's
  own loader unchanged (its shuffled order, seed 1, as the standalone `tda` / `dota` jobs) as a
  one-segment stream, so `recovery` is empty and `--grid` is not applied (plain methods only).
- **`clip`** is the same TDA code with both caches disabled (CLIP zero-shot on the same stream).
- **Our variants** run `drift_tda_methods.py`, a copy of `tda_runner.py` that only adds the retention rules.
  `diff ../tda/tda_runner.py drift_tda_methods.py` shows every change.
- **`dota` is the original code** too: `dota/dota.py` imported (never copied), its `main()` called with
  the same two swaps (stream loader; config = the yaml's `dota` block). DOTA's log lines go to stdout.
- **Our DOTA variants** run the same `dota.main()` with its `DOTA` class swapped for `DotaDecay`
  (`drift_dota_methods.py`), a subclass that only changes `fit`; nothing of `dota.py` is copied.
- `clip/` and the ImageNet class names come from `tda/` for every method; `utils.py` is `tda/`'s for
  the TDA family and `dota/`'s for the DOTA family (it adds `get_clip_logits_aug`).

## Methods (`--methods`)

What happens when a class queue is full (3 positive / 2 negative slots, TDA's values) and a new
sample arrives:

| Method | Code | Who leaves the full queue | What it tests |
|---|---|---|---|
| `clip` | `tda_runner.py`, caches off | no cache | is adaptation useful at all |
| `tda` | `tda_runner.py` | highest-entropy entry, if the new one is more confident; age ignored | TDA as published |
| `tda-decay` | `drift_tda_methods.py` | lowest `(1-H)·exp(-lam0·age)` | forgetting at a fixed speed |
| `tda-adaptive` | `drift_tda_methods.py` | lowest `(1-H)·exp(-(A_c(t)-A_c(t_j)))`; the class clock `A_c` speeds up when the recent features of class `c` move away from the cached ones | **ours** |

DOTA has no queue: each class keeps a soft-label weighted mean and covariance, updated after every
image with weight `c` on the old values, and DOTA's logits enter the prediction with weight
`min(rho·mean(c), eta)` (trust grows with the images seen).

| Method | Code | How old images count in the class means/covariances | What it tests |
|---|---|---|---|
| `dota` | `dota.py` | all equally (cumulative mean) | DOTA as published |
| `dota-decay` | `drift_dota_methods.py` | weight `gamma^age`, `gamma = 1 - 1/memory`; the trust weight keeps DOTA's own count | forgetting at a fixed speed |

Until 2026-11-17 the TDA variants were called `decay` / `adaptive`, and three more methods existed:
`fifo` (drop the oldest entry), `oracle` and `dota-oracle` (memory reset at the true domain
switches). They were removed; old `.out` files keep those names (`cluster/collect_results.py` maps
`decay` / `adaptive` to the new names).

Formulas: docstrings of `drift_tda_methods.py` and `drift_dota_methods.py`. Hyperparameters:
`configs/<dataset>.yaml` for the CTTA datasets (TDA's cache values, DOTA's values in a `dota:`
block); for the CoOp/OOD datasets TDA's `tda/configs/` and DOTA's `dota/configs/vit/` (its flat keys
put under `dota:` by the runner). Every dataset also gets the untuned `retention:` block of
`configs/retention.yaml`, ignored by the original TDA and DOTA. `dota*` need `--backbone ViT-B/16` (DOTA's only one).

## Streams (`ctta_datasets/streams.py`)

| Protocol | Sequence | Notes |
|---|---|---|
| `continual` | 15 corruptions once, severity 5, CoTTA order | standard CTTA |
| `recurring` | the continual sequence × `--rounds` | returning domains, fresh images each round when the split is large enough (`--no-fresh` = same images) |
| `gradual` | per corruption severity 1→5→1 | CIFAR-C only (ImageNet-C is downloaded at severity 5 only) |

`--order random` permutes the corruptions (`--stream-seed`), `--n-per-domain` sets images per visit.
Images are shuffled within each visit (the ImageNet-C mirror is sorted by class). The stream is
built once and identical for all methods of a run. `--stream-seed` picks the permutation of the
images (and the order with `--order random`): `--stream-seed 0/1/2` give three streams for a mean ±
std, in calibration and in the final test alike. With `fresh` (default), round r of a recurring or
gradual stream takes rows `r·n .. (r+1)·n` of the permutation; with `--offset 0` (default, the
stream of the earlier jobs) rounds that do not fit in the split wrap around and reuse earlier images
(a `warning:` line says so). `--offset K` takes rows `K + r·n .. K + (r+1)·n` instead and never wraps:
`K + rounds·n` larger than the split (`--n-per-domain 0` = all the rows after K) fails before CLIP
loads. Also before CLIP loads, the stream is checked on disk: every corruption it needs (the 15
standard ones, or `--corruptions` / an explicit `--order` list) present, and every (corruption,
severity) it visits with at least the rows the stream takes from it (gradual: all severities).

## Running

```bash
cd drift-adapter
python drift_adapter_runner.py --datasets cifar10c/cifar100c/imagenetc --protocol recurring --rounds 3 --n-per-domain 2000 \
    --methods clip,tda,tda-decay,tda-adaptive,dota,dota-decay --data-root ../dataset/ --log-path ./log \
    [--set retention.tda-adaptive.kappa=0.2 positive.alpha=1.0 dota.rho=0.01 retention.dota-decay.memory=2000] \
    [--grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]' --grid tda-decay 'lam0=[1e-4,3e-3]'] \
    [--stream-seed 1] [--offset 0] [--acc-every 500]
```

Datasets run one after the other (`--datasets a/b/c`, as in TDA; `--dataset a` is an alias kept for
the notebooks); all methods run on each dataset's stream. A dataset that fails is skipped.
`--set KEY=VALUE` changes any yaml value for the whole job (numbers like `1e-4` are read as numbers).
A `--set retention.<block>.<key>` must name a block and key of `configs/retention.yaml` (old names such
as `retention.decay.lam0` fail with a hint), and every retention value, after `--set` and in the grid,
must be finite with `lam0`, `kappa`, `delta` >= 0, `0 <= momentum < 1`, `memory > 1`: checked before
CLIP loads. A run that fails is reported (`!!!! <run> failed on <dataset>`) and the next run goes on;
the job exits with an error listing the failed runs.

### Parameter sweep (`--grid`)

One-at-a-time sweep of **our** retention parameters only, in one job and on one stream:
`--grid METHOD key=[v1,v2,...] [key2=[...]]`, repeatable (quote the tokens with brackets in the shell).

| Method | Sweepable keys (`configs/retention.yaml`) |
|---|---|
| `tda-decay` | `lam0` |
| `tda-adaptive` | `lam0`, `kappa`, `delta`, `momentum` |
| `dota-decay` | `memory` (`gamma = 1 - 1/memory`) |

The paper parameters (TDA's `positive` / `negative`, DOTA's block, the borrowed values in
`configs/<ds>.yaml`) are never swept. The method must be in `--methods`: its plain run is the
**center** = `retention.yaml` after `--set` (so `--set retention.tda-decay.lam0=3e-3` moves the
center). Then each grid value runs once with the other keys at the center; a value equal to the center
is dropped, and several keys add up (2 + 3 values = 5 extra runs, never a product). Each run is
labelled with the one value that differs, in a canonical form (integral values without `.0`, so
`memory=[2e3]` and `[2000]` give `dota-decay[memory=2000]`; otherwise the float's repr, `1e-4` →
`0.0001`), e.g. `tda-decay[lam0=0.0001]`, in the output and in `summary.csv`
(`drift-tda-decay[lam0=0.0001]`). The grid applies to the CTTA datasets only; a CoOp/OOD
dataset in the same job runs the plain methods. The plan (runs per dataset, total passes) is printed
before CLIP loads, and every argument and data check fails there too. Each grid value costs one full
pass of its method (times in `cluster/run_drift_adapter.sh`).

**Calibration and test.** The workflow is: a grid job on a whole CTTA dataset with 2-3 stream seeds
(`--stream-seed 0/1/2`, one job each), choose the values by the mean over the seeds; then a test
job without `--grid` on the other datasets with the chosen values via `--set`, together with
`clip`, `tda` and `dota` in the same job (same stream, same GPU). `--offset` (another portion of the
permutation) stays available but is not the main path.

Cluster: `sbatch cluster/run_drift_adapter.sh [same args]` (default: all 3 datasets, continual, 5,000 images per domain) → everything in `results/drift_adapter_<jobID>.out`,
then `python cluster/collect_results.py` as for the other methods.

### Output

Logged to stdout and, with `--log-path`, also to `<log-path>/<dataset>_<protocol>_<date>.log` plus
one line per run in `<log-path>/results.jsonl` (with `variant` = the label and `overrides` = the
grid value). For each run (`<m>` = method or grid label):

```
plan: {'cifar10c': 8} runs per dataset = 8 passes                                  <- once, before CLIP
protocol: recurring rounds=3 n=2000 severity=5 order=standard seed=0 window=200   <- once per dataset
==== method: tda-adaptive (drift_tda_methods.main) ====
Processing cifar10c dataset.                      <- TDA's own prints
---- TDA's test accuracy: xx.xx. ----             <- every 1000 images and at the end (TDA)
[segment 3/45] snow@5 round 0: accuracy xx.xx     <- at the end of every domain visit
cifar10c results (tda-adaptive): {'accuracy': ..., 'recovery': ...}
cifar10c diagnostics (tda-adaptive): {'per_round': [...], 'per_segment': [...], 'acc_series': [...], ...}
---- tda-adaptive accuracy on cifar10c recurring stream: xx.xx | recovery@200: xx.xx | per round: [...] | x.xx ms/image ----
...
cifar10c timing: {'clip': {'seconds': ..., 'ms_per_image': ..., 'vs_clip': 1.0}, ...}   <- after all runs
```

`protocol:` adds `offset=K` only when `K != 0`; for `gradual` it prints `severities=1,2,3,4,5,4,3,2,1`
instead of `severity=5`.

Results (→ `results/summary.csv` via `python cluster/collect_results.py`, one row per run named
`drift-<m>`, columns `accuracy`, `recovery`, `protocol`, `clip_same_stream` / `dota_same_stream` =
the `clip` / `dota` run of the same job):
- `accuracy`: whole stream (same number as TDA's last print).
- `recovery`: accuracy on the first `--window` images after each domain switch.

Diagnostics (log only):
- `per_round`: accuracy of each pass of a recurring stream; `per_segment`: of each domain visit
  (block), from which per-severity / per-phase accuracies of a gradual stream are derived offline.
- `acc_series`: accuracy of every window of `--acc-every` steps (default 500, `0` = off; the last
  window may be shorter).
- `retention` (`tda-decay`, `tda-adaptive`): per segment, for the `positive` and `negative` cache,
  `updates` (cache insertions attempted), `mean_rate` (rate that advances the class clock: `lam0`, plus
  `kappa·max(0, d_c - delta)` for `tda-adaptive`), and for `tda-adaptive` only `mean_discrepancy` (`d_c`)
  and `frac_above_delta` (fraction of updates with `d_c > delta`). Read before each update, i.e. the
  values that drive the clock since the class's previous update.
- `timing`: wall time of the run (`seconds`) and `ms_per_image`, from the hand-over of the stream to the
  end of the method's `main()` (CLIP text classifier + the per-image loop; CLIP loading and stream
  building excluded; `torch.cuda.synchronize()` before reading the clock). The dataset's final
  `timing` line adds `vs_clip` = ratio to the `clip` run of the same dataset in the same job
  (`None` without `clip`). The first run of a job also pays the GPU warm-up.
- `stale_cache`: mean fraction of positive-cache entries inserted in another domain (measured
  every `--diag-every` steps; the methods never see domains). `None` for the DOTA family.
- `trust_weight` (DOTA family): weight of DOTA's logits at the end of the stream;
  `c_fit_mean` (`dota-decay`): mean discounted count, i.e. how many images the class means remember.

For the DOTA family the method lines are DOTA's own log lines (timestamped, on stdout) instead of
TDA's prints.

Per-step results come from read-only hooks around `cls_acc` and TDA's update functions (they
record and return the original values unchanged) and around DOTA's model constructor (keeps the
model to read its counts at the end).

## Data

On the cluster the datasets are downloaded by hand; the Colab/Kaggle notebooks download them
automatically (CIFAR-C tars extracted while downloading, without the 4 extra corruptions
`speckle_noise gaussian_blur spatter saturate`; ImageNet-C one parquet per corruption).

| Dataset | Source | Disk | Layout under `--data-root` |
|---|---|---|---|
| CIFAR-10-C | Zenodo 2535967 | 2.9 GB (2.3 GB kept) | `CIFAR-10-C/<corruption>.npy`, `labels.npy` |
| CIFAR-100-C | Zenodo 3555552 | 2.9 GB (2.3 GB kept) | `CIFAR-100-C/...` |
| ImageNet-C sev. 5 | HF `WNJXYK/TTA-ImageNet-C` (parquet) | 10.6 GB | `imagenet-c/data/<corruption>/severity_5/*.parquet` |

ImageNet-C needs `pyarrow` (in `cluster/environment.yml`). Its labels follow the sorted-WordNet-id
order, the same as TDA's ImageNet class names. Our ImageNet-C subset is a seeded random sample, not
RobustBench's fixed 5,000-image list used by CoTTA.

## Layout

```
drift_adapter_runner.py  entry point: builds the stream, runs each method's main(), stream metrics, logs
drift_tda_methods.py     copy of tda/tda_runner.py + retention policies (tda-decay, tda-adaptive)
drift_dota_methods.py    DotaDecay, subclass of dota/dota.py's DOTA (dota-decay)
ctta_datasets/           corruptions.py (CIFAR-C / ImageNet-C readers), streams.py, loader.py
configs/                 TDA cache values + DOTA values per CTTA dataset; retention.yaml for every dataset
docs/                    local only (gitignored): group proposal, dataset research
```
