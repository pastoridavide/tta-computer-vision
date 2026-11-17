# drift-adapter: TDA and DOTA memory retention under continual distribution shift

User manual of the drift-adapter pipeline (`drift_adapter_runner.py`). Everything below matches the
code in this folder; when in doubt, `python drift_adapter_runner.py --help` and the module docstrings
are the reference.

## 1. The study

Instead of an i.i.d. test set, the frozen CLIP sees a test stream whose **distribution changes over
time** (continual test-time adaptation, CTTA): one image at a time, a sequence of corruption domains
that can change abruptly or gradually and can come back. TDA keeps a cache entry only because it has
low entropy, regardless of its age, so after a domain shift the cache may stay full of confident but
stale entries. DOTA's per-class Gaussians are cumulative means over the whole stream (every new image
moves them by ~1/t). **Question:** does a memory that forgets (at a fixed speed, or at a speed driven by
the measured drift) adapt better, at the same memory budget? The single-domain CoOp/OOD benchmarks of
TDA/DOTA serve as a negative control (forgetting should not hurt there).

### Methods (`--methods`)

| Method | Code that runs | What changes w.r.t. the paper | Paper code? |
|---|---|---|---|
| `clip` | `tda/tda_runner.py`, both caches disabled | no adaptation: CLIP zero-shot on the same stream | yes (TDA, caches off) |
| `tda` | `tda/tda_runner.py` | nothing: a full class queue drops its highest-entropy entry if the new one is more confident, age ignored | **yes, unmodified** |
| `tda-decay` | `drift_tda_methods.py` | a full queue drops the lowest `r_j · exp(-lam0 · (t - t_j))`, `r_j = 1 -` normalised entropy | ours |
| `tda-adaptive` | `drift_tda_methods.py` | a full queue drops the lowest `r_j · exp(-(A_c(t) - A_c(t_j)))`; the class clock `A_c` advances by `lam0 + kappa · max(0, d_c - delta)` per image, `d_c = 1 - cos(recent_c, memory_c)` (EMA of the recent features of class `c` vs mean of its cached keys) | **ours (main method)** |
| `dota` | `dota/dota.py` | nothing: class means/covariances are cumulative means | **yes, unmodified** |
| `dota-decay` | `dota/dota.py` with `DOTA` swapped for `DotaDecay` (`drift_dota_methods.py`) | old images weigh `gamma^age` in the class means/covariances, `gamma = 1 - 1/memory`; the trust weight `min(rho · mean(c), eta)` keeps DOTA's own count `c` (forgetting acts on a separate count `c_fit`) | ours |

In both TDA variants a full queue replaces its lowest-retention entry only if the new sample's
retention (age 0) is higher. Formulas in the docstrings of `drift_tda_methods.py` and
`drift_dota_methods.py`.

**History.** Until 2026-11-17 the TDA variants were called `decay` / `adaptive`, and three more
methods existed: `fifo` (drop the oldest entry), `oracle` and `dota-oracle` (memory reset at the true
domain switches). They were removed; old `.out` files keep those names. `cluster/collect_results.py`
maps `decay` → `drift-tda-decay` and `adaptive` → `drift-tda-adaptive`; the removed methods stay in
`summary.csv` as history (`drift-fifo`, `drift-oracle`, ...). `--set retention.decay.*` and the
other old block names fail with a hint.

### How TDA and DOTA are reused (design rules)

- **`tda` and `dota` are the published code**: `tda/tda_runner.py` and `dota/dota.py` are imported
  from `../tda` and `../dota` (never copied) and their `main()` is called. The runner only swaps
  `build_test_data_loader` (a CTTA name such as `cifar10c` returns a stream loader from
  `ctta_datasets/`, as a new file in `tda/datasets/` would; CoOp/OOD names get TDA's own loader) and
  `get_config_file` (the config described in §4), and wraps `cls_acc` / `update_cache` with read-only
  recorders that return the original values unchanged. CLIP loading, seeds, config prints, caches,
  prediction and per-step loop are TDA's / DOTA's.
- **`drift_tda_methods.py`** is a copy of `tda_runner.py` that only adds the retention rule
  (`update_cache_retention`, `RetentionState`) and passes `cfg['retention']` to `run_test_tda`.
  `diff ../tda/tda_runner.py drift_tda_methods.py` shows every change.
- **`drift_dota_methods.py`**: `DotaDecay`, a subclass of `dota.DOTA` that only overrides `fit`;
  installed through `dota_factory`, because `DOTA.__init__` calls `super(DOTA, self)` on the module
  global. Nothing of `dota.py` is copied.
- `clip/`, `datasets/` and the ImageNet class names come from `tda/` for every method; `utils.py` is
  `tda/`'s for the TDA family and `dota/`'s for the DOTA family (it adds `get_clip_logits_aug`).
  Consequence: dataset `I` uses TDA's ImageNet loader (torchvision `ImageNet`, needs `meta.bin`) for
  the DOTA family too.
- DOTA's log lines are sent to stdout (logging is configured before `dota.main()`), so no DOTA log
  file is written.

## 2. Datasets and streams

### Two kinds of dataset

| Kind | Keys | Stream | Config |
|---|---|---|---|
| CTTA | `cifar10c`, `cifar100c`, `imagenetc` | built from the stream arguments (below) | `configs/<ds>.yaml` + `configs/retention.yaml` |
| CoOp/OOD | `I A V R S caltech101 dtd eurosat fgvc food101 oxford_flowers oxford_pets stanford_cars sun397 ucf101` | TDA's own test loader, unchanged (shuffled, seed 1: the same order as the standalone `tda` / `dota` jobs), as **one segment** | `tda/configs/` + `dota/configs/vit/` + `configs/retention.yaml` |

**None of the stream arguments apply to CoOp/OOD datasets** (`--protocol`, `--severity`,
`--n-per-domain`, `--rounds`, `--order`, `--no-fresh`, `--corruptions`, `--stream-seed`, `--offset`
are ignored; `--grid` is not applied, plain methods only). Their `protocol:` line reads
`single (TDA order, seed 1)` and `recovery` is `None`. Both kinds can be mixed in one job
(`--datasets cifar10c/eurosat`). CoOp/OOD layout: `tda/docs/DATASETS.md`.

### CTTA data: download and layout

On the cluster the datasets are downloaded by hand (check `lquota` first); the Colab/Kaggle
notebooks download them automatically (CIFAR-C tars extracted while downloading, without the 4
extra corruptions `speckle_noise gaussian_blur spatter saturate`; ImageNet-C one parquet per
corruption).

| Dataset | Source | Disk | Layout under `--data-root` |
|---|---|---|---|
| CIFAR-10-C | Zenodo 2535967: `https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1` | 2.9 GB (2.3 GB without the 4 extras) | `CIFAR-10-C/<corruption>.npy`, `CIFAR-10-C/labels.npy` |
| CIFAR-100-C | Zenodo 3555552: `https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1` | 2.9 GB (2.3 GB) | `CIFAR-100-C/<corruption>.npy`, `CIFAR-100-C/labels.npy` |
| ImageNet-C, severity 5 | HF dataset `WNJXYK/TTA-ImageNet-C`, files `data/<corruption>/severity_5/data-00000.parquet` | 10.6 GB | `imagenet-c/data/<corruption>/severity_5/*.parquet` |

```bash
# CIFAR-C (the tar extracts to CIFAR-10-C/ or CIFAR-100-C/)
cd <DATA> && wget -O CIFAR-10-C.tar 'https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1' \
    && tar -xf CIFAR-10-C.tar && rm CIFAR-10-C.tar
# ImageNet-C: one parquet per corruption (15 files)
python -c "from huggingface_hub import hf_hub_download as d
for c in ['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
          'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']:
    d('WNJXYK/TTA-ImageNet-C', f'data/{c}/severity_5/data-00000.parquet', repo_type='dataset', local_dir='imagenet-c')"
```

(`wget`, `tar` and `huggingface_hub` are not in the cluster docs.) CIFAR-C has 10,000 images per
(corruption, severity), all 5 severities in one `.npy`; ImageNet-C has 50,000 per corruption, sorted
by class, severity 5 only. ImageNet-C needs `pyarrow` (in `cluster/environment.yml`); its labels
follow the sorted-WordNet-id order, the same as TDA's ImageNet class names. Our ImageNet-C subset is a
seeded random sample, not RobustBench's fixed 5,000-image list used by CoTTA. CIFAR prompts: the
single template `a photo of a {}.`; ImageNet-C: TDA's ImageNet class names and 7 templates.

### Protocols (`--protocol`, CTTA only)

The 15 corruptions, CoTTA order (`--order standard`): `gaussian_noise shot_noise impulse_noise
defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform
pixelate jpeg_compression`. A **segment** is one visit to a domain = (corruption, severity).

| Protocol | Segments | Images per method (n = images per visit) |
|---|---|---|
| `continual` | each corruption once at `--severity` (CoTTA) | 15 · n |
| `recurring` | the continual sequence × `--rounds` (PeTTA) | 15 · rounds · n |
| `gradual` | per corruption severities `1,2,3,4,5,4,3,2,1` (the corruption changes at severity 1), × `--rounds` | 15 · 9 · rounds · n |

`gradual` needs all 5 severities on disk, so CIFAR-C only (ImageNet-C fails before CLIP loads).
`--severity` is ignored by `gradual`; `--rounds` is ignored by `continual`.

### How a stream is built (`ctta_datasets/streams.py`)

1. `rng = numpy.random.default_rng(--stream-seed)`.
2. Corruption sequence: `standard` = CoTTA order (restricted to `--corruptions` if given);
   `random` = a permutation of it drawn from `rng`; or an explicit comma-separated list
   (`--order snow,fog,gaussian_noise`, may repeat corruptions).
3. One **fixed permutation** of the split's rows, drawn from `rng`, is shared by every domain: the same
   clean image has the same row in every corruption split (as in CoTTA), so every domain of a round
   shows the same clean images, corrupted differently.
4. Round `r` takes **chunk** `r` of the permutation: rows `offset + r·n .. offset + (r+1)·n`
   (`fresh`, default). With `--no-fresh` every round takes chunk 0 (same images, reshuffled).
5. Each visit shuffles its chunk again with `rng` (different display order at every visit).

Consequences:

- Same `--stream-seed` (and same other stream arguments) = the same images in the same order, in
  every job. `--stream-seed 0/1/2` give three independent streams for a mean ± std.
- `--order random` consumes `rng` before the permutation is drawn, so it also changes which images are
  used, not only the corruption order.
- `--n-per-domain 0` (default) = the whole split (CIFAR-C 10,000, ImageNet-C 50,000); with
  `--offset 0` a value larger than the split is capped at the split.
- `--offset 0` (default, the stream of all earlier jobs): rounds that do not fit in the split
  **wrap around** (round `r` takes chunk `r mod (size // n)`) and reuse earlier images; a `warning:`
  line says so (e.g. CIFAR-C, `--rounds 3 --n-per-domain 5000`).
- `--offset K > 0`: rows from position `K` of the permutation; never wraps: `K + rounds·n` larger than
  the split fails before CLIP loads (`--n-per-domain 0` with an offset = all rows after `K`). Use it
  to take a portion of the permutation not seen by other jobs (not the main path, see §5).
- `gradual` takes one chunk per round, so within a round **the 9 severity blocks of a corruption show
  the same `n` clean images** (severities 1-4 twice, once ascending, once descending), and every
  corruption shows the same images. No warning is printed for this (only reuse across rounds warns).

**Checks before CLIP loads:** every corruption the stream needs (the 15 standard ones, or
`--corruptions` / the explicit `--order` list) is on disk, every (corruption, severity) it visits has
at least the rows the stream takes from it (gradual: all severities), and `--offset` is in range.
Errors read `<ds>: corruptions not on disk: [...]`, `<ds>: snow@5 has N images on disk, the stream
needs M`, `<ds>: offset K + R round(s) x n images = ... > size images in the split: ...`.

The stream is built once per dataset and shared by all methods of the job; the methods see only the
images, one at a time (batch size 1, no shuffling: the order is the experiment). Domain names and
boundaries are used only for the metrics.

## 3. Argument reference (`drift_adapter_runner.py`)

| Flag | Default | Applies to | Notes |
|---|---|---|---|
| `--datasets a/b/c` | none (required) | all | slash-separated, run one after the other; duplicates and unknown names fail. `--dataset` is an alias (last one given wins; used by the notebooks) |
| `--methods m1,m2` | `clip,tda,tda-decay,tda-adaptive,dota,dota-decay` | all | comma-separated, run in this order on each dataset |
| `--data-root` | `../dataset/` | all | folder with the datasets (relative to `drift-adapter/`) |
| `--config` | `configs` | CTTA | folder with `<ds>.yaml`; CoOp/OOD always use `tda/configs` + `dota/configs/vit` |
| `--backbone` | `ViT-B/16` | all | `RN50` or `ViT-B/16`; `dota*` need `ViT-B/16` (error before CLIP) |
| `--log-path` | `./log` | all | `.log` copy of stdout + `results.jsonl`; `''` = stdout only (cluster) |
| `--protocol` | `continual` | CTTA | `continual`, `recurring`, `gradual` |
| `--severity` | `5` | CTTA | continual / recurring; ignored by gradual |
| `--n-per-domain` | `0` | CTTA | images per visit; `0` = whole split |
| `--rounds` | `1` | CTTA | recurring / gradual |
| `--order` | `standard` | CTTA | `standard`, `random` (seeded by `--stream-seed`) or a comma-separated list |
| `--no-fresh` | off | CTTA | every round reuses the same images (reshuffled) |
| `--corruptions` | all 15 | CTTA | comma-separated subset (kept in CoTTA order unless `--order` says otherwise) |
| `--stream-seed` | `0` | CTTA | seed of the stream (permutation, visit shuffles, random order); TDA's / DOTA's own seed stays 1 |
| `--offset` | `0` | CTTA | first row of the permutation used; `> 0` never wraps |
| `--set K=V [K=V ...]` | none | all | override any config key for the whole job (§4). Give all pairs after **one** `--set`: a second `--set` replaces the first |
| `--grid METHOD 'key=[v1,...]' [...]` | none | CTTA | one-at-a-time sweep of our retention keys (§4); repeatable |
| `--window` | `200` | all | steps after each domain switch averaged into `recovery` |
| `--diag-every` | `100` | all | measure `stale_cache` every N steps |
| `--acc-every` | `500` | all | `acc_series` window; `0` = off; `< 0` fails |

Every argument, data and retention check runs **before CLIP loads**, so a bad job fails in seconds.

## 4. Parameters

### Paper parameters (never tuned)

| Dataset | TDA (`positive`, `negative`) | DOTA (`dota`) |
|---|---|---|
| CTTA (`configs/<ds>.yaml`, same for the 3) | TDA's ImageNet values: positive `shot_capacity 3, alpha 2.0, beta 5.0`; negative `shot_capacity 2, alpha 0.117, beta 1.0, entropy_threshold 0.2/0.5, mask_threshold 0.03/1.0` | DOTA's ImageNet values: `epsilon 1e-4, sigma 0.002, eta 0.2, rho 0.005` |
| CoOp/OOD | `tda/configs/<ds>.yaml` (`I` → `imagenet.yaml`, `A/V/R/S` → `imagenet_<x>.yaml`) | `dota/configs/vit/<ds>.yaml` (flat keys, put under `dota:` by the runner) |

Neither paper has a config for the corruption benchmarks, hence the borrowed ImageNet values. They
can be changed with `--set` (e.g. `positive.alpha=1.0`, `dota.rho=0.01`) but are never swept.

### Our retention parameters (`configs/retention.yaml`, every dataset)

Time unit = one test image of the stream (global step `t`, not per class). Ignored by `clip`, `tda`,
`dota`.

| Key | Default | Valid | Meaning |
|---|---|---|---|
| `tda-decay.lam0` | `1e-3` | finite, `>= 0` | decay rate per image: an entry's weight drops by `e` every `1/lam0` images (`0` = no decay) |
| `tda-adaptive.lam0` | `1e-4` | finite, `>= 0` | base clock rate per image when nothing drifts |
| `tda-adaptive.kappa` | `0.1` | finite, `>= 0` | extra clock rate per image per unit of discrepancy above `delta` (`0` = `tda-decay` at `lam0`) |
| `tda-adaptive.delta` | `0.05` | finite, `>= 0` | discrepancy tolerated without extra decay; `d_c = 1 - cos` is in `[0, 2]` |
| `tda-adaptive.momentum` | `0.9` | `[0, 1)` | EMA weight of the old recent-feature of a class (higher = slower drift estimate); updated when class `c` is offered to the cache |
| `dota-decay.memory` | `5000` | finite, `> 1` | effective memory in images, `gamma = 1 - 1/memory`; old images weigh `gamma^age` (`gamma = 1` would be exactly DOTA) |

These are untuned starting points; they are also the **center** of every `--grid`.

### How a config is assembled

For each run: `configs/<ds>.yaml` (CTTA) or the paper yamls (CoOp/OOD) → `retention:` block of
`retention.yaml` → `--set` → the run's grid override. The TDA family gets `positive`, `negative` and
(variants only) `retention` with `policy` = the method; the DOTA family gets the flat `dota` keys,
plus `policy` and `memory` for `dota-decay`. The effective config is printed by TDA/DOTA after
`Running dataset configurations:` and saved in `summary.csv` (`config` column).

### `--set KEY=VALUE`

- Any dotted key of the config, for the **whole job** (all datasets, all runs): `positive.alpha=1.0`,
  `dota.rho=0.01`, `retention.tda-adaptive.kappa=0.2`. Values are parsed as YAML, plus numbers without
  a dot such as `1e-4` (which PyYAML would read as a string) become floats.
- Paper keys are not validated (a typo silently adds a new key: check the printed config).
- `retention.<block>.<key>` must name a block and key of `retention.yaml`, otherwise:
  `--set retention.decay.lam0=...: unknown retention block 'decay' (renamed to tda-decay), choose from [...]`
  or `give retention.<block>.<key>, key from [...]`.
- After `--set`, every retention value is range-checked (table above): `retention.<block>
  (retention.yaml + --set): kappa=-1.0 must be a finite number >= 0`.
- A `--set` on a retention key **moves the grid center**.

### `--grid` (one-at-a-time sweep)

```bash
--grid METHOD 'key=[v1,v2,...]' ['key2=[...]'] [--grid METHOD2 ...]
```

| Method | Sweepable keys |
|---|---|
| `tda-decay` | `lam0` |
| `tda-adaptive` | `lam0`, `kappa`, `delta`, `momentum` |
| `dota-decay` | `memory` |

Rules (all checked before CLIP loads):

- Only these methods and keys (the paper parameters never); the method must be in `--methods` (its
  plain run is the **center** = `retention.yaml` after `--set`).
- **One at a time (OAT)**: each value runs once with all other keys at the center. Several keys of
  one method **add up** (2 + 3 values = 5 extra runs), never a product. A key given twice for the
  same method fails.
- A value **equal to the center is dropped** (a note says it is already the plain run); duplicates
  are merged (`2e3` and `2000` are the same value).
- Every value must be a finite number in the key's valid range: `--grid tda-adaptive: momentum=1.0
  must be a finite number in [0, 1)`. Not a list → `expected key=[v1,v2,...] (no spaces; quote it)`.
- **Quote the tokens** in bash/zsh: `[...]` is a glob (zsh fails with `no matches found`, bash may
  expand it to a file name). Inside the quotes spaces are allowed.
- **Labels**: `<method>[<key>=<value>]` in canonical form: integral values without `.0`
  (`memory=[2e3]` → `dota-decay[memory=2000]`), otherwise Python's float repr (`1e-4` →
  `tda-decay[lam0=0.0001]`, `3e-3` → `0.003`, `1e-5` → `1e-05`). The label appears in the output and
  in `summary.csv` as `drift-<label>`.
- **CTTA only**: a CoOp/OOD dataset in the same job runs the plain methods (`<ds>: single-domain
  dataset, --grid not applied`); with no CTTA dataset at all the whole grid is skipped.
- Runs per dataset, in order: for each method of `--methods`, its plain run, then its grid values.
- **Cost**: every grid value is one more full pass of its method (CLIP forward included), as long as
  the plain method. The `plan:` line gives the total before CLIP loads: check it against `--time`.
- **Failure isolation**: a run that fails prints its traceback and `!!!! <label> failed on <ds>,
  moving to the next run`; the other runs go on, and the job exits with `failed: [...]` at the end.

### Worked examples (runs per dataset)

| Arguments | Runs |
|---|---|
| default methods, no grid | 6 |
| `--methods clip,tda,tda-decay,tda-adaptive --grid tda-decay 'lam0=[1e-4,3e-3]' --grid tda-adaptive 'kappa=[0.05,0.2]'` | 4 + 2 + 2 = **8** |
| default methods + `--grid tda-adaptive 'kappa=[0.05,0.1,0.2]' 'delta=[0.02,0.1]'` (`0.1` = center, dropped) | 6 + 2 + 2 = **10** |
| default methods + `--grid dota-decay 'memory=[2e3,2000,1000]'` (`2e3` = `2000`) | 6 + 2 = **8**, labels `dota-decay[memory=2000]`, `dota-decay[memory=1000]` |
| `--methods tda,tda-decay --set retention.tda-decay.lam0=3e-3 --grid tda-decay 'lam0=[1e-3,3e-3,1e-2]'` (center moved to `3e-3`) | 2 + 2 = **4**: `tda-decay` (lam0 = 0.003), `tda-decay[lam0=0.001]`, `tda-decay[lam0=0.01]` |
| `--datasets cifar10c/eurosat`, default methods + `--grid tda-decay 'lam0=[1e-4,3e-3]'` | `plan: {'cifar10c': 8, 'eurosat': 6} runs per dataset = 14 passes` |

## 5. Recommended workflows

**Comparisons are valid only within one job** (same stream, same GPU node): always run `clip` and
the baselines (`tda`, `dota`) in the same job as the variants; `summary.csv` gives `clip_same_stream`
/ `dota_same_stream` for this.

### Calibration → test

1. **Calibrate** on one whole CTTA dataset, one grid job per stream seed:
   ```bash
   for s in 0 1 2; do
     sbatch cluster/run_drift_adapter.sh --datasets cifar10c --stream-seed $s \
         --grid tda-decay 'lam0=[1e-4,3e-4,3e-3]' \
         --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]' \
         --grid dota-decay 'memory=[1000,2000,10000]'
   done
   ```
   (6 + 3 + 4 + 3 = 16 runs per job.) QOS `stud` runs at most 2 jobs at once and accepts 4 submitted.
2. **Pick** each value by the **mean accuracy over the seeds** (not the best single seed).
3. **Test** without `--grid` on the other datasets, passing the chosen values with `--set`, with
   `clip`, `tda`, `dota` in the same job (default methods), again with `--stream-seed 0/1/2`:
   ```bash
   sbatch cluster/run_drift_adapter.sh --datasets cifar100c/imagenetc --stream-seed 0 \
       --set retention.tda-adaptive.kappa=0.2 retention.tda-decay.lam0=3e-4 retention.dota-decay.memory=2000
   ```
4. Report **mean ± std over the 3 seeds** per method; report the calibration dataset separately
   (it is tuned on test). Between calibration and test only the chosen values travel, never
   accuracies from different jobs.

### Reproducing Sara's gradual experiment (`results/archive/gradual_cifar.csv`)

```bash
sbatch cluster/run_drift_adapter.sh --datasets cifar10c/cifar100c --protocol gradual --n-per-domain 2000 \
    --grid tda-decay 'lam0=[1e-4]'
```

7 runs per dataset (her `decay-slow` = `tda-decay[lam0=0.0001]`), 270,000 images per run (15 × 9 ×
2,000). Her severity-5 and ascending/descending accuracies are derived from `per_segment` (segment
`k`: corruption `k // 9`, severity `[1,2,3,4,5,4,3,2,1][k % 9]`).

### Smoke tests

```bash
# cluster: a few minutes, every method plus one grid run
sbatch cluster/run_drift_adapter.sh --datasets cifar10c --n-per-domain 100 \
    --corruptions gaussian_noise,snow,fog --grid tda-decay 'lam0=[1e-4]'
# a recurring stream and a CoOp/OOD dataset in one job
sbatch cluster/run_drift_adapter.sh --datasets cifar10c/eurosat --protocol recurring --rounds 2 \
    --n-per-domain 200 --corruptions gaussian_noise,snow --methods clip,tda,tda-adaptive
```

```python
# Colab/Kaggle notebook, cell 1
RUNS = {'drift_adapter': {'datasets': ['cifar10c'],
                          'args': ['--n-per-domain', '200', '--corruptions', 'gaussian_noise,snow,fog']}}
```

## 6. Running

Nothing runs on the Mac (the code calls `.cuda()`).

### Bocconi HPC cluster

From `~/cv-project` (a clone of this repo; `git pull` first):

```bash
sbatch cluster/run_drift_adapter.sh [drift_adapter_runner.py arguments]
```

- Defaults of the script: `--datasets cifar10c/cifar100c/imagenetc --protocol continual
  --n-per-domain 5000 --data-root ../dataset/ --backbone ViT-B/16 --log-path ''`, all 6 methods.
  Arguments after the script are appended, so they override these (argparse: last value wins).
- Resources: 1 GPU (may be a MIG slice, see `nvidia-smi` in the `.out` header), 6 CPUs (one
  DataLoader worker per CPU, from `SLURM_CPUS_PER_TASK`), 10 h. QOS `stud`: 12 CPUs, 2 GPUs, 2 running
  jobs, 4 submitted per user, so two drift jobs run together. Time limit of the partition: 1 day
  (raise `#SBATCH --time` in the script for longer plans).
- Times (continual, 75,000 images per run): CIFAR-C ~8-9 min per TDA-family run (clip included),
  ~12-14 min per DOTA run; ImageNet-C ~7.5 min `clip`, ~20 min per TDA run, ~28 min per DOTA run.
  All 6 methods on the 3 datasets: ~4 h; `--protocol recurring --rounds 3 --n-per-domain 2000`
  (90,000 images): ~4.8 h. Time scales with the images per run and the number of runs in `plan:`.
- Output: `results/drift_adapter_<jobID>.out` (header with date, node, commit, args, GPU; then all of
  stdout) and `.err` (progress bars, warnings, tracebacks). Commit only `results/` from the cluster.

### Colab / Kaggle

`notebooks/test_colab.ipynb` / `test_kaggle.ipynb`, generated by `notebooks/generate_notebooks.py`
(edit the script, never the `.ipynb`). In cell 1 compose `RUNS = {method: {'datasets': [...],
'args': [...]}}` with method `drift_adapter` (default dataset `cifar10c`; `args` are appended to
`drift_adapter_runner.py --datasets ... --protocol continual --data-root ... --backbone ViT-B/16
--log-path ''`, with the whole split per domain unless `--n-per-domain` is given). The notebook
clones the repo from GitHub (branch `BRANCH` in the generator), downloads the datasets, writes
`results/drift_adapter_<RUN_ID>.out/.err` and runs `collect_results.py`. Push changes before running.

### Direct call

```bash
cd drift-adapter
python drift_adapter_runner.py --datasets cifar10c/cifar100c --protocol recurring --rounds 3 \
    --n-per-domain 2000 --data-root <DATA>/ --log-path ./log \
    [--methods clip,tda,tda-adaptive] [--set retention.tda-adaptive.kappa=0.2] \
    [--grid tda-decay 'lam0=[1e-4,3e-3]'] [--stream-seed 1]
```

`WANDB_MODE=disabled` is set by the runner. DataLoader workers: `$SLURM_CPUS_PER_TASK`, else 8.

## 7. Output

### stdout (`.out`)

```
datasets: ['cifar10c'] | methods: ['clip', 'tda', 'tda-decay', ...]          <- once, before CLIP
warning: cifar10c: rounds [2] reuse images of an earlier round (...)         <- only when rounds wrap
--grid tda-adaptive kappa=0.1: equal to the center, already the plain tda-adaptive run
  clip: yaml + --set                                                          <- one line per planned run
  tda-decay[lam0=0.0001]: retention.tda-decay.lam0=0.0001
plan: {'cifar10c': 7} runs per dataset = 7 passes

######## dataset: cifar10c ########
protocol: recurring rounds=3 n=2000 severity=5 order=standard seed=0 window=200
==== method: tda (tda_runner.main) ====
Processing cifar10c dataset.  /  Running dataset configurations:  /  {config}      <- TDA's own prints
---- TDA's test accuracy: xx.xx. ----            <- every 1000 images and at the end (TDA family)
[segment 3/45] impulse_noise@5 round 0: accuracy xx.xx    <- at the end of every segment
stream: 45 segments, 15 distinct domains, 90000 images; order: gaussian_noise@5 -> ... <- after the first run
cifar10c results (tda): {'accuracy': ..., 'recovery': ...}
cifar10c diagnostics (tda): {'per_round': [...], 'per_segment': [...], ...}
---- tda accuracy on cifar10c recurring stream: xx.xx | recovery@200: xx.xx | per round: [...] | x.xx ms/image ----
...
cifar10c timing: {'clip': {'seconds': ..., 'ms_per_image': ..., 'vs_clip': 1.0}, 'tda': {...}, ...}
```

- `protocol:` = `<protocol> [rounds=R] n=<n|all> severity=<s>|severities=1,2,3,4,5,4,3,2,1
  order=<order> seed=<seed> window=<w> [offset=K] [no-fresh] [corruptions=a,b]` (`rounds` omitted
  for continual; `offset`, `no-fresh`, `corruptions` only when set). CoOp/OOD: `single (TDA order,
  seed 1)`. It is the `protocol` column of `summary.csv`.
- DOTA family: instead of TDA's prints, DOTA's timestamped log lines (`Processing ...`, its config,
  `Last 1000 samples' accuracies ...` every 1000 images, the final `{'overall_fusion_accuracy': ...}`).
- The final `---- <m> accuracy on <ds> <protocol> stream` line prints `--protocol` even for a
  CoOp/OOD dataset (its stream is the single segment anyway).
- Failures: `!!!! <label> failed on <ds>, moving to the next run` (one run), `!!!! <ds> failed,
  moving to the next dataset` (stream could not be built), and `failed: [...]` as the exit message.

### `<ds> results (<m>)` (→ `summary.csv`)

- `accuracy`: whole stream, in % (same number as TDA's last print / DOTA's `overall_fusion_accuracy`).
- `recovery`: mean accuracy on the first `--window` images of every segment after the first, i.e.
  after each domain switch (in gradual, every severity step counts); `None` for a single segment.

### `<ds> diagnostics (<m>)` (log only)

| Field | Methods | Meaning |
|---|---|---|
| `per_round` | all | accuracy of each round (recurring / gradual); one value otherwise |
| `per_segment` | all | accuracy of each segment, in stream order (per-severity / per-phase analysis offline) |
| `acc_series` | all (`--acc-every > 0`) | accuracy of every window of `--acc-every` steps (last window may be shorter) |
| `stale_cache` | `tda`, `tda-decay`, `tda-adaptive` | mean fraction of positive-cache entries inserted in another domain than the current one, every `--diag-every` steps; `None` for `clip` and the DOTA family |
| `retention` | `tda-decay`, `tda-adaptive` | per segment, for the `positive` and `negative` cache: `updates` (insertions attempted), `mean_rate` (clock rate: `lam0`, plus `kappa·max(0, d_c - delta)` for `tda-adaptive`), `mean_discrepancy` (`d_c`) and `frac_above_delta` (`tda-adaptive` only, else `None`); read before each update; `{}` for a segment without updates |
| `trust_weight` | `dota`, `dota-decay` | weight of DOTA's logits at the end of the stream, `min(rho·mean(c)/n_views, eta)` |
| `c_fit_mean` | `dota-decay` | mean discounted class count: how many images the class means remember |
| `timing` | all | `seconds` and `ms_per_image` from the hand-over of the stream to the end of `main()` (text classifier + per-image loop; CLIP loading and stream building excluded; `torch.cuda.synchronize()` before each clock read) |

`<ds> timing:` (once per dataset, after all runs) repeats every run's `timing` and adds `vs_clip` =
ratio to the `clip` run of the same dataset in this job (`None` without `clip`). `vs_clip` is not in
the diagnostics line nor in `results.jsonl`.

### `results.jsonl` and `.log` (only with `--log-path`)

`<log-path>/<ds1>_<ds2>_..._<protocol>_<date>.log` is a copy of stdout. `<log-path>/results.jsonl`
gets one line per run: `date`, `dataset`, `method`, `variant` (the label), `overrides`
(`["retention.tda-decay.lam0=0.0001"]` for a grid run), `backbone`, `stream` (the stream arguments,
also written for CoOp/OOD where they are ignored), `config` (the effective config), plus `accuracy`,
`recovery` and the diagnostics. The cluster script and the notebooks pass `--log-path ''`: no
`.log`, no `results.jsonl`.

### `results/summary.csv`

Regenerate with `python cluster/collect_results.py` (stdlib, runs on the Mac; never edit by hand).
Columns: `job_id, method, date, node, commit, args, dataset, accuracy, clip_same_stream,
dota_same_stream, config, protocol, recovery`. drift jobs give one row per (job, dataset, run), method
`drift-<label>` (e.g. `drift-tda-adaptive`, `drift-tda-decay[lam0=0.0001]`); `clip_same_stream` /
`dota_same_stream` = accuracy of the `clip` / `dota` run on the same dataset in the same job. Header
fields come from the first 12 lines of the `.out`. Diagnostics stay in the `.out`.

### `results/archive/`

Results that did not come from a cluster job, kept unchanged and documented in
`results/archive/README.md`: `benchmark_results.json` (TDA/DOTA on CoOp/OOD, Colab, 2026-11-10/11)
and `gradual_cifar.csv` (Sara's gradual CIFAR-C runs with her separate runner). `collect_results.py`
reads them too: `job_id` = the archive path, blank cells for what the file lacks; the gradual rows get
the drift method names (`decay-slow` → `drift-tda-decay[lam0=0.0001]`) and a rebuilt `protocol`
without `window`.

### `results/JOBS.md`

Log of every job (purpose, commit, arguments, results, reading), edited from the Mac: add a block
when a job is submitted, fill it when its results are pulled, then rerun `collect_results.py`.

## 8. Caveats

- **Tuning on test.** There is no separate validation split: the calibration dataset's numbers are
  tuned on its own test stream. Report them separately and evaluate on the other datasets.
- **Node noise.** On the same node results are identical; across GPU nodes they differ slightly
  (CLIP by hundredths of a point, TDA once by ~0.5). Compare methods within one job (the
  `*_same_stream` columns); across jobs only via the chosen values, never raw accuracies.
- **Gradual reuses images.** Within a round all 9 severity blocks of a corruption (and all
  corruptions) show the same clean images; severities 1-4 are seen twice (ascending, descending),
  with a different display order. No warning is printed.
- **Wrap-around** with `--offset 0`: too many fresh rounds reuse earlier images (warning printed).
- **`stale_cache` measures provenance, not harm**: an entry from another domain can still be correct
  and useful. Also, in gradual every severity counts as a different domain.
- **Timing**: the first run of a job also pays the GPU / cuDNN warm-up (by default `clip`, which
  inflates its time and lowers the others' `vs_clip`). Times compare only within a job.
- **ImageNet-C is severity 5 only** (the mirror we download): no `gradual`, no `--severity` other
  than 5.
- **DOTA is ViT-B/16 only** (`dota.py` accepts only that backbone); `--backbone RN50` works for the
  TDA family only.
- **`--set` is global and unvalidated for paper keys**; a second `--set` flag replaces the first.

## Layout

```
drift_adapter_runner.py  entry point: checks, plan, stream, each method's main(), metrics, output
drift_tda_methods.py     copy of tda/tda_runner.py + retention policies (tda-decay, tda-adaptive)
drift_dota_methods.py    DotaDecay, subclass of dota/dota.py's DOTA (dota-decay)
ctta_datasets/           corruptions.py (CIFAR-C / ImageNet-C readers), streams.py (protocols),
                         loader.py (stream DataLoader, startup checks)
configs/                 <ds>.yaml: TDA cache + DOTA values per CTTA dataset; retention.yaml: our
                         retention parameters, for every dataset
docs/                    local only (gitignored): project status, dataset research, proposal
```
