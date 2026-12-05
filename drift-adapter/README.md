# drift-adapter: temporal forgetting for CLIP

Technical manual for [`drift_adapter_runner.py`](drift_adapter_runner.py), the shared runner for TDA, DOTA, and their memory-retention variants. For the project overview and results, see the [repository README](../README.md).

Start with [reproducing the reported results](#reproducing-the-reported-results) for CPU analysis, or [the small-stream execution check](#running-the-report-methods-on-a-small-stream) for GPU inference.

**Command locations.** Direct `python drift_adapter_runner.py ...` commands assume the working directory is `drift-adapter/`. Commands beginning with `sbatch cluster/...` and `jupyter lab results/...` run from the repository root. Model inference requires CUDA and prepared datasets; rebuilding the analysis from saved logs runs on a CPU.

## 1. The study

We study how temporal forgetting affects two memory designs for training-free adaptation of frozen CLIP: TDA's example caches and DOTA's class-level distributional statistics. Unlabeled images arrive as a stream, and accumulated information may become less relevant when its distribution changes. Stationary benchmarks measure the accuracy cost of forgetting when the target domain remains fixed.

The report compares **`clip`, `tda`, `tda-decay`, `dota`, and `dota-decay`** using CLIP ViT-B/16. It calibrates one forgetting parameter per adapter on ImageNet-C, then transfers it unchanged to CIFAR-C, chronological fMoW, and stationary benchmarks. Online updates use no labels, backbone updates, or backpropagation. Labels are used for evaluation and offline calibration.

### Methods (`--methods`)

| Method | Implementation | Memory rule | Role |
|---|---|---|---|
| `clip` | [`tda_runner.py`](../tda/tda_runner.py), caches disabled | Zero-shot CLIP on the same input stream. | Report baseline |
| `tda` | [`tda_runner.py`](../tda/tda_runner.py) | Original confidence-based positive and negative caches. A full class queue replaces its highest-entropy entry when the candidate is more confident. | Report baseline |
| `tda-decay` | [`drift_tda_methods.py`](drift_tda_methods.py) | Replacement uses `r_j × exp(−lam0 × (t − t_j))`, where `r_j` is one minus normalized entropy and age is measured in input images. | Report forgetting variant |
| `dota` | [`dota.py`](../dota/dota.py) | Original cumulative class-level distributional statistics. | Report baseline |
| `dota-decay` | [`drift_dota_methods.py`](drift_dota_methods.py) | Discounts the fitting count before updates with `gamma = 1 − 1/memory`. The cumulative count controlling fusion with CLIP is preserved. | Report forgetting variant |
| `tda-adaptive` | [`drift_tda_methods.py`](drift_tda_methods.py) | A class clock accumulates `lam0 + kappa × max(0, d_c − delta)` per image, with drift estimated from recent and cached features. Replacement uses confidence and the accumulated clock difference. | Exploratory; excluded from the report's main comparison |

The runner's default method list still includes all six methods. To run only the report comparison, pass `--methods clip,tda,tda-decay,dota,dota-decay` explicitly.

TDA variants replace the lowest-retention entry of a full queue only when the new sample's retention score is strictly higher. Age affects **replacement**; retained entries keep their original contribution to predictions. TDA updates its caches before the current adapted prediction. DOTA predicts before fitting the current image. Both retain memory across domain changes and start fresh for each run. Cache capacities remain three positive and two negative entries per class.

**Report settings.** The selected values are `retention.tda-decay.lam0=0.0001` and `retention.dota-decay.memory=20000`. These differ from the untuned defaults in `configs/retention.yaml`. The report also uses `--gradual-steps 5`, whereas the runner's default gradual schedule has nine stages. See [recommended workflows](#5-recommended-workflows).

**Additional supported experiments.** Recurring streams, greedy multi-parameter searches, and `tda-adaptive` remain available for exploration. Historical jobs may include these experiments. Older archive logs also contain the former names `decay` / `adaptive` and removed methods such as `fifo`, `oracle`, and `dota-oracle`; those logs are separate from the final report's numerical reproduction.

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
| CTTA | `cifar10c`, `cifar100c`, `imagenetc`, `fmow` | built from the stream arguments (below) | `configs/<ds>.yaml` + `configs/retention.yaml` |
| CoOp/OOD | `I A V R S caltech101 dtd eurosat fgvc food101 oxford_flowers oxford_pets stanford_cars sun397 ucf101` | TDA's own test loader, unchanged (shuffled, seed 1: the same order as the standalone `tda` / `dota` jobs), as **one segment** | `tda/configs/` + `dota/configs/vit/` + `configs/retention.yaml` |

**None of the stream arguments apply to CoOp/OOD datasets** (`--protocol`, `--severity`,
`--n-per-domain`, `--rounds`, `--order`, `--no-fresh`, `--corruptions`, `--stream-seed`, `--offset`
are ignored; `--grid` is not applied, plain methods only; several `--stream-seed` values: one run
per method). Their `protocol:` line reads
`single (TDA order, seed 1)` and `recovery` is `None`. Both kinds can be mixed in one job
(`--datasets cifar10c/eurosat`). See the [stationary dataset layouts](../tda/docs/DATASETS.md).
Here “CoOp/OOD” is the upstream loader category; the report calls these stationary benchmarks, including clean ImageNet.

### CTTA data: download and layout

On the cluster the datasets are downloaded by hand (check `lquota` first); the Colab/Kaggle
notebooks download them automatically (CIFAR-C tars extracted while downloading, without the 4
extra corruptions `speckle_noise gaussian_blur spatter saturate`; ImageNet-C one parquet per
corruption).

| Dataset | Source | Disk | Layout under `--data-root` |
|---|---|---|---|
| CIFAR-10-C | Zenodo 2535967: `https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1` | 2.9 GB (2.3 GB without the 4 extras) | `CIFAR-10-C/<corruption>.npy`, `CIFAR-10-C/labels.npy` |
| CIFAR-100-C | Zenodo 3555552: `https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1` | 2.9 GB (2.3 GB) | `CIFAR-100-C/<corruption>.npy`, `CIFAR-100-C/labels.npy` |
| ImageNet-C | HF dataset `WNJXYK/TTA-ImageNet-C`, files `data/<corruption>/severity_<s>/data-00000.parquet` (severities 1–5) | 10.6 GB per severity | `imagenet-c/data/<corruption>/severity_<s>/*.parquet` |

```bash
# CIFAR-C (the tar extracts to CIFAR-10-C/ or CIFAR-100-C/)
cd <DATA> && wget -O CIFAR-10-C.tar 'https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1' \
    && tar -xf CIFAR-10-C.tar && rm CIFAR-10-C.tar
# ImageNet-C: one parquet per corruption and severity (continual needs 5; gradual --gradual-steps 5 also 1 and 3)
python -m pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download as d
for s in [1, 3, 5]:
  for c in ['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
            'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']:
    d('WNJXYK/TTA-ImageNet-C', f'data/{c}/severity_{s}/data-00000.parquet', repo_type='dataset', local_dir='imagenet-c')"
```

The download commands use `wget` and `tar`. The ImageNet-C helper also requires
`huggingface_hub` (`python -m pip install huggingface_hub`). CIFAR-C has 10,000 images per
(corruption, severity), with all five severities in one `.npy`; ImageNet-C has 50,000 images per
corruption and severity, sorted by class. Download every severity required by the chosen protocol. ImageNet-C needs `pyarrow` (in `cluster/environment.yml`); its labels
follow the sorted-WordNet-id order, the same as TDA's ImageNet class names. Our ImageNet-C subset is a
seeded random sample, not RobustBench's fixed 5,000-image list used by CoTTA. CIFAR prompts: the
single template `a photo of a {}.`; ImageNet-C: TDA's ImageNet class names and 7 templates.

### fMoW: years as domains (BayesTTA protocol)

fMoW satellite images (62 classes) with the natural shift between acquisition years 2002 → 2017,
as in BayesTTA. Images: WILDS `fmow_v1.1` (224×224 PNG); years: the Wild-Time pickle `fmow.pkl`,
`mode 2` = every image of the year (BayesTTA's choice). Layout under `--data-root`:
`fmow_v1.1/fmow.pkl`, `fmow_v1.1/images/rgb_img_<id>.png`.

```bash
python drift_adapter_runner.py --datasets fmow --protocol continual --n-per-domain 0 \
    --stream-seed 0,1,2,3,4 --methods clip,tda,tda-decay,dota,dota-decay \
    --set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000 \
    --data-root <DATA>/
```

`continual` = the 16 years in order, state carried across years; each year is shuffled with its
own seeded permutation; `--n-per-domain N > 0` caps every year at N (smoke tests), `0` = all images
(the cluster script passes 5000: override it). `gradual` fails (no severities), `--offset` is ignored.
Config `configs/fmow.yaml` = TDA/DOTA EuroSAT values; prompts copied from BayesTTA (62 `aerial view of
...` names, template `a centered satellite photo of {}.`, hence a doubled prompt, kept to match them).
`accuracy` = over all images = BayesTTA's "Average" (recent, larger years weigh more); `per_segment` =
per year.

**Reference** (BayesTTA Table I, ViT-B/16, Average): CLIP 20.17, TDA 20.47. **Differences**: batch 1
for every method (BayesTTA's own method uses 128; the batch of their CLIP/TDA baselines is not stated
and their repo has no baseline code); our within-year order is a numpy permutation seeded by
`--stream-seed`, theirs a `shuffle=True` DataLoader after `torch.manual_seed(1)` (`--stream-seed 1` does
not reproduce it). Our TDA matches theirs year by year (20.44 on seed 0); their CLIP row does not
(our 21.06, per-year gaps −1.9 to +4.2 pp) although data (per-year counts), prompts, model and metric
were checked identical against their code: treat their CLIP row as unverified.

**Download.** Pickle: Google Drive id `1s_xtf2M5EC7vIFhNv_OulxZkNvrVwIm3`. PNGs: the 53.9 GB WILDS tar
`https://huggingface.co/datasets/pangwei/wilds-fmow/resolve/401e7c233898df2005ad4c680720407912f30854/fmow_v1.1.tar.gz`
(members `./images/rgb_img_<id>.png`). By hand (cluster; `gdown`/`wget` not in the cluster docs,
check `lquota`): stream the tar and extract only the `mode 2` ids, never save it:

```bash
mkdir -p <DATA>/fmow_v1.1 && cd <DATA>/fmow_v1.1 && gdown 1s_xtf2M5EC7vIFhNv_OulxZkNvrVwIm3 -O fmow.pkl
python -c "import pickle; d = pickle.load(open('fmow.pkl', 'rb'))
print('\n'.join(f'./images/rgb_img_{i}.png' for y in range(16) for i in d[y][2]['image_idxs']))" > ids.txt
wget -qO- '<tar URL>' | tar -xzf - -T ids.txt
```

Launch notebooks: automatic in the data-preparation cell. On Kaggle, preferably add a private Kaggle Dataset of your own holding
`fmow_v1.1/` (pickle + `mode 2` PNGs) as an input: it is only linked, never downloaded or deleted.
Create it once from a separate Kaggle notebook without GPU that runs the download above into
`/kaggle/working/fmow_v1.1` (≈ 14 GB; tested), then, from that notebook's output, *New Dataset*
(private); attach it to the test notebook under *Input*. A dataset can be shared with another Kaggle
user (*Share*, Viewer) so that their copy of the notebook mounts the same data.

### Protocols (`--protocol`, CTTA only)

The 15 corruptions, CoTTA order (`--order standard`): `gaussian_noise shot_noise impulse_noise
defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform
pixelate jpeg_compression`. A **segment** is one visit to a domain = (corruption, severity).

| Protocol | Segments | Images per method (n = images per visit) |
|---|---|---|
| `continual` | each corruption once at `--severity` (CoTTA) | 15 · n |
| `recurring` | the continual sequence × `--rounds` (PeTTA) | 15 · rounds · n |
| `gradual` | per corruption severities `1,2,3,4,5,4,3,2,1` (`--gradual-steps 9`, default) or `1,3,5,3,1` (`--gradual-steps 5`); the corruption changes at severity 1, × `--rounds` | 15 · steps · rounds · n |

`gradual` needs severities 1–5 (1, 3, 5 with `--gradual-steps 5`) on disk: CIFAR-C has them all, ImageNet-C only the severities downloaded (see above); fMoW has no severities. A missing severity fails before CLIP loads.
fMoW: the domains are the 16 years instead of the corruptions (see the fMoW section above).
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
  every job. `--stream-seed 0,1,2` runs the whole job on three independent streams (one after the
  other, in one job) for a mean ± std; each seed's stream is exactly the one a single-seed job
  `--stream-seed s` would get.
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
- fMoW (`shared_rows = False` in its reader): steps 3–4 are done **per year** (each year its own
  size, permutation, `--n-per-domain` cap and chunk `r`), the permutations drawn in order of first
  visit; `--offset` is not used. CIFAR-C / ImageNet-C streams are unchanged by this (same code path,
  checked bit for bit on 2026-11-20).
- `gradual` takes one chunk per round, so within a round **the 9 (or 5) severity blocks of a corruption
  show the same `n` clean images** (severities below 5 twice, once ascending, once descending), and every
  corruption shows the same images. No warning is printed for this (only reuse across rounds warns).

**Checks before CLIP loads:** every corruption the stream needs (the 15 standard ones, or
`--corruptions` / the explicit `--order` list) is on disk, every (corruption, severity) it visits has
at least the rows the stream takes from it (gradual: all severities), and `--offset` is in range.
Errors read `<ds>: corruptions not on disk: [...]`, `<ds>: snow@5 has N images on disk, the stream
needs M`, `<ds>: offset K + R round(s) x n images = ... > size images in the split: ...`.

The stream is built once per dataset and stream seed and shared by all runs of the job on that seed
(OAT: seed after seed, one stream in memory at a time; greedy keeps the streams of all seeds of the
dataset, since it comes back to each seed at every key); the methods see only the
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
| `--gradual-steps` | `9` | CTTA | gradual only: `9` = severities `1,2,3,4,5,4,3,2,1` (CoTTA), `5` = `1,3,5,3,1` |
| `--n-per-domain` | `0` | CTTA | images per visit; `0` = whole split |
| `--rounds` | `1` | CTTA | recurring / gradual |
| `--order` | `standard` | CTTA | `standard`, `random` (seeded by `--stream-seed`) or a comma-separated list |
| `--no-fresh` | off | CTTA | every round reuses the same images (reshuffled) |
| `--corruptions` | all 15 | CTTA | comma-separated subset (kept in CoTTA order unless `--order` says otherwise) |
| `--stream-seed` | `0` | CTTA | seed(s) of the stream (permutation, visit shuffles, random order), comma-separated: `0,1,2` = every run once per seed, on that seed's stream; one value = one stream, as before. Integers `>= 0`, no duplicates. CoOp/OOD datasets run once (note printed). TDA's / DOTA's own seed stays 1 |
| `--offset` | `0` | CTTA | first row of the permutation used; `> 0` never wraps |
| `--set K=V [K=V ...]` | none | all | override any config key for the whole job (§4). Give all pairs after **one** `--set`: a second `--set` replaces the first |
| `--grid METHOD 'key=[v1,...]' [...]` | none | CTTA | sweep of our retention keys (§4); repeatable; key order = command-line order |
| `--grid-mode` | `greedy` | CTTA | `greedy` = coordinate descent over the `--grid` keys, by mean accuracy over the stream seeds; `oat` = one at a time around the center (the only mode before 2026-11-18: add `--grid-mode oat` to reproduce older grid jobs). Same number of runs in both modes |
| `--window` | `200` | all | steps after each domain switch averaged into `recovery` |
| `--diag-every` | `100` | all | measure `stale_cache` every N steps |
| `--acc-every` | `500` | all | `acc_series` window; `0` = off; `< 0` fails |

Every argument, data and retention check runs **before CLIP loads**, so a bad job fails in seconds.

## 4. Parameters

### Published baseline parameters (not tuned in the report)

| Dataset | TDA (`positive`, `negative`) | DOTA (`dota`) |
|---|---|---|
| CIFAR-10-C, CIFAR-100-C, ImageNet-C (`configs/<ds>.yaml`) | TDA's ImageNet values: positive `shot_capacity 3, alpha 2.0, beta 5.0`; negative `shot_capacity 2, alpha 0.117, beta 1.0, entropy_threshold 0.2/0.5, mask_threshold 0.03/1.0` | DOTA's ImageNet values: `epsilon 1e-4, sigma 0.002, eta 0.2, rho 0.005` |
| fMoW (`configs/fmow.yaml`) | TDA's EuroSAT values: positive `shot_capacity 3, alpha 4.0, beta 8.0`; negative cache settings as above. | DOTA's EuroSAT values: `epsilon 1e-4, sigma 0.002, eta 3, rho 0.05` |
| CoOp/OOD | `tda/configs/<ds>.yaml` (`I` → `imagenet.yaml`, `A/V/R/S` → `imagenet_<x>.yaml`) | `dota/configs/vit/<ds>.yaml` (flat keys, put under `dota:` by the runner) |

The corruption benchmarks use the baselines' ImageNet settings; fMoW uses their EuroSAT settings.
These values can be changed with `--set` (e.g. `positive.alpha=1.0`, `dota.rho=0.01`), but are not swept
in the report. See the [reported hyperparameters](../results/paper/tables/hyperparameters.csv).

### Our retention parameters (`configs/retention.yaml`, every dataset)

Time unit = one test image of the stream (global step `t`, not per class). Ignored by `clip`, `tda`,
`dota`.

| Key | Default | Valid | Meaning |
|---|---|---|---|
| `tda-decay.lam0` | `1e-3` | finite, `>= 0` | replacement-score decay rate per image: an entry's retention score drops by a factor of `e` every `1/lam0` images (`0` = no age decay); prediction contributions are unchanged |
| `tda-adaptive.lam0` | `1e-4` | finite, `>= 0` | base clock rate per image when nothing drifts |
| `tda-adaptive.kappa` | `0.1` | finite, `>= 0` | extra clock rate per image per unit of discrepancy above `delta` (`0` = `tda-decay` at `lam0`) |
| `tda-adaptive.delta` | `0.05` | finite, `>= 0` | discrepancy tolerated without extra decay; `d_c = 1 - cos` is in `[0, 2]` |
| `tda-adaptive.momentum` | `0.9` | `[0, 1)` | EMA weight of the old recent-feature of a class (higher = slower drift estimate); updated when class `c` is offered to the cache |
| `dota-decay.memory` | `5000` | finite, `> 1` | effective memory in images, `gamma = 1 - 1/memory`; old images weigh `gamma^age` (`gamma = 1` would be exactly DOTA) |

These are untuned starting points; they are also the **center** of every `--grid` (and the
starting point of the greedy search). For the report, override `tda-decay.lam0` to `0.0001` and
`dota-decay.memory` to `20000`; keep these values fixed on evaluation datasets.

### How a config is assembled

For each run: `configs/<ds>.yaml` (CTTA) or the paper yamls (CoOp/OOD) → `retention:` block of
`retention.yaml` → `--set` → the run's grid override. The TDA family gets `positive`, `negative` and
(variants only) `retention` with `policy` = the method; the DOTA family gets the flat `dota` keys,
plus `policy` and `memory` for `dota-decay`. The effective config is printed by TDA/DOTA after
`Running dataset configurations:` and included in each structured `run record:` JSON line.
With `--log-path`, it is also saved in `results.jsonl`.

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

### `--grid` (greedy by default, or one at a time)

```bash
--grid METHOD 'key=[v1,v2,...]' ['key2=[...]'] [--grid METHOD2 ...] [--grid-mode greedy|oat]
```

| Method | Sweepable keys |
|---|---|
| `tda-decay` | `lam0` |
| `tda-adaptive` | `lam0`, `kappa`, `delta`, `momentum` |
| `dota-decay` | `memory` |

Rules common to both modes (all checked before CLIP loads):

- Only these methods and keys (the paper parameters never); the method must be in `--methods` (its
  plain run is the **center** = `retention.yaml` after `--set`). A key given twice for the same
  method fails.
- **Key order = command-line order**, also across repeated `--grid` of one method
  (`--grid tda-adaptive 'delta=[...]' --grid tda-adaptive 'kappa=[...]'` sweeps `delta` first).
  It matters for greedy only.
- A value **equal to the center is dropped** (a note says it is already the plain run); duplicates
  are merged (`2e3` and `2000` are the same value).
- Every value must be a finite number in the key's valid range: `--grid tda-adaptive: momentum=1.0
  must be a finite number in [0, 1)`. Not a list → `expected key=[v1,v2,...] (no spaces; quote it)`.
- **Quote the tokens** in bash/zsh: `[...]` is a glob (zsh fails with `no matches found`, bash may
  expand it to a file name). Inside the quotes spaces are allowed.
- **Labels**: `<method>[<key>=<value>,...]` = every key whose value differs from the center, in
  `--grid` key order, canonical numbers: integral values without `.0` (`memory=[2e3]` →
  `dota-decay[memory=2000]`), otherwise Python's float repr (`1e-4` → `tda-decay[lam0=0.0001]`,
  `3e-3` → `0.003`, `1e-5` → `1e-05`). So a label is the full difference from the center in both
  modes: `tda-adaptive[kappa=0.2]` is the same config in an OAT and a greedy job with the same center
  (the `config` column records it). The label appears in the output and in the `variant` field of each `run record:`.
  Historical archive summaries use the prefix `drift-<label>`.
- **CTTA only**: a CoOp/OOD dataset in the same job runs the plain methods (`<ds>: single-domain
  dataset, --grid not applied`); with no CTTA dataset at all the whole grid is skipped.
- **Cost**: every grid value is one more full pass of its method per stream seed (CLIP forward
  included), as long as the plain method. Both modes make the same number of runs:
  `seeds × (methods + non-center grid values)` per CTTA dataset. The `plan:` line gives the total
  before CLIP loads: check it against `--time` (§6).
- **Failure isolation**: a run that fails (an exception or an exit inside the method's `main()`)
  prints its traceback and `!!!! <label> failed on <ds>[ (stream seed s)], moving to the next run`;
  the other runs go on, and the job exits with `failed: [...]` at the end. A stream that cannot be
  built fails the whole dataset.

#### `--grid-mode greedy` (default): coordinate descent

Per CTTA dataset and per method, independently:

1. The plain run of every method of `--methods` (the centers; `clip`, `tda`, `dota` too) on every
   stream seed, seed after seed.
2. For each key of the method, in `--grid` order: every value of the key runs on every seed, with
   the keys already swept at their winners and the later keys at the center. The current value of
   the key (always the center: a key is swept once) is not run again: its scores are those of the
   current run (the center, or the run of the earlier winners).
3. Score = **mean accuracy over the stream seeds**. Winner = the highest mean; **ties keep the
   current value** (between candidates: the first in grid order). No tolerance and no majority
   rule: a gain of 0.01 points moves the value. The chosen value is always a grid value or the
   center, never an average. "Seed wins" (per seed, the best value(s)) are printed for information
   only.
4. A candidate that failed on any seed is **excluded** (the others still compete). If the center run
   of a method failed on any seed, that method's greedy is **skipped** on that dataset
   (`greedy <ds> <m>: center run failed on stream seed(s) [...]: greedy skipped`, and `<m> greedy
   (center failed)` in `failed: [...]`). A key whose values all equal the center keeps it.

The report (log only, lines starting with `greedy `) gives each key's table, the choice, the chosen
set of every key of the method, and the `--set` for a test job, relative to `retention.yaml` as
written:

```
greedy imagenetc tda-adaptive kappa (key 1/2, current 0.1 = run tda-adaptive, stream seeds [0, 1, 2]):
  kappa=0.1 (current): mean 24.30 | per seed {0: 24.25, 1: 24.31, 2: 24.34} | seed wins 1
  kappa=0.05: mean 24.11 | per seed {0: 24.02, 1: 24.2, 2: 24.11} | seed wins 0
  kappa=0.2: mean 24.41 | per seed {0: 24.4, 1: 24.5, 2: 24.33} | seed wins 2
greedy imagenetc tda-adaptive kappa: chose 0.2 (run tda-adaptive[kappa=0.2])
greedy imagenetc tda-adaptive delta (key 2/2, current 0.05 = run tda-adaptive[kappa=0.2], stream seeds [0, 1, 2]):
  ...
greedy imagenetc tda-adaptive delta: kept 0.05 (run tda-adaptive[kappa=0.2])
greedy imagenetc tda-adaptive: chosen lam0=0.0001 kappa=0.2 delta=0.05 momentum=0.9 = run tda-adaptive[kappa=0.2], mean 24.41 over stream seeds [0, 1, 2]
greedy imagenetc tda-adaptive: to test it: --set retention.tda-adaptive.kappa=0.2
```

Greedy is one pass of coordinate descent: the result depends on the key order and is a local
optimum along the explored axes (§8). Recommended order for `tda-adaptive`: `kappa`, `delta`,
`lam0`, `momentum` (main effect first); keep the same order across jobs.

#### `--grid-mode oat`: one at a time

Each value runs once (per seed) with all other keys at the center; several keys of one method **add
up** (2 + 3 values = 5 extra runs), never a product. Runs per seed, in order: for each method of
`--methods`, its plain run, then its grid values. No choice is made; with several stream seeds an
`oat <ds> <m> <key>` table gives each value's mean over the seeds (`incomplete` if it failed on a
seed). With one seed and no `--grid` the two modes are identical.

### Worked examples (runs per dataset)

| Arguments | Runs |
|---|---|
| default methods, no grid | 6 |
| `--methods clip,tda,tda-decay,tda-adaptive --grid tda-decay 'lam0=[1e-4,3e-3]' --grid tda-adaptive 'kappa=[0.05,0.2]'` | 4 + 2 + 2 = **8** (both modes) |
| default methods + `--grid tda-adaptive 'kappa=[0.05,0.1,0.2]' 'delta=[0.02,0.1]'` (`0.1` = center, dropped) | 6 + 2 + 2 = **10**; greedy labels of the `delta` runs carry the `kappa` winner (`tda-adaptive[kappa=0.2,delta=0.02]`, or `tda-adaptive[delta=0.02]` if the center won) |
| default methods + `--grid dota-decay 'memory=[2e3,2000,1000]'` (`2e3` = `2000`) | 6 + 2 = **8**, labels `dota-decay[memory=2000]`, `dota-decay[memory=1000]` |
| `--methods tda,tda-decay --set retention.tda-decay.lam0=3e-3 --grid tda-decay 'lam0=[1e-3,3e-3,1e-2]'` (center moved to `3e-3`) | 2 + 2 = **4**: `tda-decay` (lam0 = 0.003), `tda-decay[lam0=0.001]`, `tda-decay[lam0=0.01]` |
| `--datasets cifar10c/eurosat`, default methods + `--grid tda-decay 'lam0=[1e-4,3e-3]'` | `plan: {'cifar10c': 8, 'eurosat': 6} runs per dataset = 14 passes` |
| `--datasets imagenetc --methods tda-adaptive --stream-seed 0,1,2 --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]'` | 3 × (1 + 2 + 2) = **15** passes ≈ 5 h at 5,000 × 15 (≈ 20 min per pass) |
| `--datasets imagenetc --methods tda-adaptive --stream-seed 0,1,2 --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]' 'lam0=[3e-5,3e-4]' 'momentum=[0.8,0.95]'` | 3 × (1 + 8) = **27** passes ≈ 9 h: too close to the script's 10 h, raise `#SBATCH --time` |
| `--datasets imagenetc --methods dota-decay --stream-seed 0,1,2 --grid dota-decay 'memory=[1000,2000,10000,20000]'` | 3 × (1 + 4) = **15** passes ≈ 7 h (≈ 28 min per DOTA pass) |
| `--datasets cifar10c/eurosat --stream-seed 0,1,2`, default methods | `plan: {'cifar10c': 18, 'eurosat': 6} runs per dataset = 24 passes` (eurosat once) |

## 5. Recommended workflows

### Reproducing the reported results

Use [`results/reproduce_results.ipynb`](../results/reproduce_results.ipynb) to rebuild the analysis from the committed `.out` logs. It requires Python, NumPy, pandas, Matplotlib, and Jupyter. This workflow needs no GPU, datasets, or CLIP weights.

From the repository root:

```bash
conda create -n tta-results python=3.10 numpy pandas matplotlib jupyterlab
conda activate tta-results
jupyter lab results/reproduce_results.ipynb
```

Run all cells with the notebook working directory set to either the repository root or `results/`. The notebook reads `results/calibration/` and `results/test/`, reconstructs numerical tables, diagnostics, and three result plots, and checks 399 reported values against the reconstructed results with explicit rounding tolerances. It excludes `results/archive/` and `tda-adaptive` runs.

Pairing uses identical `stream_sha256` values, preferring the same job, then the same node, then another matching job. It uses unrounded accuracies for paired changes. CIFAR-C, fMoW, and stationary comparisons pair each variant with its baseline in the same job; ImageNet-C calibration also uses baselines from separate jobs.

Tables and plots are displayed inline. The notebook does not automatically overwrite the published CSVs or PNGs in [`results/paper/`](../results/paper/). The protocol illustration is a separate explanatory figure. No local dashboard or private result-collection scripts are needed to run this notebook.

### Running the report methods on a small stream

Prepare CIFAR-10-C and the [inference environment](../README.md#running-new-experiments), then run this inside a CUDA GPU allocation. From the repository root:

```bash
cd drift-adapter
python drift_adapter_runner.py \
    --datasets cifar10c --protocol continual \
    --corruptions gaussian_noise,snow --n-per-domain 200 --stream-seed 0 \
    --methods clip,tda,tda-decay,dota,dota-decay \
    --set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000 \
    --data-root /path/to/datasets/ --log-path ./log
cd ..
```

This checks execution on two small segments. The full report uses 5,000 images per synthetic segment and seeds `0,1,2,3,4`. Gradual report runs additionally require `--protocol gradual --gradual-steps 5` and severities 1, 3, and 5 on disk. Full fMoW runs use `--n-per-domain 0`.

### Calibration to evaluation

The report calibrates on **ImageNet-C** using five stream seeds (`0,1,2,3,4`) and 5,000 sampled image IDs per domain. For each seed, methods and grid values use the same stream. The continual protocol uses severity 5; reduced gradual uses `1,3,5,3,1` for one round.

- TDA-decay grid: `lam0 = [0.0001, 0.0003, 0.001, 0.003, 0.01]`.
- DOTA-decay grid: `memory = [1000, 2000, 5000, 10000, 20000]`.
- Other baseline parameters remain fixed.

The committed [calibration commands](../results/calibration/imagenetc/calibration_jobs.txt) contain the actual jobs and splits across seeds. They also include exploratory `tda-adaptive` experiments. For the report, each decay method sweeps one parameter with `--grid-mode oat`; the CLIP/TDA/DOTA baselines are supplied by the baseline jobs and matching runs as documented in the reproduction notebook.

Select the value maximizing the equally weighted protocol means:

```text
score(value) = (mean_accuracy_over_5_seeds_continual
               + mean_accuracy_over_5_seeds_gradual) / 2
```

The selected settings are `lam0 = 0.0001` and `memory = 20000`. Transfer them unchanged to the evaluation datasets using one `--set` flag:

```bash
--methods clip,tda,tda-decay,dota,dota-decay \
--set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000
```

ImageNet-C rows are calibration results and stay outside the final CIFAR-C evaluation tables. See the [calibration CSV](../results/paper/tables/calibration_results.csv) and [synthetic evaluation CSV](../results/paper/tables/synthetic_results.csv).

### Frozen CIFAR-C test after ImageNet-C calibration

`results/test/ctta_dataset/test_ctta_dataset_jobs.txt` (`test_run.txt` until 2026-11-22) contains the four copy-and-paste
`sbatch` commands actually run (jobs 783138, 783139, 783231, 783232), in the same format as
`calibration_jobs.txt`; the benchmark ones are in `results/test/benchmark_dataset/test_benchmark_dataset_jobs.txt`. Jobs 3 and 4 chain two runner calls
with `&&` (gradual seeds 3,4, then continual seeds 0–4): their `.out` has two headers. They use the existing `cluster/run_drift_adapter.sh`, without a grid.
Run commands from the repository root and change the allocation (`--account=3222225`) as needed.
The launcher expects conda environment `tta` and data in `../dataset/` relative to
`drift-adapter`; append `--data-root /absolute/path/to/datasets` if necessary.
Use the same commit, dependencies, weights and loader settings across accounts.
Submit the commands in batches that fit your allocation's current queue and resource limits.

- Datasets: CIFAR-10-C and CIFAR-100-C; seeds 0,1,2,3,4.
- Protocols: continual at severity 5, and reduced gradual 1,3,5,3,1; one round,
  standard corruption order, 5,000 images per segment.
- The historical jobs run `clip,tda,tda-decay,tda-adaptive,dota,dota-decay` on the identical stream.
  The report analyzes the five methods excluding `tda-adaptive`; the reproduction notebook filters it out.
  Each dataset/seed uses the same original image IDs across methods and both protocols;
  different seeds sample different subsets/orders, which can overlap.
- Settings in the saved jobs: `tda-decay.lam0=0.0001`; exploratory `tda-adaptive.delta=0.2`, with
  `lam0=0.0001`, `kappa=0.1`, `momentum=0.9`; `dota-decay.memory=20000`.
  Cache capacities stay at 3 positive / 2 negative entries per class; no rescaling.
- The saved six-method jobs contain 120 method passes and 27 million image presentations overall.
  Continual has 75,000 presentations per pass; gradual has 375,000. Running only the five report methods
  gives 100 passes and 22.5 million image presentations across the same datasets, protocols, and seeds.

Keep the `.out` files for numerical reproduction and the `.err` files for progress, warnings,
and tracebacks. The results-reproduction notebook reads `.out` only (§7).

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
# two stream seeds and a greedy grid over two keys: 2 x (2 + 3) = 10 passes
sbatch cluster/run_drift_adapter.sh --datasets cifar10c --n-per-domain 100 --corruptions gaussian_noise,snow \
    --methods clip,tda-adaptive --stream-seed 0,1 --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02]'
# a recurring stream and a CoOp/OOD dataset in one job
sbatch cluster/run_drift_adapter.sh --datasets cifar10c/eurosat --protocol recurring --rounds 2 \
    --n-per-domain 200 --corruptions gaussian_noise,snow --methods clip,tda,tda-adaptive
```

```python
# Colab/Kaggle launch notebook, configuration cell
RUNS = {'drift_adapter': {'datasets': ['cifar10c'],
                          'args': ['--n-per-domain', '200', '--corruptions', 'gaussian_noise,snow,fog']}}
```

## 6. Running

Model inference calls `.cuda()` and requires a CUDA-capable GPU. For environment setup, see
the [project instructions](../README.md#running-new-experiments). The saved-results analysis in
[§5](#5-recommended-workflows) runs on a CPU, including on machines without CUDA.

### Bocconi HPC cluster

From the repository root, after preparing the datasets and the `tta` environment:

```bash
sbatch cluster/run_drift_adapter.sh [drift_adapter_runner.py arguments]
```

- Defaults of the script: `--datasets cifar10c/cifar100c/imagenetc --protocol continual
  --n-per-domain 5000 --data-root ../dataset/ --backbone ViT-B/16 --log-path ''`, all 6 methods.
  Arguments after the script are appended, so they override these (argparse: last value wins).
- Resources: 1 GPU (may be a MIG slice, see `nvidia-smi` in the `.out` header), 6 CPUs (one
  DataLoader worker per CPU, from `SLURM_CPUS_PER_TASK`), 10 h. QOS `stud`: 12 CPUs, 2 GPUs, 2 running
  jobs, 4 submitted per user in the original project allocation. Check the limits of your current
  allocation and set the requested time before submitting longer plans.
- Times (continual, 75,000 images per run): CIFAR-C ~8-9 min per TDA-family run (clip included),
  ~12-14 min per DOTA run; ImageNet-C ~7.5 min `clip`, ~20 min per TDA run, ~28 min per DOTA run.
  All 6 methods on the 3 datasets: ~4 h; `--protocol recurring --rounds 3 --n-per-domain 2000`
  (90,000 images): ~4.8 h. Time scales with the images per run and the number of runs in `plan:`
  (× the stream seeds). A gradual `--gradual-steps 5` pass shows 5× the images of a continual one
  (375,000 on ImageNet-C, ≈ 2 h per TDA-family pass). Check `plan:` × time per pass against the
  script's 10 h or request a longer time within your allocation's limits. These are measurements
  from the project hardware, not runtime guarantees for other machines.
- Output: `results/drift_adapter_<jobID>.out` (header with date, node, commit, args, GPU; then all of
  stdout) and `.err` (progress bars, warnings, tracebacks). Commit only `results/` from the cluster.

### Colab / Kaggle

[`test_colab.ipynb`](../notebooks/test_colab.ipynb) / [`test_kaggle.ipynb`](../notebooks/test_kaggle.ipynb), generated by
[`generate_notebooks.py`](../notebooks/generate_notebooks.py). Make persistent changes to these launch
notebooks in the generator and regenerate both platform versions. This does not apply to the separate
results-reproduction notebook under `results/`. In the configuration cell compose `RUNS = {method: {'datasets': [...],
'args': [...]}}` with method `drift_adapter` (default dataset `cifar10c`; `args` are appended to
`drift_adapter_runner.py --datasets ... --protocol continual --data-root ... --backbone ViT-B/16
--log-path ''`, with the whole split per domain unless `--n-per-domain` is given). The notebook
clones the repo from GitHub (branch `BRANCH` in the generator), downloads the datasets, writes
`results/drift_adapter_<RUN_ID>.out/.err` and prints their paths to download. Push changes before running.

### Direct call

The following example runs the five report methods with their transferred forgetting settings on a recurring stream. Recurring streams are an additional supported protocol, outside the report's main evaluation. From the repository root:

```bash
cd drift-adapter
python drift_adapter_runner.py --datasets cifar10c/cifar100c --protocol recurring --rounds 3 \
    --n-per-domain 2000 --data-root /path/to/datasets/ --log-path ./log \
    --methods clip,tda,tda-decay,dota,dota-decay --stream-seed 0,1,2 \
    --set retention.tda-decay.lam0=0.0001 retention.dota-decay.memory=20000
```

`WANDB_MODE=disabled` is set by the runner. DataLoader workers: `$SLURM_CPUS_PER_TASK`, else 8.

## 7. Output

### stdout (`.out`)

```
datasets: ['cifar10c'] | methods: ['clip', 'tda', 'tda-decay', ...]          <- once, before CLIP
                                  [| stream seeds: [0, 1, 2]] [| grid mode: greedy]
warning: cifar10c: rounds [2] reuse images of an earlier round (...)         <- only when rounds wrap
--grid tda-adaptive kappa=0.1: equal to the center, already the plain tda-adaptive run
  clip: yaml + --set                                                          <- one line per planned run
  tda-decay[lam0=0.0001]: retention.tda-decay.lam0=0.0001                     <- oat (greedy: one line per
plan: {'cifar10c': 7} runs per dataset = 7 passes                                 method and its keys)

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

- **Several stream seeds**: the plan line ends with `(CTTA datasets: 3 stream seed(s) [0, 1, 2] x
  ...)`; a new `protocol:` line (with `seed=<s>`) is printed whenever the next run is on another
  seed, so every result line belongs to the latest `protocol:` above it. Structured `run record:`
  lines also contain the stream settings directly; `stream:` appears once per seed; `<ds> timing (stream seed s): {...}`
  per seed; failures read `!!!! <label> failed on <ds> (stream seed s), ...`. A CoOp/OOD dataset
  prints `<ds>: single-domain dataset, --stream-seed [...] not applied` and runs once. With one seed
  every line is as before.
- **Greedy**: the `greedy ...` report (§4) after each key and method; **oat** with several seeds:
  the `oat <ds> <m> <key>` tables after the dataset. Both are log only.

- `protocol:` = `<protocol> [rounds=R] n=<n|all> severity=<s>|severities=1,2,3,4,5,4,3,2,1
  order=<order> seed=<seed> window=<w> [offset=K] [no-fresh] [corruptions=a,b]` (`rounds` omitted
  for continual; `offset`, `no-fresh`, `corruptions` only when set; fMoW: no `severity`, no `offset`). CoOp/OOD:
  `single (TDA order, seed 1)`. The historical archive summaries also store this description in their `protocol` column.
- DOTA family: instead of TDA's prints, DOTA's timestamped log lines (`Processing ...`, its config,
  `Last 1000 samples' accuracies ...` every 1000 images, the final `{'overall_fusion_accuracy': ...}`).
- The final `---- <m> accuracy on <ds> <protocol> stream` line prints `--protocol` even for a
  CoOp/OOD dataset (its stream is the single segment anyway).
- Failures: `!!!! <label> failed on <ds>, moving to the next run` (one run, also an exit inside its
  `main()`), `!!!! <ds> failed, moving to the next dataset` (a stream could not be built), and
  `failed: [...]` as the exit message.

### `<ds> results (<m>)`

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

The report's first/last-window comparison is computed offline from `acc_series`, using pairs of
500-image blocks to form 1,000-image windows after each of 14 corruption-domain changes. It skips
the initial cold-start domain. This is a separate statistic from the runner's default `recovery@200`.

`<ds> timing:` (once per dataset, after all runs) repeats every run's `timing` and adds `vs_clip` =
ratio to the `clip` run of the same dataset and stream seed in this job (`None` without `clip`). `vs_clip` is not in
the diagnostics line nor in `results.jsonl`.

### `results.jsonl` and `.log` (only with `--log-path`)

`<log-path>/<ds1>_<ds2>_..._<protocol>_<date>.log` is a copy of stdout. `<log-path>/results.jsonl`
gets one line per run: `date`, `dataset`, `method`, `variant` (the label), `overrides`
(`["retention.tda-decay.lam0=0.0001"]` for a grid run), `backbone`, `stream` (the stream arguments
of that run, `seed` = its stream seed; also written for CoOp/OOD where they are ignored), `config`
(the effective config), plus `accuracy`, `recovery` and the diagnostics. Greedy grid jobs add
`greedy` to the runs of a swept method: `{"step": 0, "role": "center"}` or `{"step": i, "key": k,
"value": v, "fixed": {earlier winners}, "role": "candidate"}`; the choice itself is in stdout only. The cluster script and the notebooks pass `--log-path ''`: no
`.log`, no `results.jsonl`.

### Structured `run record:` lines

Each completed run prints one JSON record prefixed with `run record: `. This is the numerical reproduction notebook's primary input, together with the per-segment and diagnostics lines. Fields include:

- `dataset`, `method`, `variant`, `backbone`;
- `stream`, including protocol, stream seed, and sampling settings;
- `config`, the effective parameters used by that run;
- `sample_sha256`, `stream_sha256`, `original_count`, `presentations`;
- `accuracy`, `recovery`, `timing`, `metric_settings`, and `diagnostics`.

Use the hashes and settings to match streams across runs. A matching stream does not by itself establish matching hardware, software, or model configuration. Prefer paired comparisons from the same job.

### Saved logs and report assets

| Path from the repository root | Contents |
|---|---|
| [`results/calibration/imagenetc/`](../results/calibration/imagenetc/) | Calibration jobs, `.out`/`.err` logs, and supporting summary exports. |
| [`results/test/ctta_dataset/`](../results/test/ctta_dataset/) | Final CIFAR-C and fMoW runs, plus synthetic evaluation preparation commands. |
| [`results/test/benchmark_dataset/`](../results/test/benchmark_dataset/) | Final stationary benchmark runs and preparation commands. |
| [`results/reproduce_results.ipynb`](../results/reproduce_results.ipynb) | Reconstructs report results from calibration and evaluation `.out` logs. |
| [`results/paper/figures/`](../results/paper/figures/) | Protocol illustration and three result figures used in the project README. |
| [`results/paper/tables/`](../results/paper/tables/) | Five CSV tables accompanying the report. |
| [`results/archive/`](../results/archive/) | Earlier runs and summaries, excluded from the report reproduction notebook. |

The paper CSVs are [synthetic results](../results/paper/tables/synthetic_results.csv), [stationary benchmarks](../results/paper/tables/stationary_benchmarks.csv), [hyperparameters](../results/paper/tables/hyperparameters.csv), [calibration results](../results/paper/tables/calibration_results.csv), and [fMoW yearly results](../results/paper/tables/fmow_yearly_results.csv).

Accuracy columns ending in `_pct` use percent. Changes ending in `_pp` use percentage points and compare a decay variant with its own family baseline. CSV values retain the paper's rounding; the notebook computes changes from unrounded run accuracies. In the stationary CSV, filter `row_type=dataset` when recomputing dataset averages, to avoid counting the summary rows again.

Archived summaries and older calibration exports may describe historical analysis scripts or dashboards. Those exports are supporting records; use the committed reproduction notebook for the final report analysis. See the [archive notes](../results/archive/README.md) for the earlier experiments.

## 8. Caveats

- **Calibration versus evaluation.** ImageNet-C is used for offline parameter selection; report
  its results as calibration and evaluate the frozen settings on the other datasets. Selecting the
  highest calibration score makes that score optimistic. The clean ImageNet stationary control
  shares underlying validation images with ImageNet-C.
- **Greedy is order-dependent.** One pass of coordinate descent: the keys of `tda-adaptive`
  interact (`kappa` scales the excess over `delta`, `lam0` is the floor of the same clock), so
  another key order can choose another set. Keep the order fixed across jobs (§4).
- **Small differences move greedy.** Candidates run on the same streams (paired), but strict `>`
  on the mean has no tolerance: a 0.01-point gain changes the value and the start of the next
  keys. Read the per-seed values and seed wins before trusting a tiny gain.
- **Transfer across datasets.** Retention values are in images: values chosen on ImageNet-C
  (1,000 classes, 5 images per class per domain at 5,000) may not transfer to CIFAR-10-C (10
  classes); `dota-decay.memory` and the per-class clocks are the most exposed.
- **Environment differences.** Matching input streams can still produce different results across
  GPU nodes or software environments. Prefer variant/baseline comparisons within one job. For
  calibration comparisons across jobs, record the pairing and interpret small gains cautiously.
- **Gradual reuses images.** Within a round all 9 (or 5) severity blocks of a corruption (and all
  corruptions) show the same clean images; severities below 5 are seen twice (ascending, descending),
  with a different display order. No warning is printed.
- **Wrap-around** with `--offset 0`: too many fresh rounds reuse earlier images (warning printed).
- **`stale_cache` measures provenance, not harm**: an entry from another domain can still be correct
  and useful. Also, in gradual every severity counts as a different domain.
- **Timing**: the first run can include GPU / cuDNN warm-up (by default `clip`), affecting
  `vs_clip`. Hardware, loading, and warm-up differences limit comparisons across jobs.
- **ImageNet-C has only the severities on disk**: the mirror has 1–5, but the Colab/Kaggle notebooks
  download severity 5 only (continual); `gradual` and `--severity` < 5 need the other folders.
- **fMoW years are unbalanced** (the first ones a few thousand images, the later ones many more): the
  overall `accuracy` weights larger years more heavily. Retention values measured in images
  span different fractions of each year. Report both the image-weighted accuracy and the
  unweighted yearly mean when comparing temporal performance.
  `recovery` is weak evidence under a gradual shift.
- **DOTA is ViT-B/16 only** (`dota.py` accepts only that backbone); `--backbone RN50` works for the
  TDA family only.
- **`--set` is global and unvalidated for paper keys**; a second `--set` flag replaces the first.

## Layout

```
drift_adapter_runner.py  entry point: checks, plan, stream, each method's main(), metrics, output
drift_tda_methods.py     copy of tda/tda_runner.py + retention policies (tda-decay, tda-adaptive)
drift_dota_methods.py    DotaDecay, subclass of dota/dota.py's DOTA (dota-decay)
ctta_datasets/           corruptions.py (CIFAR-C / ImageNet-C readers), fmow.py (fMoW reader, years),
                         streams.py (protocols, stream hashes), loader.py (stream DataLoader, startup checks)
configs/                 <ds>.yaml: TDA cache + DOTA values per CTTA dataset; retention.yaml: our
                         retention parameters, for every dataset
../results/reproduce_results.ipynb   analysis of the saved calibration and evaluation logs
../results/paper/                    report figure exports and CSV tables
```
