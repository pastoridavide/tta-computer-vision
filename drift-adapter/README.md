# drift-adapter: TDA cache retention under continual distribution shift

Second study of the project. Instead of i.i.d. test sets, the test stream **changes distribution
over time** (continual test-time adaptation, CTTA): the same frozen CLIP sees, one image at a time,
a sequence of corruption domains that can change gradually and come back later.

**Question.** TDA keeps a cache entry only because it has low entropy, regardless of age. After a
domain shift the cache may stay full of confident but stale entries from the previous domain. Does a
cache that forgets (with a fixed or a drift-driven decay) adapt better, at the same memory budget?

Only the **retention rule** of TDA's positive/negative caches changes. Backbone, prompts, cache
readout and hyperparameters are TDA's (`tests/test_cache.py` checks that the `entropy` policy
reproduces TDA's cache logits exactly).

## Policies

| Policy | Retention score (higher = kept) | What it tests |
|---|---|---|
| `zeroshot` | no cache | is adaptation useful at all |
| `entropy` | `-H` | TDA as published |
| `fifo` | insertion time | plain recency |
| `decay` | `(1-H) * exp(-lam0 * age)` | fixed age decay |
| `drift` | `(1-H) * exp(-(A_c(t) - A_c(t_j)))` | **ours**: class clock `A_c` runs faster when recent features of class `c` move away from the cached ones (`d_c = 1 - cos(recent_c, memory_c)`, `lam_c = lam0 + kappa * max(0, d_c - delta)`) |
| `oracle` | TDA, cache reset at true domain switches | diagnostic upper reference (uses privileged boundaries) |

Formulas and details: `cache.py`. Untuned defaults: `configs/<dataset>.yaml`.

## Streams (`streams.py`)

| Protocol | Sequence | Notes |
|---|---|---|
| `continual` | 15 corruptions once, severity 5, CoTTA order | standard CTTA |
| `recurring` | the continual sequence × `--rounds` | returning domains; fresh images each round when the split is large enough (`--no-fresh` = same images) |
| `gradual` | per corruption severity 1→5→1 | CIFAR-C only (ImageNet-C is downloaded at severity 5 only) |

`--order random` permutes the corruptions (seeded), `--n-per-domain` sets images per visit.
Images are shuffled within each visit (the ImageNet-C mirror is sorted by class).

## Running

```bash
cd drift-adapter
python drift_runner.py --dataset cifar10c --protocol recurring --rounds 3 --n-per-domain 2000 \
    --data-root ../dataset/ --feature-cache features
python tests/test_cache.py        # CPU, no data needed
```

CLIP runs **once** per stream; the policies then replay its cached outputs, so one job compares all
of them on identical inputs. With `--feature-cache` the CLIP outputs are saved and reused by later
jobs on the same stream (hyperparameter sweeps cost seconds). Overrides: `--set drift.kappa=0.2
positive.alpha=1.0`. Default single view per image; `--views 63` reproduces TDA's AugMix setting
(~64x slower).

Output: one line per policy

```
---- drift    accuracy: xx.xx | recovery@200: xx.xx | per round: [...] | stale cache: 0.xx | ...
RESULT {"dataset": ..., "policy": "drift", "acc": ..., "recovery": ..., "per_round": [...], ...}
```

- `accuracy`: whole stream. `recovery@W`: accuracy on the first W images after each domain switch.
- `per round`: accuracy of each pass of a recurring stream.
- `stale cache`: mean fraction of positive-cache entries inserted in a domain other than the current one
  (diagnostic only, never used by the methods).

On the cluster: `sbatch cluster/run_drift.sh [args]`, then
`python drift-adapter/scripts/collect_drift.py` → `results/drift_summary.csv`.

## Data

`bash drift-adapter/scripts/download_data.sh cifar10c cifar100c imagenetc` (login node, repo root).

| Dataset | Source | Disk | Layout under `--data-root` |
|---|---|---|---|
| CIFAR-10-C | Zenodo 2535967 | 2.9 GB | `CIFAR-10-C/<corruption>.npy`, `labels.npy` |
| CIFAR-100-C | Zenodo 3555552 | 2.9 GB | `CIFAR-100-C/...` |
| ImageNet-C sev. 5 | HF `WNJXYK/TTA-ImageNet-C` (parquet) | 10.6 GB | `imagenet-c/data/<corruption>/severity_5/*.parquet` |

ImageNet-C needs `pyarrow` (in `cluster/environment.yml`). Its labels follow the sorted-WordNet-id
order, the same as TDA's ImageNet class names. Our ImageNet-C subset is a seeded random sample, not
RobustBench's fixed 5,000-image list used by CoTTA.

## Layout

```
drift_runner.py   CLIP once over the stream, then replay each policy; metrics
cache.py          TDA cache with pluggable retention policies
streams.py        continual / recurring / gradual streams
utils.py          CLIP helpers from tda/utils.py (device-agnostic) + AugMix views
datasets/         CIFAR-C / ImageNet-C readers, ImageNet class names (from tda/)
clip/             copy of tda/clip
configs/          TDA cache values + retention defaults per dataset
scripts/          download_data.sh, collect_drift.py
tests/            test_cache.py
```
