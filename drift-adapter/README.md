# drift-adapter: TDA cache retention under continual distribution shift

Second study of the project. Instead of i.i.d. test sets, the test stream **changes distribution
over time** (continual test-time adaptation, CTTA): the frozen CLIP sees, one image at a time, a
sequence of corruption domains that can change gradually and come back later.

**Question.** TDA keeps a cache entry only because it has low entropy, regardless of age. After a
domain shift the cache may stay full of confident but stale entries from the previous domain. Does a
cache that forgets (with a fixed or a drift-driven decay) adapt better, at the same memory budget?

## How TDA is reused

- **`tda` is the original code.** `tda_ctta.py` imports `tda/tda_runner.py` (never copied) and calls
  its `main()`. The only thing it replaces is `build_test_data_loader`, so that dataset names like
  `cifar10c` return a stream loader from `ctta_datasets/`, as a new file in `tda/datasets/` would.
  CLIP loading, seeds, config handling, caches and prints are all TDA's.
- **`clip`** is the same TDA code with both caches disabled (CLIP zero-shot on the same stream).
- **Our variants** run `tda_drift.py`, a copy of `tda_runner.py` that only adds the retention rules.
  `diff ../tda/tda_runner.py tda_drift.py` shows every change; `tests/test_tda_drift.py` checks
  that the shared functions are textually identical.
- `clip/`, `utils.py` and the ImageNet class names come from `tda/` for every method.

## Methods (`--methods`)

What happens when a class queue is full (3 positive / 2 negative slots, TDA's values) and a new
sample arrives:

| Method | Code | Who leaves the full queue | What it tests |
|---|---|---|---|
| `clip` | `tda_runner.py`, caches off | no cache | is adaptation useful at all |
| `tda` | `tda_runner.py` | highest-entropy entry, if the new one is more confident; age ignored | TDA as published |
| `fifo` | `tda_drift.py` | the oldest; the new sample always enters | plain recency |
| `decay` | `tda_drift.py` | lowest `(1-H)·exp(-lam0·age)` | forgetting at a fixed speed |
| `adaptive` | `tda_drift.py` | lowest `(1-H)·exp(-(A_c(t)-A_c(t_j)))`; the class clock `A_c` speeds up when the recent features of class `c` move away from the cached ones | **ours** |
| `oracle` | `tda_drift.py` | as `tda`, but caches emptied at the true domain switches | upper reference (privileged boundaries) |

Formulas: docstring of `tda_drift.py`. Hyperparameters: `configs/<dataset>.yaml` (TDA's cache values
plus an untuned `retention:` block, ignored by the original TDA).

## Streams (`ctta_datasets/streams.py`)

| Protocol | Sequence | Notes |
|---|---|---|
| `continual` | 15 corruptions once, severity 5, CoTTA order | standard CTTA |
| `recurring` | the continual sequence × `--rounds` | returning domains, fresh images each round when the split is large enough (`--no-fresh` = same images) |
| `gradual` | per corruption severity 1→5→1 | CIFAR-C only (ImageNet-C is downloaded at severity 5 only) |

`--order random` permutes the corruptions (`--stream-seed`), `--n-per-domain` sets images per visit.
Images are shuffled within each visit (the ImageNet-C mirror is sorted by class). The stream is
built once and identical for all methods of a run.

## Running

```bash
cd drift-adapter
python tda_ctta.py --datasets cifar10c/cifar100c/imagenetc --protocol recurring --rounds 3 --n-per-domain 2000 \
    --methods clip,tda,fifo,decay,adaptive,oracle --data-root ../dataset/ --log-path ./log \
    [--set retention.adaptive.kappa=0.2 positive.alpha=1.0]
```

Datasets run one after the other (`--datasets a/b/c`, as in TDA; `--dataset a` is an alias kept for
the notebooks); all methods run on each dataset's stream. A dataset that fails is skipped.

Cluster: `sbatch cluster/run_drift.sh [same args]` (default: all 3 datasets, continual, 5,000 images per domain) → everything in `results/drift_<jobID>.out`,
then `python cluster/collect_results.py` as for the other methods.

### Output

Logged to stdout and, with `--log-path`, also to `<log-path>/<dataset>_<protocol>_<date>.log` plus
one line per method in `<log-path>/results.jsonl` (as latent-hole). For each method:

```
protocol: recurring rounds=3 n=2000 severity=5 order=standard seed=0 window=200   <- once, at the top
==== method: adaptive (tda_drift.main) ====
Processing cifar10c dataset.                      <- TDA's own prints
---- TDA's test accuracy: xx.xx. ----             <- every 1000 images and at the end (TDA)
[segment 3/45] snow@5 round 0: accuracy xx.xx     <- at the end of every domain visit
cifar10c results (adaptive): {'accuracy': ..., 'recovery': ...}
cifar10c diagnostics (adaptive): {'per_round': [...], 'per_segment': [...], 'stale_cache': ...}
---- adaptive accuracy on cifar10c recurring stream: xx.xx | recovery@200: xx.xx | per round: [...] ----
```

Results (→ `results/summary.csv` via `python cluster/collect_results.py`, one row per method named
`drift-<method>`, columns `accuracy`, `recovery`, `protocol`, `clip_same_stream` = the `clip` run of
the same job):
- `accuracy`: whole stream (same number as TDA's last print).
- `recovery`: accuracy on the first `--window` images after each domain switch.

Diagnostics (log only, like latent-hole's):
- `per_round`: accuracy of each pass of a recurring stream; `per_segment`: of each domain visit.
- `stale_cache`: mean fraction of positive-cache entries inserted in another domain (measured
  every `--diag-every` steps; the methods never see domains).

Per-step results come from two read-only hooks around TDA's `cls_acc` and update functions: they
record and return the original values unchanged.

## Tests (CPU, Mac)

```bash
python tests/test_tda_drift.py                       # code identity, policies, streams
python tests/smoke_cpu.py --clip-root ../weights/clip -- --dataset cifar10c --data-root <fake data> \
    --n-per-domain 20 --log-path ''                  # whole pipeline, .cuda() disabled
```

## Data

`bash drift-adapter/scripts/download_data.sh cifar10c cifar100c imagenetc` (login node, repo root).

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
tda_ctta.py        entry point: builds the stream, runs each method's main(), stream metrics, logs
tda_drift.py       copy of tda/tda_runner.py + retention policies (fifo, decay, drift, oracle)
ctta_datasets/     corruptions.py (CIFAR-C / ImageNet-C readers), streams.py, loader.py
configs/           TDA cache values + retention block, per dataset
scripts/           download_data.sh
tests/             test_tda_drift.py, smoke_cpu.py
docs/              local only (gitignored): group proposal, dataset research
```
