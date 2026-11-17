# results/archive: results that did not come from a cluster job

The standard result of this repo is a cluster job: `results/<method>_<jobID>.out/.err`, with date,
node, commit, args and GPU at the top, read by `cluster/collect_results.py` into
`results/summary.csv`. The files here predate that standard or were produced outside it. They are
kept **unchanged** and `collect_results.py` also reads them into `summary.csv`: their rows have
`job_id` = the archive path (the key back to the file) and blank cells for what the file lacks.

## `benchmark_results.json`

- **Origin:** Sara Pulidori, commit 7e0beb7 (2026-11-11, "Save completed Colab benchmark and
  results"); moved here unchanged on 2026-11-17 (it was `results/benchmark_results.json`).
- **Content:** original TDA and DOTA (ViT-B/16) on the 10 Cross-Domain datasets and on
  ImageNet-A/V/R/S/I, run on Google Colab on 2026-11-10/11 with older versions of
  `notebooks/test_colab.ipynb`: our reproduction of the paper tables. One entry per method x
  dataset: `accuracy`, `status`, `return_code`, `timestamp_utc`, and the path of a log on the Colab
  runtime (`/content/...`, not in the repo).
- **Missing vs the standard:** no .out/.err, no job id, no commit, no GPU, no printed config, no
  args. In `summary.csv`: method `tda` / `dota` as for the standard TDA/DOTA jobs, `node` = `colab`,
  `date` = `timestamp_utc`; `commit`, `args`, `config`, `protocol`, `recovery` and the
  `*_same_stream` columns blank. Rows with `status` other than `ok` would be skipped (all are `ok`).

## `gradual_cifar.csv`

- **Origin:** produced by Sara Pulidori's separate runner `drift-adapter/gradual_cifar_runner.py`
  (commits 72d6982 and 456abdc on `main`, 2026-11-16; not on this branch), uploaded by Anna
  Ciapparelli in commit aaba7f4 on `main` (2026-11-17, "Add files via upload"). Taken unchanged
  with `git show main:results/gradual_cifar.csv`. Where it ran (Colab or cluster), on which node
  and with which commit is not recorded.
- **Content:** gradual protocol on CIFAR-10-C and CIFAR-100-C (15 corruptions, severity
  1,2,3,4,5,4,3,2,1 per corruption, 2,000 images per block, one round, stream seed 0, standard
  order), retention values of the time = today's `drift-adapter/configs/retention.yaml`. Columns:
  `accuracy` (whole stream), `severity5_accuracy`, `ascending_accuracy` / `descending_accuracy`,
  `trust_weight` and `c_fit_mean` (DOTA family).
- **Method names** (Sara's runner -> `summary.csv`):

  | file | summary.csv | note |
  |---|---|---|
  | `clip` | `drift-clip` | |
  | `tda` | `drift-tda` | |
  | `decay` | `drift-tda-decay` | lam0 = 1e-3 |
  | `decay-slow` | `drift-tda-decay[lam0=0.0001]` | fixed decay at tda-adaptive's lam0 (1e-4): tda-adaptive without the drift term |
  | `adaptive` | `drift-tda-adaptive` | |
  | `dota` | `drift-dota` | |
  | `dota-decay` | `drift-dota-decay` | memory = 5000 |

- **Missing vs the standard:** no .out/.err, job id, node, commit, args, printed config,
  `recovery`, per-segment accuracies or retention statistics (they were in the runner's own
  `segments.csv` / `results.jsonl`, not committed). In `summary.csv`: `protocol` rebuilt from the
  file's columns (`gradual rounds=1 n=2000 severities=1,2,3,4,5,4,3,2,1 order=standard seed=0`; no
  `window`, since there is no `recovery`); `clip_same_stream` / `dota_same_stream` filled from the
  file's own `clip` / `dota` rows (same stream by construction; whether all methods ran in one
  process on one GPU is not recorded); `date`, `node`, `commit`, `args`, `config`, `recovery` blank.
  `severity5_accuracy`, the phase accuracies, `trust_weight` and `c_fit_mean` stay only in the file.
