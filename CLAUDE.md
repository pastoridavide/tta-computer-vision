# CLAUDE.md

Course project (Deep Learning for Computer Vision): training-free test-time adaptation (TTA) of a
frozen CLIP. Two published baselines (TDA, DOTA) plus our study, **drift-adapter**. Every method only
changes the inference-time adaptation step; the backbone (CLIP, data loaders) is the same.
See `README.md` for the full overview and the reference numbers from the papers.

Our earlier method **latent-hole** (folder, cluster script, jobs and results) was removed from `main`
on 2026-11-15; it lives only in the **local** branch `latent-hole` (never push it; called `legacy`
until 2026-11-17). Branch `legacy` (on GitHub) = `main` as it was on 2026-11-17 (aaba7f4), before the
unified pipeline: it keeps the colleagues' separate gradual CIFAR runner and scripts.

**drift-adapter** (`drift-adapter/README.md`): the
original TDA (imported from `tda/`, not copied) and our cache-retention variants (`tda-decay` = fixed
decay, `tda-adaptive` = our drift-driven decay; in `drift_tda_methods.py`, a copy of `tda_runner.py`),
and the original DOTA (imported from `dota/`) with our forgetting variant (`dota-decay`; in
`drift_dota_methods.py`, a subclass of DOTA's model) on continual TTA streams
(CIFAR-10-C, CIFAR-100-C, ImageNet-C; continual / recurring / gradual; fMoW with the years 2002→2017
as domains, BayesTTA's protocol) and on the single-domain
CoOp/OOD datasets of TDA/DOTA (TDA's own loader, one segment). Methods: `clip, tda, tda-decay,
tda-adaptive, dota, dota-decay` (renamed from `decay`/`adaptive` and `fifo`/`oracle`/`dota-oracle`
removed on 2026-11-17; old `.out` keep the old names). `--grid` tunes our retention parameters in
one job: greedy coordinate descent by default (keys in command-line order, mean accuracy over the
stream seeds of `--stream-seed 0,1,2`), `--grid-mode oat` = one at a time (the only mode before
2026-11-18). **Classification only**:
the segmentation framing of the group proposal (Cityscapes→ACDC, SegFormer) was dropped on 2026-11-10 because TDA would have to be redesigned for dense prediction.

## Structure

```
tda/           official TDA code (kdiAAA/TDA), unchanged          entry point: tda_runner.py
dota/          official DOTA code (skylineeeeen/DOTA), unchanged  entry point: dota.py
drift-adapter/ our study: TDA/DOTA memory retention on CTTA streams (+ CoOp/OOD)  entry point: drift_adapter_runner.py
               NOT self-contained on purpose: imports clip/, utils.py, datasets/ and tda_runner.py
               from tda/ and dota.py (with dota/'s utils.py) from dota/ (sys.path), so the TDA and
               DOTA baselines are the published code. ctta_datasets/ = stream loaders (the only
               thing swapped into tda_runner / dota; fmow.py = fMoW by year), drift_tda_methods.py = copy of tda_runner.py +
               retention policies, drift_dota_methods.py = DotaDecay (subclass of dota.DOTA).
               Config = configs/<ds>.yaml (CTTA) or tda/configs + dota/configs/vit (CoOp/OOD, the
               `dota` block composed by the runner), plus configs/retention.yaml for every dataset.
               calibration_jobs.txt = the sbatch commands of the calibration actually run.
               calibration_plan.py / calibration_report.py / test_calibration_report.py (written by
               a colleague) = an earlier calibration plan that was not executed as such; keep them:
               the runner imports stream_manifest (sample/stream hashes) from calibration_report.py.
               calibration/<dataset>/<method>/calibration_output/ = logs of the finished calibration
               jobs (`baseline` = the clip/tda/dota jobs); calibration/imagenetc/results_dashboard.html =
               copy of the local dashboard (see results/), the only result table in git.
               The colleagues' CALIBRATION_SUMMARY.md / calibration_*.csv in those folders come from
               their own scripts (not in the repo): leave them as they are.
               docs/ local only (STATO.md = project status, DATASET_RESEARCH.md, proposal PPT)
cluster/       Slurm job scripts (run_tda.sh, run_dota.sh, run_drift_adapter.sh) + conda environment.yml;
               cluster/calibration/ = a colleague's own launch scripts (kept as she committed them)
results/       new cluster/notebook output: <method>_<jobID>.out/.err (committed from the cluster).
               Jobs land here (#SBATCH --output); finished ones are moved from the Mac with git mv:
               calibration jobs to drift-adapter/calibration/<dataset>/<method>/calibration_output/
               (keep the file names as committed), runs before the calibration to results/archive/
               (with archive/summary.csv and the results made outside cluster jobs, see its README.md).
               Never move a running job's files (git pull on the cluster would unlink the file it writes).
               The result tables are built on the Mac only, by the user's local pipeline in
               docs/results_report/ (gitignored, not on GitHub or the cluster):
               `python docs/results_report/collect_results.py` (stdlib; never edit its output by hand)
               reads every .out under results/ and drift-adapter/calibration/: drift .out with
               `run record:` lines go to docs/results_report/runs.csv (one row per run, with the
               clip/tda/dota run of the same stream_sha256, also from another job), runs_segments.csv
               and runs_series.csv (local); the others to results/archive/summary.csv (tracked, one row
               per job x dataset x method). Then docs/results_report/build_results_report.py builds
               the dashboard (view 1 = archive, view 2 = run tables) and copies its HTML to
               drift-adapter/calibration/imagenetc/results_dashboard.html, the copy committed to git.
               JOBS.md = log of every job (purpose, commit, variables, results, reading), edited only
               from the Mac: add a block whenever the user reports a new sbatch, fill it when the
               results are pulled, then rerun the local pipeline (collect_results.py, build_results_report.py)
docs/paper/    TDA, DOTA, BayesTTA, MS-TTA and CoTTA papers (PDF)
docs/cluster/  Bocconi HPC cluster docs (pages 01–09 as Markdown + PDFs)
docs/PASSAGGI.md  log of the setup steps done so far + open issues (Italian)
               (all of docs/ is gitignored: local only, not on GitHub or the cluster)
notebooks/     Colab/Kaggle launch notebooks (versioned), generated by generate_notebooks.py
dataset/ weights/   gitignored; on the Mac: 4 datasets (caltech-101 dtd eurosat ucf101) and CLIP
                    RN50.pt / ViT-B-16.pt, kept only as local copies (nothing runs on the Mac)
```

`tda/` and `dota/` are **self-contained** on purpose: each has its own `clip/`, `datasets/`, `utils.py`,
`configs/`, `scripts/`. Scripts are run from inside the folder (`cd tda && python tda_runner.py ...`)
so that `import clip`, `import utils` and relative paths like `configs/` resolve to that folder.
Do not try to deduplicate the shared code across folders.

## Rules

- **Never modify `tda/` or `dota/`.** They are the reproducible baselines. Work around their bugs
  from outside (launch flags, environment variables, wrappers in the notebooks/job scripts).
  `git diff tda-original -- tda/` must stay empty apart from the folder move;
  `dota/` must match upstream `skylineeeeen/DOTA` (minus its Codex `AGENTS.md`/`skills/`).
- All our code goes in `drift-adapter/`. It may change freely.
- drift-adapter: the `tda` method must stay the unmodified `tda/tda_runner.py`. drift_adapter_runner.py may
  only swap its `build_test_data_loader` and `get_config_file` (dataset + config) and wrap
  `cls_acc` / `update_cache` with read-only recorders. Retention changes go in `drift_tda_methods.py`, kept
  as close as possible to `tda_runner.py` (check with `diff ../tda/tda_runner.py drift_tda_methods.py`).
  Same for `dota`: the unmodified `dota/dota.py`, with only `build_test_data_loader`, `get_config_file`
  and `cls_acc` swapped/wrapped; `dota-decay` also swaps `dota.DOTA` for `DotaDecay`
  (`drift_dota_methods.py`, a subclass that only overrides `fit`; through `dota_factory`, because
  `DOTA.__init__` calls `super(DOTA, self)` on the module global). DOTA's count `c` keeps DOTA's
  update (trust ramp); forgetting acts only on a separate count `c_fit`.
- Nothing runs locally: no CUDA on the Mac (the code calls `.cuda()`).
- The notebooks are generated by `notebooks/generate_notebooks.py`: edit the script and regenerate
  (never the `.ipynb` by hand), so the Colab and Kaggle versions stay in sync. They are pure
  triggers of the methods' entry points, independent of the `cluster/run_*.sh` scripts: never
  describe them via the `.sh`. Update them only when a method's launch command changes, never for
  changes to the methods' Python code or output.

## Where code runs

1. **Colab / Kaggle**: quick tests via `notebooks/test_colab.ipynb` / `test_kaggle.ipynb`. The user
   composes one dict, `RUNS = {method: {'datasets': [...], 'args': [...]}}` (methods `tda`, `dota`,
   `drift_adapter`, run in dict order; `datasets` missing = the method's defaults; `args`
   drift_adapter only). The notebook clones the repo from GitHub
   (`pastoridavide/tta-computer-vision`, currently **public**; if made private again it needs a
   `GITHUB_TOKEN` secret; `HF_TOKEN` only for ImageNet `I`), installs the packages, downloads the
   union of all datasets once (koorye/ImageNet from Hugging Face, CIFAR-C from Zenodo, ImageNet-C
   from HF `WNJXYK/TTA-ImageNet-C`, fMoW = Wild-Time `fmow.pkl` from Google Drive + PNGs streamed from
   the WILDS tar, or on Kaggle a mounted private Kaggle Dataset that is only symlinked, all in Python
   in the notebook; Kaggle `DATA_DIR` = `/kaggle/temp/data`), then runs each method in one process (IPython `!`, output
   copied to the .out/.err with `tee`) into its own `results/<method>_<YYYYMMDDHHMMSS>.out/.err` (same RUN_ID for
   all methods, node `colab`/`kaggle`); a failed method does not stop the next ones. It deletes the
   data and prints the .out/.err paths to download (tables are rebuilt locally). No resume: an interrupted run is started again. Changes
   must be pushed to GitHub before a notebook can see them.
2. **Bocconi HPC cluster**: full runs, **no notebooks**. Details in `docs/cluster/` (01–09).
   - **Use only commands from `docs/cluster/`** when guiding the user on the cluster; if something
     else is needed (git, wget, `conda install`), say explicitly that it is not in the docs.
   - Login `ssh 3222225@slogin.hpc.unibocconi.it` (VPN GlobalProtect off campus; the PDF tutorial's
     `slogin.unibocconi.it` is wrong). Login node `slnode01` (no GPU, no compute); GPU nodes `gnode0X`.
   - Slurm: `--account=3222225 --partition=stud --qos=stud`, `--gpus=1`, time limit 1 day,
     home quota 50 GB (`lquota`).
   - QOS `stud` limits per user (`docs/cluster/04-resources.md`): **12 CPUs** in total (cores, not GB),
     2 GPUs, 2 running jobs, 4 submitted. Jobs that would exceed a limit wait in the queue (`PD`),
     so two jobs meant to run together need `--cpus-per-task` ≤ 6 each. RAM is separate: not set in
     our scripts, so the default `DefMemPerCPU=8000` MB applies (≈ 48 GB with 6 CPUs); max 500 GB per node.
     `--gpus=1` may give a MIG slice of an A100 rather than the full 80 GB GPU (check `nvidia-smi`
     in the `.out` header).
   - Code: `~/cv-project` on the cluster is a git clone of this same repo (same GitHub remote), so
     code, scripts and configs there are whatever is pushed to `main`; update with `git pull`.
     Push from the cluster asks for username `pastoridavide` + a GitHub fine-grained token as password.
     Commit only `results/` from the cluster (`git add results`, never `git add -A`).
   - Conda env `tta` from `cluster/environment.yml`. Add packages with
     `conda install -n tta -c conda-forge --freeze-installed <pkg>` (not in the cluster docs), then
     add them to `environment.yml` too. Activate with
     `module load miniconda3; eval "$(conda shell.bash hook)"; conda activate tta`.
   - Large files go outside git and are downloaded on the login node with `wget` (scp from home is
     far too slow, GitHub rejects files > 100 MB): datasets from the `koorye` HF mirror, CLIP weights
     from the URL in `clip/clip.py`.

   **Cluster state outside git** (the only part Claude cannot see from this repo). Keep it current:
   whenever the user confirms that something was done on the cluster (dataset downloaded or deleted,
   weights copied, package installed, env recreated), update this list right away without being
   asked, and mention the update in the reply. Code changes need no tracking here: they are in git.

   Dataset availability used by `docs/results_report/build_results_report.py`. Keep the keys and the
   `ready` / `partial` / `missing` status values unchanged; update status, occupied GB and note when
   the cluster changes. A blank GB value means that the size has not been measured yet.

   <!-- dataset-cluster-inventory:start -->
   | Dataset key | Status | Size GB | Note |
   |---|---|---:|---|
   | fgvc | ready | | Present as `fgvc_aircraft` |
   | caltech101 | ready | | Present as `caltech-101` |
   | stanford_cars | partial | | Images present; required `split_zhou_StanfordCars.json` absent |
   | dtd | ready | | Present |
   | eurosat | ready | | Present |
   | oxford_flowers | ready | | Present |
   | food101 | ready | | Present as `food-101` |
   | oxford_pets | ready | | Present |
   | sun397 | missing | 0 | Deleted on 2026-11-11 |
   | ucf101 | ready | | Present |
   | I | partial | | Only `classnames.txt`; no images |
   | A | ready | | Present as `imagenet-adversarial` |
   | V | partial | | Incomplete: 0/10,000 images |
   | R | ready | | Present as `imagenet-rendition` |
   | S | missing | 0 | Deleted on 2026-11-11 |
   | cifar10c | ready | 2.2 | Approximate `du -sh`: 2.2 G |
   | cifar100c | ready | 2.2 | Approximate `du -sh`: 2.2 G; extra file to inspect |
   | imagenetc | ready | | Severity 5 measured at 9.9 G (2026-11-11); severities 1 and 3 added later (gradual calibration jobs ran on this account), size not remeasured |
   <!-- dataset-cluster-inventory:end -->

   | What | Where on the cluster | Current content |
   |---|---|---|
   | Datasets | `~/cv-project/dataset/` | Live `ls` confirmed by the user on 2026-11-13: directories `caltech-101`, `dtd`, `eurosat`, `ucf101`, `oxford_pets`, `oxford_flowers`, `food-101`, `fgvc_aircraft`, `stanford_cars`, `imagenet-adversarial`, `imagenet-rendition`, `CIFAR-10-C`, `CIFAR-100-C`, `imagenet-c`, `imagenet`, `imagenetv2`; also file `stanford_cars_split.json`. The user confirmed that `stanford_cars/split_zhou_StanfordCars.json`, the path required by the TDA/DOTA loaders, is currently absent; inspect the root JSON and copy/rename it only if it has the expected CoOp `train`/`val`/`test` schema. The 11 CoOp/OOD datasets had passed test-file/count validation on 2026-11-10, before this discrepancy was observed. `sun397` and `imagenet-sketch` were deleted on 2026-11-11 to free home quota (43.5/50 GB used before; re-download from `koorye` if needed). `imagenet/` holds only `classnames.txt` (no images); `imagenetv2` is incomplete (0/10,000 images). drift-adapter (2026-11-11, `download_data.sh`): `CIFAR-10-C` (16 files, 2.2 G) and `CIFAR-100-C` (17 files, 2.2 G; one more file than expected, to check) complete; `imagenet-c` complete: 15/15 corruptions, severity 5, 9.9 G; severities 1 and 3 present too (the gradual calibration jobs of this account ran on them; not listed by the user). `~/.conda` ≈ 9.8 GB, `~/.cache` ≈ 335 MB (mostly CLIP weights). |
   | CLIP weights | `~/.cache/clip/` | `ViT-B-16.pt` (RN50 not downloaded) |
   | Conda env `tta` | `~/.conda/envs/tta` | Python 3.10.8, PyTorch 1.11.0 (CUDA 11.1 build), torchvision 0.12.0, numpy 1.26.4, + pyyaml tqdm ftfy regex scipy scikit-learn wandb gdown sortedcontainers, pyarrow 8.0.0 (2026-11-11, `conda install --freeze-installed pyarrow`; it downgraded python 3.10.22→3.10.8 and openssl 3.6→1.1.1w; `pyarrow>=15` is unsolvable next to pytorch 1.11). Anaconda `defaults` ToS accepted at creation |
   | Shell setup | `~/.bashrc` | `export LC_CTYPE=""` (Mac users, per docs) and a `conda init` block |

   - Jobs: from `~/cv-project`, `sbatch cluster/run_tda.sh` / `cluster/run_dota.sh` (4 datasets,
     1 GPU, 8 CPUs, 1 h: two of them cannot run together, 16 > 12 CPUs). Output in `results/<job>_<jobID>.out/.err`, with date, node, commit, GPU on top.
     First TDA job (749477) failed on missing `gdown` (now installed).
     `sbatch cluster/run_drift_adapter.sh [drift_adapter_runner args]` runs drift-adapter on `DATASETS`
     (default `cifar10c/cifar100c/imagenetc`, one after the other like TDA's `--datasets`; continual,
     5,000 images per domain, all methods clip/tda/tda-decay/tda-adaptive/dota/dota-decay
     in sequence on each dataset's stream; 6 CPUs, 10 h by default; each `--grid` value = one more pass
     of its method per stream seed, check the `plan:` line against `--time`; times in
     drift-adapter/README.md §6). Args after the script override
     the defaults (`--datasets cifar10c --protocol recurring --rounds 5 --methods tda,tda-adaptive
     --set retention.tda-adaptive.kappa=0.2`; DOTA: `--set dota.rho=0.01 retention.dota-decay.memory=2000`;
     streams: `--stream-seed 0,1,2` = every run once per seed in the same job (CTTA only; one value = as
     before), `--offset K`; grid: `--grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]'`, only on our
     retention keys and CTTA datasets, center = retention.yaml after `--set`, greedy coordinate descent by
     default (keys in command-line order, winner = highest mean accuracy over the seeds, ties keep the
     current value; report lines `greedy ...` with the `--set` for the test jobs), `--grid-mode oat` = one at a
     time; same pass count in both modes, `seeds × (methods + non-center values)`).
     Calibration: ImageNet-C, five stream seeds, continual + gradual (severities 1,3,5,3,1, so
     severities 1 and 3 must be on disk too), one retention parameter per method swept with
     `--grid-mode oat`, the clip/tda/dota baselines in separate jobs on the same streams; jobs split
     across the colleagues' accounts. The commands and grids are in drift-adapter/calibration_jobs.txt
     (not in calibration_plan.py), the selection is the equal mean of the two protocols' seed means
     (drift-adapter/README.md §5). ImageNet-C calibration scores stay out of final test tables.
     A run (method or grid value, per seed) that fails is
     skipped (traceback in `.err`), the others still run. Runs with `--log-path ''`:
     all output in `results/drift_adapter_<jobID>.out`. Per run: `<ds> results (<m>): {accuracy, recovery}`
     → archive/summary.csv via the local collect_results.py (with the latest `protocol: ...` line, printed again when the
     stream seed changes; the `clip` / `dota` run of the same stream as `clip_same_stream` / `dota_same_stream`); `<ds> diagnostics (<m>):
     {per_round, per_segment, acc_series, stale_cache[, retention][, trust_weight, c_fit_mean], timing}`
     and `<ds> timing: {...}` (ms per image, ratio to clip) stay in the .out only. Jobs with `run record:`
     lines (commit 3420cac on) go instead to the local run tables (docs/results_report/runs*.csv), which
     also carry those diagnostics. DOTA's log lines (timestamped) go to stdout too, no log file.
     drift-adapter on ImageNet-C needs `pyarrow` (in `environment.yml`, installed on the cluster: 8.0.0). Datasets on the cluster are downloaded by hand by the user
     (the notebook does it automatically on Colab/Kaggle; check `lquota` first).

## Running the methods

```bash
cd tda   # needs WANDB_MODE=disabled + --wandb-log, see below
WANDB_MODE=disabled python tda_runner.py --config configs --wandb-log \
    --datasets eurosat/caltech101/ucf101 --backbone ViT-B/16 --data-root <DATA>/
cd dota  # ViT-B/16 only; results go to logging, see below
mkdir -p log && python dota.py --config configs/vit --log-path ./log \
    --datasets eurosat/caltech101/ucf101 --backbone ViT-B/16 --data-root <DATA>/
cd drift-adapter  # CTTA streams or CoOp/OOD datasets; runs tda_runner / drift_tda_methods / dota .main() per method, same stream
python drift_adapter_runner.py --datasets cifar10c/cifar100c --protocol recurring --rounds 3 --n-per-domain 2000 \
    --data-root <DATA>/ --log-path ./log [--methods clip,tda,tda-adaptive --set retention.tda-adaptive.kappa=0.2] \
    [--grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]'] [--grid-mode oat] [--stream-seed 0,1,2] [--offset 0] [--acc-every 500]
```

Dataset keys: OOD `I/A/V/R/S`; Cross-Domain `caltech101 dtd eurosat fgvc food101 oxford_flowers
oxford_pets stanford_cars sun397 ucf101`. Folder layout: `tda/docs/DATASETS.md` (CoOp format).

Final metric: TDA prints `---- TDA's test accuracy: xx.xx. ----`; DOTA logs
`{'overall_fusion_accuracy': xx.xx, ...}`; drift-adapter prints `<ds> results (<m>): {accuracy, recovery}`
and appends to `<log-path>/results.jsonl` (skipped with `--log-path ''`, as in cluster jobs).
On the same GPU node and software environment results are identical to the last digit; across nodes
they differ slightly (CLIP by hundredths, TDA occasionally by a few tenths), and a different conda
environment / data copy (a colleague's account) shifted every method by about 1 pp on identical streams.
Compare methods within the same job, or on the same node and environment: the local runs.csv tells the
baseline's job and node (`<b>_job`, `<b>_same_node`).

## Known quirks of the original code

- `tda_runner.py` calls `wandb.log` unconditionally → always pass `--wandb-log` with `WANDB_MODE=disabled`.
- `dota.py` logs results only to a file via `logging.basicConfig(filename=...)`, does not create
  `--log-path`, and the call is a no-op if a library logged first (results silently lost). Fix from
  outside: configure logging (stdout + file) before running it with `runpy`, as the notebooks do.
- `requirements.txt` pins Python 3.7 / PyTorch 1.12 versions. On current Python install only:
  `ftfy regex tqdm pyyaml sortedcontainers wandb gdown` (+ preinstalled `torch`, `torchvision`).
  `gdown` is imported at module level by `datasets/utils.py` and `sortedcontainers` by `dota.py`
  (the latter is not in `requirements.txt`): both are needed even though they are barely used.
- `cls_acc` in `utils.py` does `float()` on a 1-element numpy array: fails on numpy >= 2.5
  (the cluster env has numpy 1.26, fine).
- DataLoaders ask for 8 workers: harmless warning on 4-CPU machines (Kaggle).
- `tda/` and `dota/` differ slightly in shared files: DOTA's `utils.py` adds `get_clip_logits_aug`
  and uses `num_workers=4`; DOTA's `datasets/imagenet.py` loads ImageNet val with `ImageFolder`
  instead of `torchvision.datasets.ImageNet` (no devkit needed).

## Datasets

Hugging Face user `koorye` mirrors every dataset except ImageNet in CoOp format
(`koorye/EuroSAT` → `eurosat.tar.gz`, `koorye/Caltech-101`, `koorye/UCF101`,
`koorye/Describable-Textures-Dataset`, `koorye/ImageNet-Sketch` split in parts `aa`–`ad`, ...).
Download with `huggingface_hub.hf_hub_download(repo, file, repo_type='dataset')` and extract into
one folder passed as `--data-root`. Lightest for smoke tests: EuroSAT, Caltech101, UCF101 (~350 MB).
CLIP weights download automatically to `~/.cache/clip`.

drift-adapter datasets (no registration; layout in `drift-adapter/README.md`): CIFAR-10-C and
CIFAR-100-C from Zenodo (2.9 GB each, `.npy`), ImageNet-C from the HF parquet mirror
`WNJXYK/TTA-ImageNet-C` (severities 1–5, one folder each; severity 5 for continual, also 1 and 3 for
gradual; labels in sorted-wnid order = TDA's class names), fMoW
(`fmow_v1.1/fmow.pkl` from Wild-Time + `fmow_v1.1/images/rgb_img_<id>.png` from the 53.9 GB WILDS
tar, ≈ 15 GB extracted; key `fmow`, `--n-per-domain 0` = every image of each year).

## Conventions

- Talk to the user in Italian. Code and repo docs (README, this file) are currently in English.
- Commit and push only when asked; `main` is the working branch, remote `origin`.
- drift-adapter status lives in `drift-adapter/docs/STATO.md` (Italian, local only): methods,
  file layout, risks and open decisions. Whenever a new reflection, decision or change about the
  project comes up (a decision taken, a new risk, a result that changes the picture, a method or
  file added or renamed), **ask the user whether to update STATO.md** before ending the reply, so
  it does not fall behind. Do not update it without asking.
