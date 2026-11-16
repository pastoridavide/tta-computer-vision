# Separate gradual CIFAR-C trial

`gradual_cifar_runner.py` is a copy of the general runner, specialized for this
experiment. The original runners, `configs/retention.yaml`, and result collector
are unchanged. The copy reuses the existing TDA methods and stream loader; it is
not an independent copy of the whole adaptation implementation.

## Run in Colab

Open `notebooks/gradual_cifar_colab.ipynb` in Colab and select the L4 GPU runtime.
This is a dedicated notebook; the existing test notebooks and their generator
are unchanged. Push the experiment files to GitHub, then run its cells in order.
The setup cell asks for your GitHub token using a hidden input each time it runs;
use a token with read access to this repository's contents. No Colab Secret is
required. The token is not saved in the notebook or Git remote URL.
The notebook loads the files directly from the cloned branch by default. To use
unpublished local files instead, enable `UPLOAD_LOCAL_CODE` and upload
`notebooks/gradual_cifar_sources.zip` when requested. The ZIP contains the local
runner, retention YAML and CPU checks.

The pilot runs by default. After it succeeds, enable `RUN_FULL_EXPERIMENT` in
the settings cell, rerun that cell, then run the full-trial cell. Results are
separate for each launch. The final cell displays summaries and downloads a ZIP;
`SAVE_TO_DRIVE` optionally preserves outputs directly in Google Drive.

The source ZIP is a snapshot of the three files at creation time. If you edit
them later, rebuild the archive (PowerShell, from the repository root):

```powershell
Compress-Archive -LiteralPath 'drift-adapter/gradual_cifar_runner.py','drift-adapter/configs/gradual_retention.yaml','drift-adapter/test_gradual_cifar.py' -DestinationPath 'notebooks/gradual_cifar_sources.zip' -Force
```

Alternatively, push those files to GitHub and disable `UPLOAD_LOCAL_CODE` in
the notebook. The notebook records the base commit and source hashes for each run.

## Run on the cluster (expanded TDA + DOTA experiment)

`cluster/run_gradual_cifar_hpc.sh` is the HPC counterpart of the dedicated Colab
notebook: it uses the pre-existing cluster datasets, activates the `tta` conda
environment, checks the code, then runs the experiment through Slurm. There is no
Google Drive mount, notebook kernel, dataset download or GitHub token prompt in
the job. The source files must already be present on the cluster.

From the repository root (`~/cv-project` on the configured cluster):

```bash
# Short pilot: all seven methods, one corruption, 1,800 images per method.
sbatch cluster/run_gradual_cifar_hpc.sh --datasets cifar10c --corruptions gaussian_noise --n-per-domain 200

# Main trial: both datasets, all 15 corruptions, seven methods, stream seed 0.
sbatch cluster/run_gradual_cifar_hpc.sh

# Optional DOTA-only study, with the frozen CLIP reference on the same stream.
sbatch cluster/run_gradual_cifar_hpc.sh --methods clip,dota,dota-decay

# Independent stream realizations, after the pilot/main configuration is checked.
sbatch cluster/run_gradual_cifar_hpc.sh --stream-seed 1
sbatch cluster/run_gradual_cifar_hpc.sh --stream-seed 2
```

No jobs are submitted automatically. CUDA, the existing `tta` environment, cached CLIP weights, and
`dataset/CIFAR-10-C` and `dataset/CIFAR-100-C` are required. The job reserves one
GPU, six CPUs and 20 hours (within the one-day limit recorded in the project
notes); the complete seven-method runtime has not yet been measured. A submitted
Slurm job continues if your SSH/Wi-Fi connection closes.

The existing `cluster/run_gradual_cifar.sh` remains the five-method launcher with
a 10-hour time request. Both shell files call the same Python runner. The new HPC
preset explicitly selects the extra methods and a different output parent, so
the earlier launcher and Colab settings remain available.

For CPU regression checks in the activated `tta` environment:

```bash
python drift-adapter/test_gradual_cifar.py
```

The new Slurm script runs these checks automatically before inference. They test
shared-stream routing, DOTA's configuration and constructor restoration, and
discounted Gaussian fitting while preserving the original fusion trust counts.

## Fixed experiment

- Frozen CLIP ViT-B/16; existing CIFAR-C class names, prompts and TDA settings.
- Severity path per corruption: 1,2,3,4,5,4,3,2,1; one round.
- 2,000 images per block: 135 blocks, 270,000 images per dataset and method.
- HPC selects seven methods sharing the exact stream in one process/on one node.
- The Colab notebook and the direct Python CLI still default to the original five.
- `clip`: no adaptation; `tda`: original entropy retention.
- `decay`: original fixed rate 0.001.
- `decay-slow`: fixed rate equal to adaptive's base rate (normally 0.0001).
- `adaptive`: original base 0.0001, kappa 0.1, delta 0.05, momentum 0.9.
- `dota`: the original DOTA implementation with cumulative class Gaussians.
- `dota-decay`: existing `DotaDecay` subclass, with fit memory 5,000 images and
  DOTA's original cumulative counts for the fusion trust ramp.

Both DOTA methods use the same CIFAR DOTA configuration as the earlier
drift-adapter runs. They keep memory across severity changes and use the same
stream as TDA. No oracle resets or extra training are added. Default HPC inference
totals 3.78 million predictions: 7 methods x 2 datasets x 270,000 images.

The matched slow baseline isolates adding the drift term. The faster fixed
baseline checks whether adaptive beats the existing fixed policy. Neither
comparison replaces separate development tuning of a competitive fixed rate.
Settings are in `configs/gradual_retention.yaml`; overrides use `--set` as in the
general runner. The matched control follows `retention.adaptive.lam0` automatically.

## Separate outputs

The new Slurm job writes `results/gradual_cifar_hpc_<jobID>.out` and `.err`.
Each Python invocation creates a unique directory under
`results/gradual_cifar_hpc/` and prints its path. The earlier launcher still uses
`results/gradual_cifar/`. Each run contains:

- `run.log`: full Python stdout, configuration and diagnostics.
- `results.jsonl`: one complete record per dataset/method, including stream
  settings, effective configuration, segment metadata and all metrics.
- `summary.csv`: overall, severity-5, ascending and descending accuracy, plus
  DOTA's final trust weight and the discounted mean fit count for `dota-decay`.
- `segments.csv`: per-corruption/severity/phase accuracy and retention statistics.

These CSVs are written directly by this runner. `cluster/collect_results.py`
does not collect the new job prefix into the historical `results/summary.csv`.
Save the Slurm log with the structured results for the node and commit metadata.
Results are saved after each complete method/dataset run. Logs include progress
within a method; model/cache state is not checkpointed for resuming mid-method.

Retention statistics read state before each update without modifying it. They
summarize discrepancy and the rate used by the lazy class clock, averaged over
class update events, not elapsed time. Positive and negative caches are separate;
negative-cache updates are entropy gated. Non-adaptive discrepancy cells are
empty. Rows for CLIP/TDA have no retention-rate observations.
The DOTA family has no TDA cache, so TDA cache diagnostics are also empty there;
Gaussian memory is reported through its config, trust weight and discounted count.

## Interpretation

Compare methods within each stream, then summarize paired differences across
seeds. Use severity-5 accuracy separately from the easier whole-stream average.
Ascending/descending averages include severities 1-4; severity 5 is the peak.
Segment data preserve each ascending/descending visit separately.

This retains the existing discrete gradual protocol. The same underlying image
indices are reused across blocks, and repeated severities replay the same
corrupted images in a new order. Seeds need not select disjoint image sets.
Use disjoint underlying images if a separate development split is introduced.
`stale_cache` measures domain provenance, not harmfulness; `recovery` is secondary.
All retention values are initial, untuned settings; one run is exploratory.
