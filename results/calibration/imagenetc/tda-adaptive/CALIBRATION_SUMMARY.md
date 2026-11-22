# ImageNet-C calibration results

TDA-adaptive delta sweep; five seeds (0–4) per value and protocol.
Values are mean +/- sample standard deviation across seeds.
Accuracy and recovery are percentages.

| Protocol | Method | Delta | Seeds | Accuracy (%) | Recovery@200 (%) | Seconds/run | ms/image |
|---|---|---:|---|---:|---:|---:|---:|
| continual | clip | - | 0,1,2,3,4 | 27.5552 +/- 0.3183 | 28.7571 +/- 1.0361 | 1691.6105 +/- 151.8779 | 22.5548 +/- 2.0250 |
| continual | tda | - | 0,1,2,3,4 | 28.4667 +/- 0.2608 | 29.5929 +/- 0.8213 | 1802.5358 +/- 65.3143 | 24.0338 +/- 0.8709 |
| continual | tda-adaptive | 0.01 | 0,1,2,3,4 | 28.2336 +/- 0.3493 | 29.1857 +/- 1.1708 | 1843.8463 +/- 54.6784 | 24.5846 +/- 0.7290 |
| continual | tda-adaptive | 0.025 | 0,1,2,3,4 | 28.2963 +/- 0.3481 | 29.2357 +/- 1.1690 | 1847.9637 +/- 67.6461 | 24.6395 +/- 0.9019 |
| continual | tda-adaptive | 0.05 | 0,1,2,3,4 | 28.4200 +/- 0.3364 | 29.2214 +/- 1.0635 | 1836.9542 +/- 38.7229 | 24.4927 +/- 0.5163 |
| continual | tda-adaptive | 0.1 | 0,1,2,3,4 | 28.4747 +/- 0.3683 | 29.3786 +/- 1.0811 | 1829.6329 +/- 73.2259 | 24.3951 +/- 0.9763 |
| continual | tda-adaptive | 0.2 | 0,1,2,3,4 | 28.4920 +/- 0.3814 | 29.3214 +/- 1.1054 | 1801.2572 +/- 86.7196 | 24.0168 +/- 1.1563 |
| gradual | tda-adaptive | 0.01 | 0,1,2,3,4 | 48.9291 +/- 0.3438 | 49.0622 +/- 0.6487 | 9090.5467 +/- 763.8729 | 24.2415 +/- 2.0370 |
| gradual | tda-adaptive | 0.025 | 0,1,2,3,4 | 49.0318 +/- 0.3377 | 49.1838 +/- 0.6466 | 9035.9610 +/- 692.9803 | 24.0959 +/- 1.8479 |
| gradual | tda-adaptive | 0.05 | 0,1,2,3,4 | 49.2214 +/- 0.3409 | 49.3743 +/- 0.7113 | 8987.8320 +/- 728.5192 | 23.9676 +/- 1.9427 |
| gradual | tda-adaptive | 0.1 | 0,1,2,3,4 | 49.2927 +/- 0.3598 | 49.4027 +/- 0.7506 | 8947.4487 +/- 705.1752 | 23.8599 +/- 1.8805 |
| gradual | tda-adaptive | 0.2 | 0,1,2,3,4 | 49.3007 +/- 0.3604 | 49.4135 +/- 0.7447 | 9135.1692 +/- 855.8053 | 24.3605 +/- 2.2821 |

## Hyperparameter selection

Selection uses the equal-weight mean of continual and gradual accuracy, after averaging the five seeds within each protocol.

| Delta | Continual accuracy (%) | Gradual accuracy (%) | Mean across protocols (%) |
|---:|---:|---:|---:|
| 0.01 | 28.23360 | 48.92912 | 38.58136 |
| 0.025 | 28.29627 | 49.03179 | 38.66403 |
| 0.05 | 28.42000 | 49.22139 | 38.82069 |
| 0.1 | 28.47467 | 49.29275 | 38.88371 |
| 0.2 | 28.49200 | 49.30069 | 38.89635 |

Selected delta: **0.2**. This is the best observed grid value; the small margin over delta=0.1 does not establish statistical significance.

## Files

- `calibration_runs.csv`: 60 completed run records: 50 adaptive and 10 continual CLIP/TDA references.
- `calibration_summary.csv`: means, sample standard deviations and counts by protocol/method/delta.
- `calibration_output/`: 14 original logs, full extracted records and previously verified CSV exports.

## Definitions and coverage

- Dataset: ImageNet-C; backbone: ViT-B/16.
- Delta grid: 0.01, 0.025, 0.05, 0.1, 0.2; fixed lam0=0.0001, kappa=0.1, momentum=0.9.
- Continual: severity 5, 15 segments, 75,000 presentations per run.
- Gradual: severities 1,3,5,3,1, 75 segments, 375,000 presentations per run.
- Both protocols use 5,000 images per segment and seeds 0–4.
- Recovery is the mean accuracy over the first 200 images after segment switches, excluding the first segment.
- Means weight seeds equally; standard deviations use ddof=1. Missing values are blank, not zero.
- Baseline differences and timing ratios require the same source job and matching stream/sample hashes.
- Only continual CLIP/TDA references are included; shared DOTA and gradual baselines are not included.
- Timing is taken from structured run records. Loader/worker settings differed across recovery jobs; runtime differences need this context.
- Job 773760 ended out of memory after completing seed 2. Only its completed seed-2 records are included.
- Job 775211 completed gradual seed 3 at delta=0.05; job 775840 completed the other four values.
- Gradual recovery jobs used zero workers. Seed 4 used the bounded loader; its startup check matched order, labels and 100 decoded images.
- The inactive gradual_steps setting in continual records does not change its severity-5 protocol.
- Full configurations and image/stream hashes are preserved in calibration_output/run_records.jsonl.
