# ImageNet-C calibration results

TDA-decay lam0 sweep; five seeds (0–4) per value and protocol.
Values are mean +/- sample standard deviation across seeds.
Accuracy and recovery are percentages.

| Protocol | Method | Lam0 | Seeds | Accuracy (%) | Recovery@200 (%) | Seconds/run | ms/image |
|---|---|---:|---|---:|---:|---:|---:|
| continual | tda-decay | 0.0001 | 0,1,2,3,4 | 27.6189 +/- 0.3370 | 28.4429 +/- 1.0229 | 1192.5146 +/- 26.1926 | 15.9002 +/- 0.3492 |
| continual | tda-decay | 0.0003 | 0,1,2,3,4 | 27.5288 +/- 0.2829 | 28.3500 +/- 0.9345 | 1168.1794 +/- 25.8600 | 15.5757 +/- 0.3448 |
| continual | tda-decay | 0.001 | 0,1,2,3,4 | 27.4096 +/- 0.2941 | 28.2714 +/- 0.9592 | 1186.0002 +/- 25.4105 | 15.8133 +/- 0.3388 |
| continual | tda-decay | 0.003 | 0,1,2,3,4 | 27.3965 +/- 0.2855 | 28.2500 +/- 0.9965 | 1178.1551 +/- 11.5067 | 15.7087 +/- 0.1534 |
| continual | tda-decay | 0.01 | 0,1,2,3,4 | 27.3891 +/- 0.2792 | 28.2143 +/- 1.0186 | 1178.7213 +/- 25.8815 | 15.7163 +/- 0.3451 |
| gradual | clip | - | 4 | 47.1653 | 46.9595 | 2849.1776 | 7.5978 |
| gradual | tda | - | 4 | 47.8811 | 47.0270 | 6543.8894 | 17.4504 |
| gradual | tda-decay | 0.0001 | 0,1,2,3,4 | 48.6398 +/- 0.3276 | 48.7392 +/- 0.7008 | 7323.5329 +/- 471.9421 | 19.5294 +/- 1.2585 |
| gradual | tda-decay | 0.0003 | 0,1,2,3,4 | 48.3483 +/- 0.3308 | 48.5189 +/- 0.6938 | 7070.8971 +/- 131.9291 | 18.8557 +/- 0.3518 |
| gradual | tda-decay | 0.001 | 0,1,2,3,4 | 48.2549 +/- 0.3280 | 48.4095 +/- 0.6740 | 7030.7639 +/- 175.8917 | 18.7487 +/- 0.4690 |
| gradual | tda-decay | 0.003 | 0,1,2,3,4 | 48.2448 +/- 0.3261 | 48.3676 +/- 0.6651 | 7097.8682 +/- 176.5463 | 18.9276 +/- 0.4708 |
| gradual | tda-decay | 0.01 | 0,1,2,3,4 | 48.2449 +/- 0.3290 | 48.3473 +/- 0.6712 | 7012.6989 +/- 156.6409 | 18.7005 +/- 0.4177 |

## Hyperparameter selection

Five seeds are averaged within each protocol; the two protocol means receive equal weight.

| Lam0 | Continual accuracy (%) | Gradual accuracy (%) | Mean across protocols (%) |
|---:|---:|---:|---:|
| 0.0001 | 27.61893 | 48.63984 | 38.12939 |
| 0.0003 | 27.52880 | 48.34832 | 37.93856 |
| 0.001 | 27.40960 | 48.25493 | 37.83227 |
| 0.003 | 27.39653 | 48.24480 | 37.82067 |
| 0.01 | 27.38907 | 48.24491 | 37.81699 |

Best observed grid value: **lam0=0.0001**.

## Files

- `calibration_runs.csv`: 50 TDA-decay runs and two gradual seed-4 CLIP/TDA references.
- `calibration_summary.csv`: means, sample standard deviations and available counts.
- `calibration_output/`: eight original logs and extracted structured records.

## Definitions and coverage

- ImageNet-C, ViT-B/16, 5,000 images per segment, seeds 0–4.
- Continual: severity 5; 75,000 presentations per run.
- Gradual: severities 1,3,5,3,1; 375,000 presentations per run.
- Recovery uses the first 200 images after each segment switch, excluding the first segment.
- Standard deviations use ddof=1. A single reference run has no standard deviation.
- Missing values are blank, not zero.
- All 50 expected calibration combinations are present without duplicates.
- Sample and stream hashes match the corresponding TDA-adaptive protocol/seed.
- Baseline differences and timing ratios use same-job, identical-stream references.
- Embedded CLIP/TDA references cover only gradual seed 4.
- Shared baseline jobs 774724, 775525 and 778899 are kept separately.
- Full configurations, timing, hashes and record line numbers are preserved.
- The gradual_steps setting in continual records is inactive; severity 5 is authoritative.
