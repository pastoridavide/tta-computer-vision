# ImageNet-C calibration results

DOTA-decay memory sweep; five seeds (0-4) per value and protocol. Values below are mean +/- sample standard deviation across seeds. Accuracy and recovery are percentages.

| Protocol | Method | Memory | Seeds | Accuracy (%) | Recovery@200 (%) | Seconds/run | ms/image |
|---|---|---:|---|---:|---:|---:|---:|
| continual | clip | - | 0,1,2,3,4 | 26.6789 +/- 0.2903 | 27.8714 +/- 0.9717 | 458.9218 +/- 5.0488 | 6.1190 +/- 0.0673 |
| continual | dota-decay | 1000 | 0,1,2,3,4 | 25.9235 +/- 0.2056 | 27.2571 +/- 0.8621 | 1643.9858 +/- 9.5366 | 21.9198 +/- 0.1272 |
| continual | dota-decay | 2000 | 0,1,2,3,4 | 26.9869 +/- 0.2448 | 28.2000 +/- 0.9757 | 1646.2492 +/- 10.0534 | 21.9500 +/- 0.1340 |
| continual | dota-decay | 5000 | 0,1,2,3,4 | 27.8267 +/- 0.2714 | 29.2143 +/- 0.6724 | 1650.6003 +/- 7.9897 | 22.0080 +/- 0.1065 |
| continual | dota-decay | 10000 | 0,1,2,3,4 | 28.0525 +/- 0.2994 | 29.2643 +/- 0.5656 | 1644.7691 +/- 8.6449 | 21.9303 +/- 0.1153 |
| continual | dota-decay | 20000 | 0,1,2,3,4 | 28.0147 +/- 0.2845 | 29.2714 +/- 0.5343 | 1644.3415 +/- 7.6429 | 21.9246 +/- 0.1019 |
| continual | tda | - | 0,1,2,3,4 | 27.5659 +/- 0.2607 | 28.7571 +/- 0.6783 | 1122.7757 +/- 33.2249 | 14.9703 +/- 0.4430 |
| gradual | dota-decay | 1000 | 0,1,2,3,4 | 45.0383 +/- 0.2864 | 46.3797 +/- 0.5565 | 8472.6432 +/- 175.6386 | 22.5937 +/- 0.4684 |
| gradual | dota-decay | 2000 | 0,1,2,3,4 | 47.7797 +/- 0.3143 | 48.7851 +/- 0.6618 | 8423.3138 +/- 174.4623 | 22.4622 +/- 0.4652 |
| gradual | dota-decay | 5000 | 0,1,2,3,4 | 49.7942 +/- 0.3666 | 50.1784 +/- 0.6707 | 8436.4444 +/- 143.9933 | 22.4972 +/- 0.3840 |
| gradual | dota-decay | 10000 | 0,1,2,3,4 | 50.4663 +/- 0.3934 | 50.7257 +/- 0.6910 | 8396.0189 +/- 91.8546 | 22.3894 +/- 0.2449 |
| gradual | dota-decay | 20000 | 0,1,2,3,4 | 50.7677 +/- 0.4057 | 50.8676 +/- 0.7038 | 8404.3097 +/- 154.5176 | 22.4115 +/- 0.4120 |

## Files

- `calibration_runs.csv`: one row per completed run, including provenance, parameters, metrics, diagnostics, configuration and timing.
- `calibration_summary.csv`: means, sample standard deviations and available counts for each scalar metric, grouped by protocol/method/memory.
- `calibration_results.json`: complete extracted records, final diagnostics, segment/window/round tables, job status and terminal summary text.
- `calibration_segments.csv` and `calibration_accuracy_windows.csv`: full segment and accuracy-window tables, one observation per row.
- `../outputs/calibration_C/calibration_results.xlsx`: filterable workbook with summaries, run details, segment/round tables, job status and definitions. The 24,000 accuracy windows are in the CSV and JSON exports.

## Definitions and coverage

- Only jobs with --grid are included. Historical evaluation logs and summary.csv are unchanged.
- All completed runs use ImageNet-C, ViT-B/16. DOTA-decay memory is the swept hyperparameter.
- Accuracy and recovery use percentage points (0 to 100). Recovery is mean accuracy over the first 200 images after each segment switch, excluding the first segment.
- Summary means weight the five seeds equally. Standard deviations use the sample definition (ddof=1), not standard errors or confidence intervals.
- Blank/null metrics were not reported or have no matching reference; they are not zeros.
- Timing covers the text classifier and inference loop, excluding CLIP loading and stream building. Seconds are per run, ms_per_image uses all presentations.
- timing_vs_clip is the run duration divided by CLIP duration on the identical stream in the same job. Accuracy deltas also require same-job, identical-stream references.
- Only continual CLIP/TDA references occur in these logs. No DOTA baseline or gradual CLIP/TDA references are present.
- Gradual uses severities 1,3,5,3,1 (75 segments); continual uses severity 5 (15 segments). Both use 5000 images per segment and seeds 0-4.
- gradual_steps_setting=9 in continual records is an inactive setting. The actual severity_sequence is authoritative.
- Segment and accuracy-window values come from full-precision final diagnostics. Printed segment accuracies are retained separately for comparison.
- recent_fusion_accuracy is the final recent-window DOTA metric. overall_fusion_accuracy duplicates the final accuracy for DOTA runs.
- stale_cache_fraction is a fraction (0 to 1). trust_weight and c_fit_mean retain the runner's units.
- Source filenames and one-based line numbers point to each structured run record. Full configurations, stream settings and hashes are preserved.
- Failed attempts 775675-775678 produced no calibration metrics and appear only in Jobs.

Regenerate CSV/JSON/Markdown: `python calibration_C/build_summary.py`.
