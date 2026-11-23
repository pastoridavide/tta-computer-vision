# ImageNet evaluation — block B

ImageNet ILSVRC-2012 validation: 50,000 images, 1,000 classes.
Backbone: ViT-B/16. One pass per method; no grid or repeated stream seeds.
Code commit: ad0cea319b743f6ef69fffa605761aed27c9c68d.

| Method | Accuracy (%) | Source job | Workers |
|---|---:|---:|---:|
| clip | 68.816 | 785100 | 8 |
| tda | 69.604 | 787097 | 0 |
| tda-decay | 69.062 | 785100 | 8 |
| tda-adaptive | 69.062 | 787097 | 0 |
| dota | 70.692 | 785101 | 8 |
| dota-decay | 70.600 | 785101 | 8 |

## Frozen settings

- TDA-decay: lam0=0.0001.
- TDA-adaptive: lam0=0.0001, kappa=0.1, delta=0.2, momentum=0.9.
- DOTA-decay: memory=20000.
- TDA-family cache: 3 positive and 2 negative slots per class.

## Execution and recovery

- Job 785100 completed CLIP, TDA and TDA-decay, then ran out of host RAM during adaptive.
- Job 785101 completed DOTA and DOTA-decay.
- Job 787097 completed adaptive and repeated TDA with zero workers, in separate Python processes.
- The selected TDA result comes from recovery job 787097.
- Original TDA accuracy was also 69.604%; both results are retained in the original logs.
- Worker count and process isolation changed together; the exact OOM cause has not been isolated.
- The repository ImageNet I loader uses standard CLIP preprocessing, not the 64-view AugMix path used for A/V/R/S.
- Recovery is not applicable: this evaluation has no domain switches. Blank recovery values are not zeros.
- OOD manifest hashes describe dataset indices and do not certify the actual shuffled traversal order.

## Files

- evaluation_runs.csv: six selected final results and provenance.
- run_records.jsonl: full structured records for those six results.
- Original .out/.err logs: results/test/benchmark_dataset/I/drift_adapter_785100.*, 785101.*, 787097.*.
- The incomplete adaptive attempt is excluded; the repeated TDA run is not counted twice.
