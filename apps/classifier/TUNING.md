# AudioSet tuning results

On the same 300 test recordings, macro-F1 increased from **46.91% to 60.38%**. The tuned classifier matched every target tag on **124 clips**, compared with 71 for the baseline. It corrected 73 previous errors and made 20 new ones at the recording level.

| Test metric | Original | Tuned | Change in points |
| --- | ---: | ---: | ---: |
| Macro-F1 | 46.91% | 60.38% | +13.47 |
| Exact match | 23.67% | 41.33% | +17.67 |
| Micro-F1 | 48.11% | 60.15% | +12.04 |
| Mean average precision | 50.22% | 67.45% | +17.23 |
| Overlap micro-F1 | 60.61% | 63.64% | +3.03 |
| Overlap exact match | 26.32% | 26.32% | +0.00 |

The model found 203 of 344 annotated tags and added 128 incorrect tags. The original model found 172 tags and added 199 incorrect tags. Macro-F1 improved across the sound set but fell short of the proposed 80% target.

Only 19 test files contained simultaneous target sounds. Overlap scores describe whole-recording tags. No timing accuracy is implied.

## Ten-class breakdown

| Class | Files | Original F1 | Tuned F1 | Change in points | Precision | Recall | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alarm | 30 | 57.7% | 71.2% | +13.5 | 72.4% | 70.0% | 79.1% |
| Bark | 32 | 60.3% | 61.8% | +1.5 | 73.9% | 53.1% | 69.0% |
| Cough | 32 | 14.0% | 50.0% | +36.0 | 65.0% | 40.6% | 53.2% |
| Explosion | 36 | 55.4% | 69.9% | +14.5 | 61.7% | 80.6% | 74.7% |
| Gunshot | 35 | 55.6% | 64.9% | +9.3 | 61.5% | 68.6% | 61.3% |
| Laughter | 56 | 46.2% | 47.5% | +1.4 | 53.3% | 42.9% | 62.9% |
| Screaming | 31 | 47.1% | 56.2% | +9.1 | 43.1% | 80.6% | 58.2% |
| Vehicle horn | 31 | 34.3% | 51.0% | +16.7 | 65.0% | 41.9% | 68.0% |
| Whispering | 30 | 61.8% | 73.0% | +11.3 | 69.7% | 76.7% | 80.7% |
| Whistling | 31 | 36.9% | 58.3% | +21.4 | 82.4% | 45.2% | 67.4% |

## Validation results

All four runs trained from scratch for 26 epochs with seed 42. The [training recipe](README.md) lists the feature inputs, learning rates, dropout, annotation handling and augmentation.

| Trial | Epoch chosen | Validation mAP |
| --- | ---: | ---: |
| log | 22 | 64.07% |
| pcen | 11 | 65.64% |
| log_fast | 22 | 65.79% |
| both | 18 | 68.52% |

| Models averaged | Validation mAP | Validation macro-F1 | Validation exact match |
| --- | ---: | ---: | ---: |
| both | 68.52% | 59.82% | 41.50% |
| both, log_fast | 69.13% | 60.43% | 46.50% |
| both, log_fast, pcen | 70.91% | 62.28% | 43.50% |
| both, log_fast, pcen, log | 70.55% | 60.67% | 42.00% |

The selected predictor averages the scores from `both`, `log_fast` and `pcen` with equal weights. Together they have 316,222 parameters. The original model had 16,946. A tag must score at least 0.25 and at least 30% of the highest score on the clip. Selection and threshold tuning used only the 200 validation clips. The saved model reproduced the validation predictions before testing.

## Interpretation

Every class improved in F1. Cough detection improved most, from 3 to 13 detections out of 32 positives. Laughter has the lowest F1, with 24 of 56 positives detected. Overlapping sounds remain difficult, with no change in exact match.

The study changed data volume, architecture, supervision and calibration together. It cannot attribute the full improvement to any one change. The validation comparisons use one training seed each. The 300 test clips are the same as the earlier benchmark. A fresh, independently reviewed sample including background-only audio is needed to assess generalization and false alarms.

[Training curves](runs/tuned/curves.png) · [Test predictions](runs/tuned/predictions.csv) · [Metrics](runs/tuned/metrics.json) · [Baseline report](RESULTS.md)
