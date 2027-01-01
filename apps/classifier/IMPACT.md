# AudioSet contribution study

Across 600 recordings, the tuned classifier improved macro-F1 from 46.8% to 60.5%. The paired gain was 13.7 percentage points (95% interval 10.3 to 17.0). It got all tags right on 238 recordings, up from 143. On the new 300-clip sample alone the gain in macro-F1 was 13.6 points.

Cough and whistling together account for about half of the macro-F1 gain. Every sound improved in the pooled comparison, although individual interventions helped some classes and hurt others.

## One change at a time

All values below are percentage-point differences on the pooled benchmark. Each row measures the change in the direction described. Positive values favor the setting on the right. Intervals are pointwise 95% paired bootstrap intervals. The last column gives Holm-adjusted p-values for macro-F1. See [methods and reproduction steps](ABLATION.md) for all 24 comparisons and their limits.

| Change tested | Δ macro-F1 | 95% interval | Δ exact match | Δ mAP | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 → 2,000 training clips, 18 epochs | +3.8 | +0.7 to +7.0 | -8.0 | +7.0 | 0.4056 |
| 1,000 clips repeated twice → 2,000 unique clips | +2.5 | -0.5 to +5.6 | -2.5 | +7.4 | 1.0000 |
| 15,514 → 105,674 parameters in the new design | +6.2 | +3.4 to +8.9 | +6.8 | +9.4 | **0.0044** |
| Whole-file tags → tags plus timed events | -0.3 | -3.6 to +2.8 | -3.7 | +7.0 | 1.0000 |
| 40 → 64 distinct frequency bands | -0.3 | -3.2 to +2.4 | +2.0 | +2.4 | 1.0000 |
| Log-mel → log-mel plus energy normalization | +1.1 | -1.7 to +4.0 | -4.3 | +3.0 | 1.0000 |
| PCEN → PCEN plus log-mel | +0.5 | -2.9 to +3.9 | -6.5 | +4.1 | 1.0000 |
| No shifts → randomly shift audio and labels | +2.3 | -0.7 to +5.2 | -10.0 | +1.8 | 1.0000 |
| No masking → hide up to five frequency bands | +1.5 | -1.5 to +4.6 | -3.0 | +0.5 | 1.0000 |
| Starting rate 0.003 → 0.005 with cosine decay | +4.1 | +1.3 to +7.0 | -1.3 | +1.7 | 0.0990 |
| 25% → 35% channel dropout | +0.0 | -2.8 to +2.8 | -9.3 | +1.8 | 1.0000 |
| Weight on timestamp errors 3 → 5 | -0.4 | -3.0 to +2.0 | +0.3 | +1.9 | 1.0000 |
| Fixed 0.005 → gradually decreasing rate | +3.0 | +0.4 to +5.7 | -7.2 | +3.5 | 0.5376 |
| 8 → 32 recordings per optimizer step | -3.0 | -5.6 to -0.5 | -3.3 | +0.8 | 0.5295 |
| Linear softmax → smooth maximum across time | -3.0 | -5.6 to -0.4 | -7.2 | +2.1 | 0.5166 |
| Short CNN chunks → one full ten-second pass | +1.6 | -1.2 to +4.2 | +1.0 | +4.1 | 1.0000 |
| Best single CNN → three, same cutoffs | +3.5 | +1.4 to +5.6 | +4.8 | +3.4 | **0.0231** |
| Add the log-mel + PCEN model to the other two | +2.1 | +0.2 to +3.9 | +2.8 | +2.3 | 0.5376 |
| Add the log-mel model to the other two | +1.8 | +0.1 to +3.6 | +2.7 | +2.1 | 0.5852 |
| Add the PCEN model to the other two | -0.9 | -2.6 to +0.7 | +0.3 | +1.5 | 1.0000 |
| Per-class tuned cutoffs → shared rule | +0.6 | -1.6 to +3.0 | +3.7 | +0.0 | 1.0000 |
| Untuned 0.50 → shared rule | +10.1 | +7.3 to +13.3 | +5.7 | +0.0 | **0.0012** |
| Minimum 0.25 → also require 30% of peak | +0.2 | +0.0 to +0.4 | +0.5 | +0.0 | 1.0000 |
| Original classifier → tuned ensemble | +13.7 | +10.3 to +17.0 | +15.8 | +21.7 | **0.0012** |

## How to use these results

- The wider CNN and averaging three models both improved the final tags. Compare the 105,674-parameter single model against the 316,222-parameter ensemble when deciding whether the extra compute is worthwhile.
- Doubling training data improved ranking. With validation-tuned thresholds, exact match fell 8.0 points. At a common 0.25 cutoff it rose 1.3 points. The sensitivity to threshold choice matters for deployment.
- Using event times improved ranking by 7.0 points while macro-F1 stayed close to unchanged. Timestamp supervision is useful for ranking candidates. It did not demonstrate better binary decisions in this comparison.
- Against an arbitrary threshold of 0.50, calibration made a large difference. The original system already used optimized per-class thresholds. Changing the calibration rule alone contributed only 0.6 points to macro-F1 on the same tuned scores.
- The effects cannot be added. They measure changes around the strongest individual trial or the deployed ensemble. One seed per variant limits conclusions about retraining variability. An unconfirmed difference is not proof of no effect.

The detailed tables in `runs/ablation/` include [all metrics](runs/ablation/performance.csv), [paired changes and intervals](runs/ablation/effects.csv), [per-sound effects](runs/ablation/class_effects.csv) and [validation-selected cutoffs](runs/ablation/cutoffs.csv). The raw CSVs use proportions. The summary tables included with the report use percentage points.
