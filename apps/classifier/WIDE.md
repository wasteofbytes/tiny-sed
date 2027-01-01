# Wider CNNs on 3,500 AudioSet clips

The five-CNN ensemble raised **macro-F1 from 60.52% to 65.86%** across the same 600 recordings. It corrected 60 earlier errors and introduced 17 new ones at the recording level. All ten sounds improved. Bark gained the most at 10.74 points. Vehicle horn remained the hardest to detect at 52.0% F1.

Macro-F1 gives each sound equal weight. Exact match requires every target tag on a recording to be correct. The separate 100-clip check also showed gains on both measures.

## Test results

| Test set and model | Macro-F1 | Exact match | Correct clips | Micro-F1 | mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined · earlier | 60.52% | 39.67% | 238 / 600 | 60.45% | 69.12% |
| Combined · new | 65.86% | 46.83% | 281 / 600 | 65.50% | 72.43% |
| Original split · earlier | 60.38% | 41.33% | 124 / 300 | 60.15% | 67.45% |
| Original split · new | 65.12% | 48.00% | 144 / 300 | 64.77% | 71.12% |
| Audit split · earlier | 60.26% | 38.00% | 114 / 300 | 60.76% | 71.14% |
| Audit split · new | 66.33% | 45.67% | 137 / 300 | 66.26% | 73.90% |
| Unused check · earlier | 58.52% | 36.00% | 36 / 100 | 57.64% | 66.27% |
| Unused check · new | 63.39% | 47.00% | 47 / 100 | 61.88% | 70.46% |

The combined set contains the original and audit splits. The separate check uses 100 previously unused clips, ten primary examples per sound. I kept all co-occurring labels. No test recordings entered training, checkpoint selection or threshold tuning. The earlier analysis did inform the design of this experiment.

### Paired changes in percentage points

| Test set | Δ macro-F1 | 95% interval | Δ exact | 95% interval | Δ mAP | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | +5.34 | +3.58 to +7.16 | +7.17 | +4.50 to +9.83 | +3.31 | +2.30 to +4.20 |
| Unused check | +4.87 | +0.74 to +9.33 | +11.00 | +5.00 to +18.00 | +4.19 | +1.92 to +6.35 |

The intervals use paired resampling by recording, stratified by primary sound and evaluation split. Macro-F1 and exact match use 20,000 draws. Mean average precision (mAP) uses 5,000. These intervals describe sampling uncertainty for two frozen models. They exclude training variation and the effect of repeatedly using the earlier benchmark. The check set is small.

## Validation results

All seven runs used the same 200 validation clips, log-mel and PCEN inputs, 35% channel dropout, AdamW and seed 42. The first six rows used cropped training followed by full-clip training. The final row repeated the earlier dual-channel recipe with more clips.

| Trial | Files | Width | Initial rate | Temporal pooling | Best epoch | mAP | Macro-F1 | Exact match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slow` | 3500 | 32 | 0.0015 | linear | 17 | 70.59% | 62.44% | 48.00% |
| `medium` | 3500 | 32 | 0.003 | linear | 18 | 70.32% | 64.18% | 50.50% |
| `fast` | 3500 | 32 | 0.005 | linear | 17 | 69.78% | 64.35% | 48.50% |
| `smooth` | 3500 | 32 | 0.003 | smooth | 18 | 69.40% | 61.36% | 44.00% |
| `width16` | 3500 | 16 | 0.003 | linear | 18 | 68.17% | 60.70% | 46.00% |
| `original_data` | 2000 | 32 | 0.003 | linear | 15 | 65.88% | 57.90% | 41.00% |
| `full` | 3500 | 16 | 0.005 | smooth | 15 | 70.55% | 61.18% | 43.50% |

### Matched changes on validation, in points

| Change | Δ mAP | Δ macro-F1 | Δ exact match |
| --- | ---: | ---: | ---: |
| 2,000 → 3,500 clips with the earlier recipe | +2.03 | +1.36 | +2.00 |
| 2,000 → 3,500 clips at width 32 | +4.45 | +6.28 | +9.50 |
| Width 16 → 32 at rate 0.003 | +2.15 | +3.48 | +4.50 |
| Rate 0.003 → 0.0015 at width 32 | +0.27 | -1.74 | -2.50 |
| Rate 0.003 → 0.005 at width 32 | -0.54 | +0.18 | -2.00 |
| Linear pooling → smooth maximum | -0.93 | -2.81 | -6.50 |
| Best new single CNN → selected average | +2.45 | +1.86 | -1.00 |
| Earlier ensemble → selected average | +2.13 | +2.02 | +3.50 |

The largest matched improvement in validation macro-F1 came from adding training clips at width 32. Doubling the width also helped. The learning rate that ranked clips best (0.0015) differed from the one with the highest single-model F1 (0.005), so the table compares the selected average to the highest-mAP single CNN.

These differences include checkpoint selection and retuned cutoffs. The data comparisons hold the epoch budget fixed within each recipe, so more data also means more optimizer steps. The changes are exploratory and cannot be added.

### Model selection

The winner kept the three earlier CNNs (`both`, `log_fast` and `pcen`) and added `slow` and `full`. The selected average reached 73.05% validation mAP and 64.30% validation macro-F1. The tag rule requires a score of at least 0.25 and at least 50% of that recording’s highest score.

The parameter count rose from 316,222 to 839,058. Median inference time on this ARM CPU rose from 9.3 to 16.4 ms per ten-second clip. I timed the 200 validation clips individually on one CPU thread after five warmup clips per model, alternating model order. The timing includes feature extraction and excludes loading the model and reading the file.

I kept each trial’s highest validation mAP epoch. I ranked the seven new checkpoints by mAP and compared averaging the top one through seven, both on their own and together with the prior three CNNs. The previous ensemble alone was also eligible. The highest validation mAP won. Within each group, all CNNs contribute equally. For a fixed group, the two shared cutoffs maximize validation macro-F1, breaking ties on exact match. An exploratory check with shifted inputs on interim models lowered validation mAP, so inference still uses one full pass per CNN.

## Training details

- The [additional 1,500 clips](wide_train.csv) bring the training set to 3,500 clips. Each sound has 381 positive recordings, counting 310 two-label clips toward both sounds. All 4,400 recordings passed cross-split video and waveform checks.
- Width 16 uses 16, 32, 64, 96 and 128 filters. Width 32 doubles all five counts. Dual-input networks grow from 105,674 to 417,162 parameters. Linear pooling computes `sum(p²) / sum(p)` per class over time. Smooth pooling uses a log-sum-exp on frame logits.
- The six shorter runs used batches of 16, a frame loss weight of 3 and cosine decay toward 0.00015 over 18 epochs. For 16 epochs, each clip supplied a 2.584-second segment, sampled around an active time bin with probability 0.75 or uniformly otherwise. Targets came from all annotated events in the sampled segment. The last two epochs used whole clips. All checkpoints were scored on full clips.
- The `full` control used batches of 32, frame loss weight 5 and 26 epochs of full clips. All runs used frequency masking and circular shifts on whole clips. [Commands and data sources](README.md) give the reproduction steps.

## Per-class results on the 600-clip benchmark

| Sound | Positives | Earlier F1 | New F1 | Δ points | Precision | Recall | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alarm | 60 | 64.4% | 68.4% | +3.97 | 70.2% | 66.7% | 74.7% |
| Bark | 62 | 58.8% | 69.6% | +10.74 | 75.5% | 64.5% | 73.1% |
| Cough | 65 | 56.4% | 60.6% | +4.19 | 75.0% | 50.8% | 65.9% |
| Explosion | 66 | 65.9% | 69.3% | +3.48 | 61.9% | 78.8% | 75.4% |
| Gunshot | 69 | 61.4% | 67.1% | +5.66 | 60.5% | 75.4% | 67.3% |
| Laughter | 121 | 55.4% | 58.0% | +2.59 | 77.8% | 46.3% | 72.0% |
| Screaming | 62 | 55.2% | 60.6% | +5.40 | 50.5% | 75.8% | 66.4% |
| Vehicle horn | 62 | 45.4% | 52.0% | +6.64 | 68.4% | 41.9% | 65.2% |
| Whispering | 61 | 71.9% | 75.6% | +3.76 | 77.6% | 73.8% | 82.5% |
| Whistling | 62 | 70.4% | 77.4% | +6.99 | 93.2% | 66.1% | 81.9% |

On 36 clips with simultaneous target sounds, micro-F1 changed from 64.0% to 67.2%. Labels describe whole recordings. Every evaluation file contains a target sound, so these results do not estimate false alarms on background-only recordings.

See the [training curves](runs/wide/curves.png), [validation candidates and paired results](runs/wide/metrics.json), [600 predictions](runs/wide/predictions.csv) and [separate check](runs/wide/check/metrics.json).
