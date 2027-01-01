# Scaling the five-CNN ensemble to 11,071 training clips

The retrained model reached **69.51% macro-F1** across 600 benchmark clips, compared with **65.86%** for the previous model. It corrected 60 earlier errors and introduced 35 new ones, for a net gain of 25 correctly tagged recordings. Exact match requires every target tag on a recording to be correct. Macro-F1 gives each sound equal weight.

Eight sounds improved. Laughter and vehicle horn accounted for about 59% of the net macro-F1 gain. Gunshot and explosion F1 fell slightly.

**The retrained model is the new default.** The promotion rule requires higher macro-F1 and at least the previous exact match on the 600 clips, plus at least the previous macro-F1 on the separate 100 clips. Both checkpoints are included. See [running the classifier](README.md) for commands.

## Same recordings, same architecture

| Test set and model | Macro-F1 | All tags correct | Exact match | Micro-F1 | mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined · earlier | 65.86% | 281 / 600 | 46.83% | 65.50% | 72.43% |
| Combined · retrained | 69.51% | 306 / 600 | 51.00% | 69.26% | 77.73% |
| Original split · earlier | 65.12% | 144 / 300 | 48.00% | 64.77% | 71.12% |
| Original split · retrained | 69.16% | 149 / 300 | 49.67% | 68.79% | 76.81% |
| Audit split · earlier | 66.33% | 137 / 300 | 45.67% | 66.26% | 73.90% |
| Audit split · retrained | 69.69% | 157 / 300 | 52.33% | 69.73% | 79.28% |
| Separate check · earlier | 63.39% | 47 / 100 | 47.00% | 61.88% | 70.46% |
| Separate check · retrained | 70.61% | 54 / 100 | 54.00% | 69.57% | 77.43% |

The combined benchmark pools the original and audit splits. The separate check uses 100 other recordings. All were used in the prior experiment. Checkpoint and threshold selection used only the unchanged 200 validation clips.

### Paired changes in percentage points

| Test set | Δ macro-F1 | 95% interval | Δ exact | 95% interval | Δ mAP | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Benchmark | +3.65 | +1.70 to +5.76 | +4.17 | +1.17 to +7.33 | +5.30 | +3.73 to +6.60 |
| Separate check | +7.22 | +2.03 to +13.31 | +7.00 | +0.00 to +15.00 | +6.97 | +3.09 to +10.25 |

Paired bootstrap intervals resample recordings within each split and primary sound. Macro-F1 and exact match use 20,000 draws. Mean average precision (mAP) uses 5,000. The intervals cover sampling variation for these frozen models. They exclude training variation and the effect of repeatedly using the same benchmark.

## Which sounds changed?

| Sound | Test positives | Previous F1 | Retrained F1 | Δ points | Precision | Recall | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Laughter | 121 | 58.0% | 69.6% | +11.57 | 67.4% | 71.9% | 78.1% |
| Vehicle horn | 62 | 52.0% | 62.1% | +10.12 | 58.6% | 66.1% | 68.5% |
| Whispering | 61 | 75.6% | 81.3% | +5.67 | 80.6% | 82.0% | 86.8% |
| Whistling | 62 | 77.4% | 80.3% | +2.97 | 81.7% | 79.0% | 86.2% |
| Alarm | 60 | 68.4% | 70.5% | +2.13 | 62.0% | 81.7% | 78.2% |
| Cough | 65 | 60.6% | 62.6% | +2.06 | 72.0% | 55.4% | 74.8% |
| Screaming | 62 | 60.6% | 62.6% | +1.94 | 54.1% | 74.2% | 73.0% |
| Bark | 62 | 69.6% | 71.0% | +1.40 | 71.0% | 71.0% | 80.8% |
| Explosion | 66 | 69.3% | 69.1% | -0.20 | 58.3% | 84.8% | 78.4% |
| Gunshot | 69 | 67.1% | 65.9% | -1.17 | 53.6% | 85.5% | 72.6% |

On 36 benchmark recordings with simultaneous sounds, micro-F1 changed from 67.21% to 69.84%. This measures whole-clip tagging. All evaluation clips contain at least one target, leaving background-only false alarms unmeasured.

## What changed in training

The [expanded manifest](scale_train.csv) keeps the original 3,500 training files and adds 7,571. Of 7,583 additional candidates, [12 were excluded](runs/scale/excluded.csv) for duplicate waveforms (10), silence (1) or duration below 9.5 seconds (1). All retained clips have unique video IDs and waveforms across splits. The earlier label filters still apply.

Each recording counts for every positive tag. For sampling, it belongs to its rarest positive label. The smaller groups cycle more frequently. Each epoch takes 426 clips per group with no repeated clip, for 4,260 draws. All five training runs covered the entire pool by epoch 11.

| Class | Positive recordings | Assigned to sampling group | Draws per epoch |
| --- | ---: | ---: | ---: |
| Alarm | 576 | 568 | 426 |
| Bark | 1351 | 1296 | 426 |
| Cough | 735 | 719 | 426 |
| Explosion | 513 | 506 | 426 |
| Gunshot | 868 | 799 | 426 |
| Laughter | 5219 | 4554 | 426 |
| Screaming | 426 | 426 | 426 |
| Vehicle horn | 866 | 830 | 426 |
| Whispering | 627 | 624 | 426 |
| Whistling | 778 | 749 | 426 |

The network still has 839,058 parameters and five equally weighted CNNs. Each member kept its earlier feature inputs, augmentation, optimizer, learning rate, time pooling and epoch budget. The two dual-input width-16 CNNs now train on the same data, so one uses seed 43 for diversity. The previous members trained on either 2,000 or 3,500 clips. Changing sampling, optimizer steps and one seed limits attribution to data volume alone.

### Selected checkpoints

| Member | Seed | Best epoch | Clips seen by that epoch | Previous validation mAP | New validation mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| both | 42 | 24 | 11071 | 68.52% | 72.21% |
| log_fast | 42 | 20 | 11071 | 65.79% | 68.74% |
| pcen | 42 | 24 | 11071 | 65.64% | 69.17% |
| slow | 42 | 16 | 11071 | 70.59% | 71.10% |
| full | 43 | 23 | 11071 | 70.55% | 72.03% |

The combined validation mAP was 73.52%. After selecting each member's highest-mAP epoch, I tuned a shared score floor of 0.15 and a relative floor of 50% of each recording's top score. Both conditions must hold. The previous model used 0.25 and 50%.

### Sensitivity to the decision thresholds

The following check applies the earlier rule to the saved new scores. It has no role in model selection.

| Set | Previous F1 | Retrained F1, old rule | Retrained F1, new rule | Retrained exact, old rule | Retrained exact, new rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Benchmark | 65.86% | 70.24% | 69.51% | 52.17% | 51.00% |
| Separate check | 63.39% | 71.57% | 70.61% | 53.00% | 54.00% |

With the earlier thresholds held fixed, retraining improved benchmark macro-F1 by 4.38 points. Changing the minimum score from 0.25 to 0.15 reduced that gain by 0.73 points. The deployed model keeps the validation-selected 0.15 rule to avoid choosing a cutoff using test results.

See [training curves](runs/scale/curves.png), [all metrics](runs/scale/metrics.json), [600 predictions](runs/scale/predictions.csv) and [the 100-clip check](runs/scale/check/metrics.json).
