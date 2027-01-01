# AudioSet test results

The five-layer CNN achieved **46.9% macro-F1**. It predicted every tag correctly on **71 of 300 recordings (23.7% exact match)**. It fell short of the proposed 80% macro-F1 target.

The model correctly detected 172 of 344 annotated tags, missed 172 and added 199 incorrect tags. Of the 229 recordings with an error, 72 had only extra tags, 70 had only missed tags and 87 had both. The model predicted no tags on 58 recordings.

| Test metric | Result |
| --- | ---: |
| Macro-F1, equal weight for each class | 46.91% |
| Micro-F1, pooled across all tag decisions | 48.11% |
| Mean average precision | 50.22% |
| Exact match | 23.67% |
| Micro-F1 on simultaneous sounds | 60.61% |
| Exact match on simultaneous sounds | 5 of 19 (26.32%) |

The overlap subset contains only 19 files. These scores describe whole-file tagging when sounds coincide. They do not measure event timing.

## Per-class performance

| Sound | Positive files | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alarm | 30 | 68.2% | 50.0% | 57.7% | 65.4% |
| Bark | 32 | 53.7% | 68.8% | 60.3% | 62.7% |
| Cough | 32 | 27.3% | 9.4% | 14.0% | 32.4% |
| Explosion | 36 | 48.9% | 63.9% | 55.4% | 48.7% |
| Gunshot | 35 | 54.1% | 57.1% | 55.6% | 61.1% |
| Laughter | 56 | 50.0% | 42.9% | 46.2% | 46.2% |
| Screaming | 31 | 37.0% | 64.5% | 47.1% | 42.3% |
| Vehicle horn | 31 | 30.8% | 38.7% | 34.3% | 29.2% |
| Whispering | 30 | 55.3% | 70.0% | 61.8% | 70.7% |
| Whistling | 31 | 35.3% | 38.7% | 36.9% | 43.5% |

The model detected 21 of 30 whispering recordings and only 3 of 32 cough recordings. Eight missed coughs were accompanied by an incorrect bark prediction. Nine missed whistles were accompanied by an incorrect vehicle horn prediction. These pairs are good candidates for manual review and additional training examples.

## Model selection

The experiment trained the 16,946-parameter CNN from scratch on 1,000 ten-second recordings with 108 positives per sound, counting co-occurring tags. It held out 200 validation recordings and 300 official evaluation recordings. All video IDs and decoded waveforms were distinct.

| Seed | Epochs run | Selected epoch | Validation mAP |
| --- | ---: | ---: | ---: |
| **42** | 33 | **25** | **51.70%** |
| 43 | 26 | 18 | 50.56% |
| 44 | 22 | 14 | 49.62% |

Seed 42 at epoch 25 won on validation mAP. Class cutoffs maximize validation F1. The test data were scored once after selection. Training loss continued to decline as validation performance flattened, consistent with overfitting. Keep this log-mel CNN as a compact baseline. Prioritize reviewed examples of the common errors and background-only clips before expanding the model.

## Limits

These results apply to the selected ten sounds under balanced sampling. Published strong labels were used without a separate human audit. No clip was background-only, so false alarms on recordings without any target sound are unknown. The earlier 37% score in the supplied PDF lacks a verified scoring rule and comparable split. No improvement over that result can be inferred.

See the [training instructions and data sources](README.md), [training curves](runs/curves.png), [full metrics and thresholds](runs/metrics.json) and [per-recording predictions](runs/predictions.csv).
