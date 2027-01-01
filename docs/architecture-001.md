# Architecture 001 · Five-CNN AudioSet classifier

The classifier assigns zero or more of ten sound tags to a ten-second recording. Five independently trained convolutional neural networks (CNNs) share one feature extractor. Each produces ten scores, and the ensemble gives each CNN equal weight. The promoted model has **839,058 trainable parameters**.

This document describes `apps/classifier/runs/scale/promoted.pt`, trained on **11,071 recordings**. The [previous ensemble](../apps/classifier/WIDE.md) used the same architecture. The current checkpoint has new weights and a lower minimum score for accepting a tag.

## Inference

```text
16 kHz mono waveform                     [B, 160000]
        │
        ▼
64-band mel magnitude                    [B, 64, 496]
        │
        ▼
Standardized log-mel and PCEN            [B, 2, 496, 64]
        │
        ├── both      · both channels ──┐
        ├── log_fast  · log-mel only ───┤
        ├── pcen      · PCEN only ──────┤  Each CNN produces [B, 31, 10] logits
        ├── slow      · both channels ──┤  and pools over time to [B, 10] scores
        └── full      · both channels ──┘
                                        │
                                        ▼
                          Mean of five score vectors
                                        │
                                        ▼
                          Per-recording threshold → tags
```

`B` is the batch size. [The audio reader](../apps/classifier/prepare.py) loads the first 160,000 samples as float32. It zero-pads recordings between 9.5 and 10 seconds and rejects shorter inputs, non-finite samples, multiple channels and sample rates other than 16 kHz.

[The inference CLI](../apps/classifier/infer.py) returns JSON with `scores` for all classes and `tags` for those that pass the threshold. Scores are uncalibrated. The output describes the whole recording, with no event timestamps.

The checkpoint and output layer use this class order

```text
Alarm, Bark, Cough, Explosion, Gunshot, Laughter, Screaming,
Vehicle horn, Whispering, Whistling
```

## Shared feature extraction

[Features](../apps/classifier/tuned_model.py) computes one magnitude spectrogram using a 400-sample Hann window, a 323-sample hop and a 512-point FFT. The mel transform spans 40 Hz to 8 kHz in 64 bands and keeps the first 496 frames.

For mel magnitude `M`, the two channels are constructed independently.

| Channel | Transform | Purpose |
| --- | --- | --- |
| Log-mel | `ln(max(M, 0.0001 × peak, 0.000001))`, where `peak` is the recording's maximum mel magnitude | Compress the dynamic range while preserving relative levels. |
| Per-channel energy normalization (PCEN) | `sqrt(M / max(S, 0.00001)^0.98 + 2) − sqrt(2)` | Emphasize changes relative to the recent level in each frequency band. |

The PCEN smoother starts at the mean of the first ten frames in each band and updates as `S[t] = 0.95 × S[t−1] + 0.05 × M[t]`. Each channel is standardized across time and frequency within its recording, with a minimum standard deviation of `0.00001`. The channels are stacked in log-mel, PCEN order.

## Five ensemble members

| Checkpoint name | Input | Base width | Temporal pooling | Dropout | Parameters |
| --- | --- | ---: | --- | ---: | ---: |
| `both` | Log-mel + PCEN | 16 | Smooth maximum | 35% | 105,674 |
| `log_fast` | Log-mel | 16 | Smooth maximum | 35% | 105,274 |
| `pcen` | PCEN | 16 | Smooth maximum | 25% | 105,274 |
| `slow` | Log-mel + PCEN | 32 | Linear softmax | 35% | 417,162 |
| `full` | Log-mel + PCEN | 16 | Smooth maximum | 35% | 105,674 |

`both` and `full` have identical layer configurations. They use different random seeds to learn distinct weights. All five members process the entire recording in one pass at inference.

### CNN layers

Each [EventCNN](../apps/classifier/tuned_model.py) block applies a bias-free 2D convolution, batch normalization and ReLU, followed by max pooling where shown. Spatial dimensions are **time × frequency**. Output shapes omit the batch dimension and include any pooling. `W` is the member's base width.

| Stage | Kernel | Stride | Padding | Max pool | Output channels × time × frequency |
| --- | --- | --- | --- | --- | --- |
| Input | — | — | — | — | 1 or 2 × 496 × 64 |
| Block 1 | 5 × 5 | 2 × 2 | 2 × 2 | 2 × 2 | W × 124 × 16 |
| Block 2 | 3 × 3 | 1 × 1 | 1 × 1 | 2 × 2 | 2W × 62 × 8 |
| Block 3 | 3 × 3 | 1 × 1 | 1 × 1 | 2 × 2 | 4W × 31 × 4 |
| Block 4 | 3 × 3 | 1 × 1 | 1 × 0 | — | 6W × 31 × 2 |
| Block 5 | 1 × 2 | 1 × 1 | 0 × 0 | — | 8W × 31 × 1 |
| Channel dropout and class convolution | 1 × 1 | 1 × 1 | 0 × 0 | — | 10 × 31 × 1 |

Channel dropout is active only in training. The final convolution includes a bias. Removing the singleton frequency dimension and transposing gives **31 time bins × 10 class logits** per recording. Adjacent bins are 16 feature hops apart, or 323 ms.

### From time bins to tags

For each class, let `z[t]` be the logit at bin `t` and `p[t] = sigmoid(z[t])`. Each member pools its own time bins before the ensemble combines scores.

- **Smooth maximum** computes `sigmoid((logsumexp(2 × z) − ln(T)) / 2)` over `T` bins. Strong responses contribute more than weak ones.
- **Linear softmax** computes `sum(p²) / sum(p)` over time, with numerical guards near zero and one. Each bin's score determines its weight.

For each class, average the five resulting scores. Keep every class whose mean score is at least `max(0.15, 0.50 × highest_mean_score)` for that recording. The classes are independent, so several can pass. For example, a peak of 0.80 sets the cutoff to 0.40. A peak below 0.15 yields no tags.

## Training and checkpoint selection

[Dataset preparation and sampling](../apps/classifier/scale.py) use Google AudioSet strong labels and event times. The [training manifest](../apps/classifier/scale_train.csv) contains 11,071 distinct recordings. Preparation checks for shared video IDs and duplicate waveforms across training, validation and evaluation.

Each clip belongs to its rarest positive class for sampling. All its labels remain training targets. Each epoch draws 426 recordings from each shuffled class pool, or 4,260 in total. The pools rotate across epochs. All five selected checkpoints had seen every recording by epoch 11.

[The training loop](../apps/classifier/tune.py) uses AdamW with cosine decay toward 0.00015. The loss is `BCEWithLogits(clip_logits, clip_targets) + λ × BCEWithLogits(bin_logits, bin_targets)`. A clip target is positive if any included bin contains the class. Strong labels supervise the internal time bins even though inference returns clip tags only.

| Member | Seed | Initial learning rate | Batch size | λ | Epochs | Selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `both` | 42 | 0.005 | 32 | 5 | 26 | 24 |
| `log_fast` | 42 | 0.005 | 32 | 5 | 26 | 20 |
| `pcen` | 42 | 0.003 | 32 | 3 | 26 | 24 |
| `slow` | 42 | 0.0015 | 16 | 3 | 18 | 16 |
| `full` | 43 | 0.005 | 32 | 5 | 26 | 23 |

Training masks up to five frequency bands. Whole-clip training also shifts features and labels together in time. For its first 16 epochs, `slow` uses [eight-bin crops](../apps/classifier/wide.py) of 2.584 seconds. It samples around a randomly chosen active bin 75% of the time and uniformly otherwise. Its last two epochs use whole recordings.

[Model selection](../apps/classifier/evaluate_scale.py) keeps each member's highest mean average precision (mAP) epoch on 200 full validation clips. It then selects the two shared cutoffs that maximize validation macro-F1, breaking ties on exact match. The previous checkpoint used a minimum of 0.25 and the same 50% relative cutoff.

## Running and evaluating the checkpoint

From the repository root, use the [classifier environment](../apps/classifier/README.md) and specify the promoted checkpoint explicitly to reproduce this version.

```bash
python apps/classifier/infer.py /path/to/recording.wav \
  --checkpoint apps/classifier/runs/scale/promoted.pt
```

The checkpoint stores the ordered class names, member names, network configurations and weights, per-class minimum thresholds and relative cutoff. The feature transform lives in code. If the checkpoint is absent, obtain it from the trained model bundle or follow the reproduction instructions in the classifier README.

| Evaluation set | Macro-F1 | Exact match | Micro-F1 | mAP |
| --- | ---: | ---: | ---: | ---: |
| 600-clip benchmark | 69.51% | 51.00% | 69.26% | 77.73% |
| Separate 100-clip check | 70.61% | 54.00% | 69.57% | 77.43% |

Exact match requires the entire tag set to be correct. Both sets were also used to evaluate the previous model. Every evaluation recording contains at least one target sound, so these results leave background-only false alarms unmeasured. See the [expanded-data report](../apps/classifier/SCALE.md) for per-class results, uncertainty intervals and the promotion criteria.
