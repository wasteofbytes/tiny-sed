# Ten-sound AudioSet classifier

This PyTorch classifier predicts zero, one or several tags for a ten-second recording. See the [expanded-data results](SCALE.md), [3,500-clip study](WIDE.md), [first tuning comparison](TUNING.md) and [original experiment](RESULTS.md) for scores and limitations.

See [what contributed to the improvement](IMPACT.md) and [how to reproduce the controlled comparisons](ABLATION.md).

## Continuous listening on microcontrollers

[Architecture 002](../../docs/architecture-002.md) describes the INT8 comparison, live event recall and RAM measurements. The [C quick start](mcu/README.md) runs the shipped [Compact model](mcu/compact/) without Python. The original PyTorch classifier remains the default for ten-second recordings.

[Architecture 003](../../docs/architecture-003.md) compares four DS-CNNs under 100 KiB with Compact, including [Hello Edge](../../docs/ds-cnn-paper.md) and two streaming adaptations. Run the study with [ds_experiments.sh](ds_experiments.sh) after preparing the Architecture 002 pool.

## MM recording trigger

[Architecture 004](../../docs/architecture-004.md) describes the separate 100× band-power trigger. Run `python mm_detect.py recording.wav` for 24 kHz mono PCM16 input or `python mm_trigger.py` to retrain on `../../mm`.

## Run locally

Use Python 3.11 from this directory. These experiments ran on CPU. The bundle includes trained checkpoints and excludes source audio. Inference checks for `runs/scale/promoted.pt` first, then `runs/wide/best.pt`, `runs/tuned/best.pt` and `runs/best.pt` in order. To specify a model, append `--checkpoint runs/scale/candidate.pt` for the expanded run or `--checkpoint runs/wide/best.pt` for the reference five CNNs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python infer.py /path/to/recording.wav
```

Supply mono 16 kHz audio. Inference uses the first ten seconds, pads shortfalls of up to half a second with zeros and rejects shorter inputs. The JSON result gives a score for every class and the tags that passed the validation thresholds. These scores are uncalibrated. The model emits no event times.

## Retrain the same five CNNs on the expanded pool

The bundle includes the reference model at `runs/wide/best.pt`. If starting with only source files, first reproduce the 3,500-clip experiment below. Allow about 7 GB for recordings, metadata and the memory-mapped feature cache.

```bash
python scale.py prepare
for member in both log_fast pcen slow full; do
    python scale.py "$member" || exit 1
done
python evaluate_scale.py
```

Preparation checks the original splits, downloads additional candidates with the same label filters, rejects duplicate or silent waveforms, and verifies the [training manifest](scale_train.csv). Rerun preparation after a network interruption to resume missing downloads. The five independent training commands share a read-only cache and can run concurrently.

The sampler assigns each clip to its rarest positive label and rotates through shuffled pools across epochs. All labels contribute to the loss. Each epoch takes as many recordings per class as the smallest pool contains. Training stops with an error if the schedule cannot cover every recording. Inputs, network widths, time pooling and training schedules match the reference members. The two otherwise identical width-16 dual-input CNNs use seeds 42 and 43.

Evaluation keeps every CNN and averages their scores equally. It tunes the two shared cutoffs on validation and writes `runs/scale/candidate.pt`. Promotion requires higher macro-F1 and at least the previous exact match on the 600-clip benchmark, plus at least the previous macro-F1 on the separate 100 clips. Only a passing candidate gets a copy at `runs/scale/promoted.pt`. The reference checkpoint stays in place.

## Reproduce the 3,500-clip comparison

The bundle includes the previous classifier and individual checkpoints in `runs/tuned/`. If starting with only the source files, first run the 2,000-clip experiment below. Use the same environment for both experiments.

```bash
python wide.py prepare
for trial in original_data width16 slow medium fast smooth full; do
    python wide.py "$trial" || exit 1
done
python evaluate_wide.py
```

Preparation uses the frozen CSVs. It downloads missing recordings, checks tags, event overlaps, unique video IDs and waveform duplicates, then writes a shared feature cache under `data/`. Allow about 2.5 GB for audio, metadata and the cache. Rerun preparation if inputs change. The training commands only read training and validation features. They can run concurrently if memory allows.

The [additional training clips](wide_train.csv) contribute 165 positives for each sound. The [extra check](wide_check.csv) uses 100 other recordings from the evaluation split. Each of the ten sounds has ten primary assignments. All other target tags count too. The [original test](manifest.csv) and [second test](audit.csv) retain their earlier membership.

Evaluation writes the selected model, histories, learning curves, per-class results, paired intervals and 600 predictions to `runs/wide/`. Results from the other 100 clips are under `runs/wide/check/`. It verifies that the saved ensemble reproduces the members' validation scores before scoring either set. Use `--checkpoint runs/wide/best.pt` to specify that ensemble explicitly.

## Reproduce the 2,000-clip experiment

```bash
python prepare.py --expanded
for trial in log pcen log_fast both; do
    python tune.py "$trial" || exit 1
done
python evaluate_tuned.py
```

The expanded experiment keeps the original manifest and adds [1,000 training recordings](extra.csv). Preparation downloads about 800 MB total, verifies all training labels against Google's event times and checks for duplicate audio across the 2,500 clips. The new training split has 200 primary assignments and 216 positive recordings per class. Validation and test recordings are unchanged.

The tuned CNN processes the entire recording in one pass. A 400-sample Hann window, 323-sample hop and 512-point FFT produce 496 frames of 64 mel bands from 40 Hz to 8 kHz. Each input channel uses either log magnitude with an 80 dB floor or per-channel energy normalization (PCEN). PCEN uses exponential smoothing with a 0.05 update rate, gain exponent 0.98, bias 2 and square-root compression. Each channel is standardized within the recording.

Five convolution blocks with 16, 32, 64, 96 and 128 filters reduce the input to 31 time bins. A pointwise convolution predicts ten event logits per bin. Training combines binary cross-entropy on the event times and on whole-clip tags. The clip logit is a smooth maximum over time. Frequency masking and circular time shifts run only during training, with event labels shifted alongside the audio.

All trials start from random weights with seed 42, AdamW, 32 clips per batch and cosine decay to 0.00015 over 26 epochs. The table shows the initial learning rate, dropout and weight on the event loss.

| Trial | Features | Rate | Dropout | Event weight |
| --- | --- | ---: | ---: | ---: |
| log | Log-mel | 0.003 | 25% | 3 |
| pcen | PCEN | 0.003 | 25% | 3 |
| log_fast | Log-mel | 0.005 | 35% | 5 |
| both | Log-mel and PCEN | 0.005 | 35% | 5 |

Use the highest validation mAP epoch from each trial. Rank those checkpoints by validation mAP and compare averaging the top one, two, three or four. Select the highest validation mAP. Tune two shared cutoffs for macro-F1 on validation, breaking ties by exact match. A tag must clear both a minimum score (0.10 to 0.60 in 0.05 increments) and a fraction of the highest score (0, 0.3, 0.5, 0.65 or 0.8). Clips may have no predictions. Only the selected configuration is scored on test audio. Tuning outputs live under `runs/tuned/`.

## Reproduce baseline training

```bash
python prepare.py
for seed in 42 43 44; do
    python train.py "$seed" || exit 1
done
python evaluate.py
```

Preparation checks [the fixed manifest](manifest.csv) against the source annotations and downloads approximately 500 MB including metadata. Rerunning resumes missing files. Keep the audio under `data/` locally. The source WAVs remain subject to the original owners' rights.

Training writes one history CSV and best checkpoint per seed in `runs/`. Evaluation selects the highest validation mAP checkpoint, saves `best.pt` and writes `metrics.json`, `predictions.csv` and `curves.png`. Rerunning replaces the respective run outputs. Checkpoints include the weights, normalization, class order, per-class thresholds, seed, epoch and validation mAP. Floating-point results may vary across machines.

## Data

[Google AudioSet strong annotations](https://research.google.com/audioset/download_strong.html) supply the labels and event times. Sound files come from [LakoreAI/AudioSet-Strong-10](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10/tree/0370c030af9b9400b6d13da0bd85d8ad197f0203). Annotations are adapted from AudioSet by J. F. Gemmeke et al. and the strongly labeled subset by S. Hershey et al., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ten AudioSet IDs and excluded music, humming, singing and choir IDs are in `prepare.py`.

| Split | Source | Files | Primary quota per class | Multi-label files | With simultaneous targets |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | Google train | 1,000 | 100 | 80 | 28 |
| Validation | Google train | 200 | 20 | 30 | 12 |
| Test | Google evaluation | 300 | 30 | 42 | 19 |

The sampling seed is 42. Each recording fills a single primary quota. The target vector includes every distinct annotated target in the clip. Training uses 920 single-label clips and 80 two-label clips, with **108 positive recordings per class**. Overlap requires positive-duration intersection between two different target events. Preparation checks for shared video IDs, duplicate decoded waveforms and silent files. Two test uploads duplicated a validation clip and were replaced before scoring with unused evaluation clips matching the same tags and overlap status.

## Baseline network and training

The supplied *Multi-Label Audio Classification Summary* specifies channel counts and total size. The following kernel sizes, strides and pooling choices complete the design.

1. Extract nine two-second windows one second apart. Compute a power spectrum with a 400-sample Hann window, 160-sample hop and 512-point FFT without centering. Apply 40 mel bands and a natural log with a floor of 1e-8. Normalize each band using training statistics only.
2. Run the same CNN on all nine 197 × 40 inputs. Every convolution uses no bias, then batch normalization and ReLU. The first three blocks end in 2 × 2 max pooling.

| Block | Filters | Kernel (time × frequency) | Stride | Padding | Output (time × frequency) |
| --- | ---: | --- | ---: | ---: | --- |
| 1 | 8 | 3 × 3 | 2 | 1 | 49 × 10 |
| 2 | 16 | 3 × 4 | 1 | 1 | 24 × 4 |
| 3 | 24 | 3 × 3 | 1 | 1 | 12 × 2 |
| 4 | 32 | 3 × 3 | 1 | 1 | 12 × 2 |
| 5 | 32 | 2 × 2 | 1 | 0 | 11 × 1 |

3. Concatenate the temporal mean and maximum for each channel. Apply 25% dropout and a 64-to-10 linear layer with independent sigmoid outputs. For each class, pool nine scores using `sum(p²) / sum(p)`. The model has 16,946 trainable parameters.
4. Train from random weights using AdamW at 0.001, eight recordings per batch and binary cross-entropy on pooled scores. The loss ignores negative target values reserved for unknowns. This experiment treats unlisted target events as absent based on the published strong annotations.
5. Stop after eight epochs without a validation mAP increase or after 50 epochs. Choose the best validation mAP across seeds and epochs. For each class, choose the cutoff maximizing validation F1, taking the lowest cutoff on ties. Evaluate the selected model once on the held-out test split.
