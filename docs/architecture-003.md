# Architecture 003 · DS-CNN under 100 KiB

**Keep Compact for the board trial.** All four new INT8 exports fit the 102,400-byte limit. None reached the agreed 64.51% benchmark macro-F1 floor. Compact already fits and scores 65.46% through the complete C pipeline. The smallest candidate, DS-CNN-S, saves 34.24 KiB of flash compared with Compact but scores 53.48% and takes more computation with our 320 ms decision interval.

[Hello Edge, Table 7](https://arxiv.org/pdf/1711.07128#page=13) reports 94.4% accuracy for DS-CNN-S on one-second Speech Commands keyword classification. Our task has ten independent AudioSet labels and uses macro-F1. See the [paper and implementation notes](ds-cnn-paper.md) for the layouts, operation counts and published memory accounting. The original M and L kernels alone exceed 100 KiB. We kept S and tested a narrower M as well as two adaptations for continuous audio.

## What fits

The limit applies to one complete INT8 TFLite file. A device using the standalone C path stores its own tables instead of the TFLite graph. Each C figure includes preprocessing, network, pooling and thresholds. Flash and RAM are separate device resources.

| Network | Parameters | TFLite bytes | KiB | C flash KiB | C RAM KiB | CNN MMAC/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 63,418 | 74,976 | 73.22 | 71.73 | 16.43 | 1.671 |
| DS-CNN-S | 23,050 | 42,352 | 41.36 | 37.49 | 29.64 | 8.302 |
| DS-CNN-M112 | 61,834 | 92,368 | 90.20 | 78.34 | 68.70 | 14.514 |
| Stream-32 | 45,130 | 72,272 | 70.58 | 57.60 | 19.46 | 1.567 |
| Stream-64 | 42,618 | 68,928 | 67.31 | 55.08 | 21.96 | 1.735 |

If the entire classifier must fit within 100 KiB of combined flash and RAM, M112 exceeds that stricter budget. The others fit before adding firmware and capture buffers. TFLite Micro would require a separately measured tensor arena. The C implementation has no ML runtime dependency.

Each MFCC network processes a complete sliding second at every decision. DS-CNN-S executes 2,656,640 CNN MACs per window, or 8.302 million per second at 3.125 decisions/s. Stream-32 uses fewer MACs per second than Compact but more RAM. Depthwise kernels are cheap in MACs and can still be slow in portable C.

## Clip results

The columns from FP32 through C show macro-F1 on the same 600 clips. PTQ and QAT use the actual LiteRT exports with the floating-point frontend. C starts from PCM16 and uses QAT weights. Each row has an independent 100-clip check for the C build. The last column is the paired C difference from Compact in percentage points with a 95% bootstrap interval.

| Model | FP32 | PTQ | QAT | C | C check | Δ vs Compact C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 64.12% | 64.33% | 65.90% | 65.46% | 65.29% | — |
| DS-CNN-S | 55.55% | 55.63% | 53.45% | 53.48% | 44.01% | -11.97 [-14.88, -8.93] |
| DS-CNN-M112 | 59.41% | 58.90% | 59.87% | 59.64% | 52.85% | -5.81 [-8.78, -2.84] |
| Stream-32 | 60.15% | 60.13% | 59.95% | 59.90% | 60.38% | -5.56 [-8.29, -2.84] |
| Stream-64 | 60.49% | 59.63% | 59.70% | 60.10% | 63.94% | -5.36 [-7.92, -2.79] |

Stream-64 came closest at 60.10%, still 4.41 points below the floor. Compared with Compact it saved 16.65 KiB of C flash but used 5.52 KiB more RAM. Widening the MFCC network and changing its strides improved its C score by 6.16 points. The original S layout was already below target at full precision. Quantization alone does not explain the gap. The QAT run used a lower score cutoff and a lower relative threshold than PTQ, so the change includes recalibration. The [comparison CSV](../apps/classifier/mcu/ds-comparison.csv) also gives exact match, average precision and overlap performance.

### F1 by sound in the C implementation

Vehicle horns and barks account for 3.59 points of the 5.36-point macro-F1 gap between Stream-64 and Compact. Stream-64 found 16 of 62 clips with horns and 32 of 62 with barks. Compact found 30 and 41 respectively. Precision fell for both sounds too. The gap also appears in average precision, which evaluates ranking across thresholds.

| Sound | Clips | Compact | DS-CNN-S | DS-CNN-M112 | Stream-32 | Stream-64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alarm | 60 | 70.31% | 59.12% | 64.06% | 64.66% | 65.04% |
| Bark | 62 | 70.69% | 54.26% | 68.61% | 62.22% | 56.64% |
| Cough | 65 | 54.72% | 50.38% | 55.65% | 56.00% | 55.24% |
| Explosion | 66 | 65.67% | 55.56% | 62.32% | 65.81% | 66.21% |
| Gunshot | 69 | 63.69% | 48.41% | 54.74% | 58.51% | 59.76% |
| Laughter | 121 | 62.65% | 55.28% | 59.76% | 60.70% | 57.52% |
| Screaming | 62 | 63.08% | 55.56% | 60.61% | 62.25% | 62.86% |
| Vehicle horn | 62 | 55.56% | 44.44% | 45.38% | 35.90% | 33.68% |
| Whispering | 61 | 80.33% | 60.26% | 73.85% | 72.73% | 76.79% |
| Whistling | 62 | 67.86% | 51.56% | 51.43% | 60.18% | 67.26% |

## Continuous playback

The same C code ran on 100 minutes of uninterrupted benchmark audio. A rising edge could match a single event of the same class from onset until the earlier of onset + 3 s and event end + 0.64 s. The p95 delay describes matched events and excludes computation. Every row uses its validation-selected live cutoff. The two right columns give nuisance alerts per minute on two separate 1,000-second [ESC-50 replays](architecture-002.md#continuous-replay).

| Model | Cutoff | Hits / 1,626 | Recall | Precision | Event F1 | p95 s | Natural | Household |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 0.6 | 595 | 36.59% | 55.82% | 44.21% | 1.48 | 3.48 | 3.90 |
| DS-CNN-S | 0.4 | 584 | 35.92% | 35.39% | 35.65% | 1.53 | 8.88 | 12.24 |
| DS-CNN-M112 | 0.55 | 518 | 31.86% | 46.46% | 37.80% | 1.48 | 3.90 | 7.92 |
| Stream-32 | 0.55 | 509 | 31.30% | 52.04% | 39.09% | 1.90 | 3.12 | 4.68 |
| Stream-64 | 0.55 | 558 | 34.32% | 50.27% | 40.79% | 1.77 | 5.40 | 4.92 |

Stream-64 caught 37 fewer events than Compact and generated about one more alert per minute in the household replay. The event results limit use for notifications. These benchmark clips all contain target sounds. The environmental recordings are proxies for background, and abrupt joins and incidental sounds can trigger detections.

## Implementation checks

The [Cortex-M4F check](../apps/classifier/mcu/check_arm.py) cross-compiled a freestanding image for each classifier. All 64 synthetic input frames produced the expected return status, and all four result structures matched native C byte for byte per model. The instruction counts cover one 320 ms decision interval in emulation. They are workload indicators only. The comparison with LiteRT reference kernels feeds the same int8 features into both CNNs over 20 validation clips. The last column counts changed clip tag decisions out of 6,000 when comparing the entire C chain with the optimized LiteRT path.

| Model | Millions of instruction callbacks | Static RAM bytes | Max logit error in quantization steps | Changed tag bits |
| --- | ---: | ---: | ---: | ---: |
| Compact | 8.04 | 15,880 | 0 | 8 |
| DS-CNN-S | 44.11 | 29,268 | 1 | 22 |
| DS-CNN-M112 | 78.62 | 69,268 | 0 | 12 |
| Stream-32 | 11.27 | 18,952 | 1 | 9 |
| Stream-64 | 12.33 | 21,512 | 0 | 19 |

The RAM budget adds a conservative stack bound plus one input buffer and one result to static allocations. Board startup, microphone DMA queues, interrupts, power and physical latency remain unmeasured. Test worst-case backlog before using a 320 ms schedule on a device.

## How we adapted the paper

The [one-second implementation](../apps/classifier/ds_cnn.py) keeps the S width, kernels, strides, zero padding, four separable blocks and global average pool. The M112 variant retains M's stride pattern but narrows every layer from 172 to 112 channels. Both end with ten independent sigmoid scores. Each output corresponds to a target sound in the original [AudioSet classifier](architecture-001.md). A larger DS-CNN-L graph cannot meet the size target with INT8 kernels at the published width.

The MFCC frontend uses a periodic 640-sample Hann window every 320 samples, a 1,024-point FFT, 40 triangular mel filters from 20–4,000 Hz, a magnitude floor of 0.00001 before the natural logarithm, and the first ten orthonormal DCT-II coefficients. Each coefficient uses its own training-set mean and standard deviation. Inputs are clipped to ±5 and quantized at 5/127. These normalization choices and the training objective are specific to this experiment. The C implementation caches 49 feature frames, with left padding at startup. The entire window is available when scored. Internal symmetric convolution padding adds no future audio to that window.

The [streaming adaptations](../apps/classifier/edge_net.py) use Architecture 002's 25 ms log-mel and PCEN frontend with the same 20 ms hop. Both replace the paper's global average over a one-second window with a causal, per-step classifier. They use a 10 × 4 input convolution at stride 2 × 2, four 3 × 3 depthwise and 1 × 1 pointwise pairs with widths 64, 96, 128 and 128, and a 1 × 1 classifier. Blocks cache preceding rows. The input convolution and first two pairs each end in 2 × 2 max pooling.

| Design | Input | Stem channels | Additional frequency stride 2 | Direct CNN context |
| --- | --- | ---: | --- | ---: |
| Stream-32 | 32 mel bands, two channels | 32 | Last depthwise layer | 2.245 s |
| Stream-64 | 64 mel bands, two channels | 16 | Last two depthwise layers | 2.245 s |

The direct context is 112 mel frames. PCEN also tracks a decaying history. Each call processes 16 new frames and emits ten scores without rerunning the whole context. The two streaming models differ in several ways from the MFCC models, so the results measure a design change and cannot isolate a single feature or layer.

## Comparison protocol

- The [fixed pool](../apps/classifier/scale_train.csv) contains 11,071 AudioSet Strong training clips. The 200 validation clips, 600 benchmark clips and separate 100-clip check use distinct videos. These same evaluation sets have been used in prior iterations.
- All four new candidates use seed 42, AdamW, initial learning rate 0.005 with cosine decay to 0.0002, and 20 epochs of 240 rotating samples per primary class per epoch. This schedule covers every training clip. Each training target has a 50% teacher contribution from the frozen Architecture 001 ensemble.
- The one-second networks draw three windows per sampled clip, one biased toward labeled events and two uniform. The hard label marks overlap with the one-second window. The teacher target is the maximum of the most recent three frame scores. The streaming networks train on whole clips with joint frame and clip losses, time shifts and frequency masking. Compact is the existing 26-epoch reference. Each new design has a single training run, so small gaps can reflect training variation.
- Highest validation mAP selects each checkpoint. Post-training quantization (PTQ) uses 320 balanced training clips. Quantization-aware training (QAT) uses four further epochs at 0.0001. The graphs have signed INT8 activations and per-output-channel weights with INT32 biases. We scored the exported LiteRT models and the separate C deployments. The benchmark never sets the cutoffs.
- Each clip produces 31 predictions at 320 ms intervals through 9.92 s. Clip scores use linear softmax pooling, `sum(p²) / sum(p)`, with the original numerical guard and validation-selected minimum and relative thresholds. Live alerts use a separate validation threshold. See [the common scoring procedure](architecture-002.md#continuous-replay).
- Confidence intervals resample complete recordings 10,000 times within primary class and benchmark half. Paired differences compare each C implementation with Compact C. They do not include uncertainty from retraining.


## Run the experiment

Use Python 3.11 from `apps/classifier`. With the Architecture 002 data and caches in place, the complete command is `sh ds_experiments.sh`. It writes the MFCC variants to `runs/dscnn` and the streaming variants to `runs/edge`. The two roots keep similarly named checkpoints separate. The script regenerates the student results, leaving the default Compact classifier unchanged.

For a fresh copy of the study bundle, the original training and evaluation waveform caches must first be rebuilt. The bundle includes the manifests, the trained teacher and the Compact comparison results. Source audio is excluded.

```sh
python -m pip install -r edge-requirements.txt -r mcu/requirements.txt
export PATH="$(python -c 'import pathlib,ziglang; print(pathlib.Path(ziglang.__file__).parent)'):$PATH"
# Set CC="zig cc" in the environment if there is no host cc.
python -m unittest -v
python scale.py prepare
python edge_train.py labels
python edge_teacher.py
python edge_features.py base 64
python edge_background.py
sh ds_experiments.sh
```

For the MCU download, select **one** model directory with `-I`. The header includes its frontend, weights, quantization constants and thresholds. Only compile `audio.c` for the board. The command below builds the host demo.

```sh
cc -std=c11 -O3 -ffp-contract=off -Is64 audio.c demo.c -o audio-demo
./audio-demo < audio-16k-mono.s16le > detections.csv
```

Supply 320 signed 16-bit mono samples at 16 kHz per call. Call `audio_reset()` once at startup and after discontinuities. `audio_push` returns one result per 16 calls. Notify on rising edges in `live_tags`. Use `clip_tags` to summarize the recent 31 steps. The first ten bits follow the class ordering in each `model.json`. The TFLite files are alternative CNN implementations and require the matching external frontend. S and M112 take one `[1,49,10,1]` MFCC tensor. Stream-32 and Stream-64 require the explicit history inputs and updates implemented by [Stream](../apps/classifier/edge_export.py).
