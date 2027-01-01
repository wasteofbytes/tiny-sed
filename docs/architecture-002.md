# Architecture 002 · Continuous ten-sound classifier

**Use Compact INT8 for a board trial.** It runs a single causal CNN every 320 ms. The full C path scored **65.46% macro-F1** on the 600-clip benchmark, 4.05 percentage points below [Architecture 001](architecture-001.md). That clears the agreed 64.51% floor on this sample. Its Cortex-M4F build uses **71.73 KiB of flash** and budgets **16.43 KiB of RAM** for the classifier, stack and one input/output pair.

**Live detection still needs work.** On uninterrupted playback it caught 595 of 1,626 annotated events. The median delay was 0.62 s among hits. On separate household sounds it raised 3.90 alerts per minute. This is a prototype for measuring performance on a board. Keep the existing ensemble for offline classification. Its checkpoint and CLI are unchanged.

## What fits

| Measure | Architecture 001 | Compact |
| --- | ---: | ---: |
| CNNs on device | 5 | 1 |
| Trainable parameters before folding | 839,058 | 63,418 |
| CNN multiply-accumulates per second of audio | 21.178 M | 1.671 M |
| Largest single convolution output | 253,952 float32 elements | 3,072 int8 elements |
| Model storage | 3,356,232 bytes for FP32 parameters alone | 74,976 bytes for the INT8 TFLite graph |
| Output | One set of tags per recording | 10 scores every 0.32 s and a rolling set of tags |

The CNN has 92.4% fewer parameters and performs 92.1% fewer convolution MACs per second. Counts use kernel dimensions and output shapes, include the classifier head and exclude preprocessing, pooling, memory movement and decisions. The two storage figures cover different items. The standalone C build uses its own tables and needs no TFLite runtime or graph in flash.

## Signal path

1. Feed 320 new signed PCM16 samples every 20 ms, mono at 16 kHz. Keep the preceding 80 samples, initially zeros. Apply a 400-sample periodic Hann window and zero-pad to 512 points. No future samples enter a frame.
2. Compute one magnitude spectrum and 64 triangular mel sums from 40 Hz to 8 kHz. This shares the FFT across both channels. The C code uses Q15 window and twiddle coefficients, wider FFT accumulators and a sparse filter bank. It uses float32 for magnitudes, smoothing and scoring with lookup tables for nonlinear functions.
3. Compute `ln(max(M, 1e-5))` and per-channel energy normalization (PCEN) in parallel. Initialize `S` from the first observed magnitude in each band. Update `S = 0.95 S + 0.05 M`, then compute `sqrt(M / max(S, 1e-5)^0.98 + 2) − sqrt(2)`.
4. Subtract the training means (−1.456793, 0.283486), divide by training standard deviations (2.714366, 0.262439), clip to ±5 and round after scaling by 127/5. This removes the original dependency on a recording-wide peak, mean and variance.
5. Every 16 frames, run the CNN with its saved per-layer history. Each step uses at most 75 mel frames of direct CNN context, about 1.51 s of waveform. The PCEN smoother retains older level information. Live scores can fire on the first step.

### Layers per 320 ms step

Shapes are time × frequency × channels, after any pooling. Training uses convolution, batch normalization and ReLU in each hidden layer. The deployment folds batch normalization into the weights and biases. Only the first convolution has stride 2 × 2. Blocks 1–3 also apply 2 × 2 max pooling with stride 2.

| Stage | Kernel | Output | Saved input rows | MACs |
| --- | --- | --- | ---: | ---: |
| Quantized input | — | 16 × 64 × 2 | — | — |
| Block 1 | 5 × 5 | 4 × 16 × 12 | 3 | 153,600 |
| Block 2 | 3 × 3 | 2 × 8 × 24 | 2 | 165,888 |
| Block 3 | 3 × 3 | 1 × 4 × 48 | 2 | 165,888 |
| Block 4 | 3 × 4 | 1 × 1 × 72 | 2 | 41,472 |
| Block 5 | 1 × 1 | 1 × 1 × 96 | 0 | 6,912 |
| Class logits | 1 × 1 | 1 × 1 × 10 | 0 | 960 |
| **Total** | | | | **534,720** |

Frequency padding is two bins per side for block 1, one for blocks 2 and 3, zero thereafter. Time padding comes entirely from prior rows. The last two-row cache spans two preceding steps. Each hidden layer uses its own activation scale, int8 zero point −128, symmetric per-output-channel int8 weights and int32 biases. Input and output use zero point 0. A lookup converts each output logit to a sigmoid probability.

### Two decisions

- **Live alerts** use the current score. At the validation setting a class is active at 0.60 or higher. Notify only when its bit changes from zero to one. The score is uncalibrated.
- **Clip tags** use `sum(p²) / max(sum(p), 1e-8)` over the most recent 31 steps. Keep classes scoring at least `max(0.20, 0.80 × highest score)`. For a fair clip comparison, reset before each ten-second file and score after step 31 at 9.92 s. Its last 80 ms form a partial next step. Continuous mode carries those samples into the next decision and never waits for a full clip.

## Accuracy and stability

The training pool has 11,071 AudioSet Strong files. Separate videos supply 200 validation clips, 600 benchmark clips and a further 100-clip check. The same evaluation sets have appeared in earlier iterations. Only validation data set checkpoints and cutoffs. The study explored multiple designs, so the results are indicative for these data. Every benchmark recording has a target class.

| Model | Benchmark macro-F1 | Micro-F1 | Exact tag set | mAP | Check macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original ensemble | 69.51% | 69.26% | 51.00% | 77.73% | 70.61% |
| Single original `full` CNN | 67.61% | 67.41% | 45.33% | 74.94% | 66.80% |
| Slim INT8, C | 65.39% | 65.03% | 50.33% | 70.60% | 69.04% |
| Compact INT8, LiteRT | 65.90% | 65.79% | 51.17% | 70.75% | 66.14% |
| **Compact INT8, C** | **65.46%** | **65.35%** | **51.00%** | **70.83%** | **65.29%** |

The C implementation matched the ensemble's exact count of 306/600. Its micro-F1 on the 36 clips with overlapping events fell from 69.84% to 66.12%. The separate 100 clips show a 5.32-point drop versus the ensemble on that split, slightly beyond five points. Slim is a useful alternative for that split, though its overlap micro-F1 is lower at 57.14%.

The paired 95% bootstrap interval for Compact C's macro-F1 loss is **1.69 to 6.62 points** on the main set. We resampled recordings 10,000 times within primary class and original/audit half. The point estimate passes. The uncertainty interval extends beyond the budget.

| Sound | Ensemble F1 | Compact C F1 | Change in points |
| --- | ---: | ---: | ---: |
| Alarm | 70.50 | 70.31 | −0.19 |
| Bark | 70.97 | 70.69 | −0.28 |
| Cough | 62.61 | 54.72 | −7.89 |
| Explosion | 69.14 | 65.67 | −3.46 |
| Gunshot | 65.92 | 63.69 | −2.23 |
| Laughter | 69.60 | 62.65 | −6.95 |
| Screaming | 62.59 | 63.08 | +0.49 |
| Vehicle horn | 62.12 | 55.56 | −6.57 |
| Whispering | 81.30 | 80.33 | −0.97 |
| Whistling | 80.33 | 67.86 | −12.47 |

Whistling and cough account for the two largest losses. The five-point allowance applies to the average across classes. The per-class numbers matter if either sound is a priority.

## Continuous replay

[Verification](../apps/classifier/edge_verify.py) feeds all 600 files back to back through C without resetting the waveform buffer, feature state, CNN state or decision clock. This gives 100 minutes of audio and 18,750 decisions. Each rising edge can match one event of the same class from onset until the earlier of onset + 3 s and event end + 0.64 s. The two-tick grace period accommodates short impulses. The 3 s deadline is a scoring rule. Delays exclude missed events and hardware processing time. A sustained response across several annotated events counts once.

| Live cutoff | Hits / 1,626 | Recall | Precision | Event F1 | Median / p95 delay | Natural alerts/min | Household alerts/min |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0.60, validation setting | 595 | 36.59% | 55.82% | 44.21% | 0.62 / 1.48 s | 3.48 | 3.90 |
| 0.80 | 369 | 22.69% | 72.50% | 34.57% | 0.71 / 1.79 s | 0.36 | 1.20 |
| 0.90 | 183 | 11.25% | 77.87% | 19.67% | 0.71 / 1.84 s | 0.00 | 0.06 |

At 0.60 there were 1,031 missed events and 471 unmatched alerts. With a reset before each file the same C classifier detected 587 events. The clip-level score answers whether a label appeared anywhere in a file. It cannot establish the fraction of occurrences detected within three seconds.

[ESC-50](https://github.com/karolpiczak/ESC-50) supplied two independent 1,000-second background replays using 40 examples each of five categories. Natural sounds were rain, waves, wind, water drops and crackling fire. Household sounds were footsteps, typing, door knocks, vacuum cleaners and pouring water. The categories are proxies for absent targets, with possible incidental sounds and abrupt joins. All 400 clips were excluded from training and threshold calibration. Gunshot accounted for 40 of 65 household alerts at 0.60. The two higher cutoffs show sensitivity to alert policy. Neither changes clip tags. Evaluate long recordings from the intended microphone before enabling notifications. The next training priority is hard negatives such as knocks and crackling sounds with verified labels.

## Deployment checks

| Component | Bytes |
| --- | ---: |
| Two int8 work buffers including left context | 6,912 |
| Persistent convolution history | 1,536 |
| PCM window, FFT, magnitudes and smoothing | 6,180 |
| Rolling scores and indices | 1,252 |
| **Static RAM** | **15,880** |
| Sum of compiler stack frames | 224 |
| One 320-sample input and result | 724 |
| **Classifier RAM budget** | **16,828** |
| **Read-only data and code in the Cortex-M4F ELF** | **73,448** |

The memory figures apply to [standalone C](../apps/classifier/mcu/audio.c) compiled with Zig 0.14.1 at `-Oz`. Stack use is bounded by the sum of all nonrecursive function frames. Add firmware, alignment, interrupt stack, microphone DMA buffers and queue space. A separate TFLite Micro deployment needs its own measured tensor arena. The reference build uses no heap.

- [Cortex-M4F emulation](../apps/classifier/mcu/check_arm.py) matched all host output bytes for 64 input frames covering silence and seeded noise. The final 320 ms interval took 8,043,893 emulated instruction callbacks, including 5,758,965 on the inference call. These are instruction counts only. Capture and processing should run separately to absorb that burst.
- The ARM64 Linux host averaged about 5.2 μs per frontend call and 245 μs per CNN invocation on zero input. These CPU timings include the Python-to-C call. There are no measured MCU timings, current or battery-life figures.
- On 20 validation clips, the fixed-point frontend differed from the floating reference by 0.014 input quantization steps on average, with a maximum of 34. Given identical features, all 6,200 C logits matched the LiteRT reference kernels exactly. LiteRT's optimized built-ins differed by at most one step. With both frontend and kernel differences, 8 of 6,000 benchmark tag decisions changed and one changed on the 100-clip check.
- On the target, measure peak stack, linker map, DMA overruns, average and worst-case inference time, onset-to-notification delay and energy per 320 ms including capture. Verify that 16 frontend calls plus inference sustain the 320 ms cadence with margin over a long recording. ESP32 compilation and physical Cortex-M tests remain outstanding.

## What contributed

[Hello Edge](https://arxiv.org/abs/1711.07128) motivated the depthwise-separable students. [BC-ResNet](https://arxiv.org/abs/2106.04140) suggested moving some processing into time-only layers. We tested temporal blocks without reproducing BC-ResNet. [Streaming keyword spotting](https://arxiv.org/abs/2005.06720) motivated retaining state between calls. [PCEN](https://arxiv.org/abs/1607.05666) motivated the adaptive gain channel. [EfficientAT](https://arxiv.org/abs/2211.04772) motivated offline distillation and [ACDNet](https://arxiv.org/abs/2103.03483) motivated testing structured compression and quantization. These papers use different tasks or metrics. All results below come from this AudioSet experiment.

### Matched eight-epoch pilots

Each pilot used seed 42, 140 balanced draws per group per epoch and the best validation mAP epoch. The reference was the narrow depthwise student with two temporal blocks, log-mel, 32 bands, 16 kHz, 400-sample window, 512-point FFT, learning rate 0.005 and teacher weight 0.5 at temperature 1. Changes are relative to that pilot. Treat small single-run differences as exploratory.

| Single change | Validation mAP | Change in points | Interpretation |
| --- | ---: | ---: | --- |
| Reference | 47.21% | — | 59,568 MACs per step |
| 8 kHz, 200 samples, FFT 256 | 44.79% | −2.42 | Drops the upper octave |
| 256-sample window, FFT 512 | 45.81% | −1.40 | Shorter context per spectrum |
| 256-sample window, FFT 256 | 42.64% | −4.57 | Largest spectral reduction |
| 24 / 40 / 64 bands | 45.59 / 47.70 / 46.91% | −1.62 / +0.49 / −0.30 | No consistent gain from adding bands here |
| PCEN alone / both channels | 40.79 / 47.00% | −6.42 / −0.21 | Log magnitude remains useful |
| Dense convolutions in the same layout | 45.38% | −1.83 | Cost rose to 264,832 MACs per step |
| Remove two temporal blocks | 47.71% | +0.50 | Parameters fell from 17,330 to 8,242 |
| Remove teacher | 44.40% | −2.81 | Validation macro-F1 was almost unchanged |
| Teacher weight 0.25 / 0.75 | 47.16 / 43.09% | −0.05 / −4.12 | Higher teacher weight hurt |
| Temperature 2, weight 0.5 | 48.05% | +0.84 | Macro-F1 fell from 40.75% to 38.11% |

The final design keeps 64 bands and two channels for the frequency structure of the original network and the pruning comparison. The pilots alone give little evidence for either change in isolation. The largest useful gain came from switching the whole design, including its feature layout. A larger depthwise student still missed the target.

### Candidate comparison

FP32 is the causal PyTorch network. PTQ is post-training quantization. QAT is the integer export after quantization-aware fine-tuning. The three benchmark columns show macro-F1 using separate validation-selected cutoffs. Candidate comparisons combine topology, input and training changes and cannot isolate a single layer's effect.

| Student | Parameters | INT8 file, bytes | CNN MMAC/s | FP32 | PTQ | QAT | QAT validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny depthwise, 32 bands | 17,474 | 40,560 | 0.244 | 54.57% | 54.49% | 55.71% | 55.50% |
| Small depthwise, double width | 62,842 | 100,488 | 0.692 | 61.53% | 61.70% | 62.02% | 63.64% |
| Hybrid, dense then temporal | 55,722 | 76,888 | 2.822 | 65.78% | 66.37% | 65.06% | 64.52% |
| Slim width 8 | 27,114 | 36,488 | 0.888 | 60.79% | 59.44% | 59.58% | 62.13% |
| Slim width 10 | 41,930 | 52,400 | 1.288 | 62.35% | 61.75% | 62.73% | 63.56% |
| Slim width 12 | 59,962 | 71,520 | 1.757 | 66.38% | 66.26% | 65.52% | 66.13% |
| **Compact width 12** | **63,418** | **74,976** | **1.671** | **64.12%** | **64.33%** | **65.90%** | **67.21%** |

Compact had the strongest validation macro-F1 of the integer candidates within the engineering targets of 65,000 parameters, 100 KiB per graph and 2 million CNN MACs/s. Its 3 × 4 convolution combines all four remaining frequency bins at once. Slim keeps the original 3 × 3 followed by a 1 × 2 convolution. Slim QAT saves 3,456 graph bytes and uses 5% more CNN MACs. Its C build requires 69,988 flash bytes and the same RAM budget. Hybrid's PTQ benchmark score was higher, but it required 69% more CNN computation than Compact and had lower validation F1. The board trial uses the seed-42 Compact QAT model.

QAT raised Compact's benchmark F1 by 1.57 points versus PTQ and reduced Slim's by 0.74 points. Slim PTQ had a higher benchmark score than Slim QAT, while Slim QAT had the stronger validation score. The observed gains include any change in validation-selected cutoffs. The [comparison table](../apps/classifier/mcu/comparison.csv) includes the 100-clip checks and paired intervals for each variant.

### Learning rate and repeatability

These are validation mAP percentages. Each short run used the same eight-epoch budget. Long schedules use the original training rates for the three repeats. Complete settings and validation metrics for all 36 training runs are in [validation.csv](../apps/classifier/mcu/validation.csv).

| Student | LR 0.0015 | LR 0.003 | LR 0.005 | Long-run LR |
| --- | ---: | ---: | ---: | ---: |
| Tiny, log only | 34.49 | 41.50 | 47.21 | 0.005 for dual input |
| Slim width 12 | 67.82 | 67.88 | 68.53 | 0.0015 |
| Compact | 57.43 | 59.04 | 57.38 | 0.005 |

| FP32 validation macro-F1 | Seed 42 | Seed 43 | Seed 44 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: |
| Slim | 65.11% | 64.98% | 65.15% | 65.08 ± 0.09% |
| Compact | 66.44% | 64.73% | 64.58% | 65.25 ± 1.03% |

Slim was more consistent across these seeds, all of which started from the same pretrained weights. Compact's mean advantage was only 0.17 percentage points. The repeats vary sample order and augmentation, plus initial weights for Compact. They cover FP32 validation only. The shorter runs favor different learning rates from the long schedules and do not establish which rate wins after full training.

### Training and reproducibility

- [Training](../apps/classifier/edge_train.py) assigns each recording to its rarest positive label for sampling and retains simultaneous targets. The sampler shuffles and rotates each pool. Compact, Tiny, Small and Hybrid used 300 draws per class for 26 epochs, enough to visit every training clip. Slim started from structured pruning of the original `full` member, ranked by absolute batch-normalization gain times outgoing weight magnitude. It fine-tuned with 220 draws per class for 15 epochs. This second schedule directly revisits 9,817 distinct clips and inherits weights learned on the full pool.
- [The teacher](../apps/classifier/edge_teacher.py) averages the five Architecture 001 clip scores and frame probabilities offline for training files only. Hard and teacher losses have equal weight, with a frame BCE weight of three and clip BCE weight of one. Temperature is 1. A teacher bin spans 323 ms and a student bin spans 320 ms. Matching by bin index leaves up to 93 ms of clock drift. Targets cover the active and following tick. Slim shifts them one tick later for its causal alignment, which can truncate events at the file end.
- Compact uses AdamW with batch size 32, initial rate 0.005, cosine decay to 0.0002, random time shifts, masks of up to three adjacent mel bands and 30% channel dropout before the head. Best validation mAP selected epoch 23. [Quantization](../apps/classifier/edge_quant.py) calibrates folded layers on 320 training clips, then fine-tunes four epochs at 0.0001 with 150 balanced draws per class. QAT selected epoch 3. Shared clip cutoffs maximize validation macro-F1 with exact match as the tie-breaker. The live cutoff maximizes validation event F1 over 0.05 to 0.80 in 0.05 steps.
- [The experiment script](../apps/classifier/edge_experiments.sh) reproduces the candidates. [The evaluation code](../apps/classifier/edge_eval.py) writes `runs/edge/validation.csv`, `comparison.csv`, per-class metrics and prediction tables. [The C quick start](../apps/classifier/mcu/README.md) includes the host demo, board API and TFLite state contract.

From `apps/classifier`, use Python 3.11. The bundled C tables and TFLite graph run without training data. For the full study, prepare the fixed [Architecture 001 dataset](../apps/classifier/README.md) and supply `runs/scale/promoted.pt` and `full.pt`. The study also uses the original metrics and predictions for paired comparison. Replaying all pilots caches about 5.4 GiB of extra features and writes checkpoints under `runs/edge`. Use a fresh copy if retaining prior experiments.

```sh
python -m pip install -r edge-requirements.txt
python -m unittest -v
# When the original waveform and input caches are absent
python scale.py prepare
sh edge_experiments.sh
```

To reproduce only Compact from the original pool, run the commands below after installing the dependencies and preparing the data. The optional ARM check requires the compiler and emulator setup in the C quick start.

```sh
python edge_train.py labels
python edge_teacher.py
python edge_features.py 64
python edge_train.py compact --mode both --compact --front 64 --epochs 26 --lr .005
python edge_quant.py compact
python edge_eval.py compact --test
python edge_background.py
python edge_verify.py compact qat
```
