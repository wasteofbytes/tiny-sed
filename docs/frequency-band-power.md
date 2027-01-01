# Frequency-band power recording trigger

Every 100 ms, the detector asks whether **any of seven frequency bands has more than 100 times its own recent background power**. A hit saves the current block and keeps recording for one more second. The factor is adjustable. The detector needs no absolute dBFS or dBA threshold.

The [MM viewer](../apps/annotator/analysis/final-minute.html) simulates this decision on existing WAVs. It uses band power alone. The [combined experiment](../apps/annotator/analysis/compare-band.mjs) also tests energy variation. The trigger decides **when to record**. Sound identification is a separate task covered by the [continuous classifier](architecture-002.md).

## Signal path

```text
24 kHz mono PCM16
        │
        ▼
100 ms block ──────────────────────────────────────────────┐
        │                                                  │
        ▼                                                  │
Windowed FFT → sum power by band → average across frames   │
        │                                                  │
        ▼                                                  │
Seven current powers ÷ seven background powers             │
        │                        ▲                         │
        │              Up to nine previous blocks          │
        ▼                                                  ▼
Largest ratio > factor → hit or no hit → release timer → keep or discard PCM
```

The decision becomes available at the **end** of the block. A streaming recorder needs to buffer the current 2,400 samples (4,800 bytes of PCM16) so it can retain the block that caused the hit. The analysis code computes the same decisions offline.

## From samples to current power

1. The [WAV reader and frame extractor](../apps/annotator/analysis/features.mjs) read signed 16-bit mono samples at 24,000 Hz. The detector processes complete, consecutive blocks of 2,400 samples.
2. A 1,024-sample frame starts every 512 samples on a fixed grid. Only frames fully inside the current block contribute. Depending on alignment, a block contains two or three such frames. The grid continues across block boundaries.
3. Subtract each frame's mean, apply a periodic Hann window, divide by 32,768 and take a 1,024-point fast Fourier transform (FFT). Bin `k` is centered at `k × 23.4375 Hz`. For complex FFT output `X[k]`, the implementation computes linear power as `16 × |X[k]|² / (3 × 1024²)`.
4. Sum the bin powers within each band for each frame. The [block extractor](../apps/annotator/analysis/detectors.mjs) averages those frame sums to produce one **current power** per band. A strong tone can raise the power even if the number of frequencies stays the same.

| Frequency range in Hz | FFT bins, inclusive |
| --- | ---: |
| 125–250 | 6–10 |
| 250–500 | 11–21 |
| 500–1,000 | 22–42 |
| 1,000–2,000 | 43–85 |
| 2,000–4,000 | 86–170 |
| 4,000–8,000 | 171–341 |
| 8,000–12,000 | 342–511 |

Each band includes its lower edge and excludes its upper edge. The trigger ignores bins below 125 Hz and the 12 kHz Nyquist bin.

## From current power to a hit

Each band has its own history. To find its **background power**, sort the previous nine block powers for that band and take the third lowest. This lower quartile gives a few loud readings little influence. The history covers 900 ms and excludes the block under test.

For each block, the [band detector](../apps/annotator/analysis/detectors.mjs) follows this order.

1. During the first two blocks, collect readings and report no hit. The first possible hit covers 200–300 ms and is known at 300 ms.
2. With `n` available prior blocks, select sorted index `floor(n / 4)`, counting from zero. Use at most nine readings. There is no interpolation.
3. Divide each current power by its own background. A hit occurs when the largest ratio **strictly exceeds** the selected factor. An exact tie does not trigger. Several bands crossing together count as one hit.
4. Append all seven current powers to their histories, including during hits and release. Drop the oldest block when the history exceeds nine.

The equivalent test for each band is `current > factor × background`. This form also handles silence. With a zero background, zero current stays quiet and positive current triggers after warm-up. The detector supports this case. The [viewer generator](../apps/annotator/analysis/final-minute.mjs) requires positive backgrounds to display finite ratios.

## From hits to saved clips

The [interval builder](../apps/annotator/analysis/evaluate.mjs) groups hits into clips. The viewer uses those clips to label each 100 ms block.

| State | Condition | Recorder action |
| --- | --- | --- |
| Hit | A band exceeds its threshold now | Save this block and restart the ten-block release. |
| Release | No hit now, but at least one hit in the preceding ten blocks | Save this block. |
| Off | No hit now or in the preceding ten blocks | Discard this block. |

An isolated hit at 2.0–2.1 s saves **2.0–3.1 s**, or 1.1 s including the hit. A second hit at 2.7–2.8 s extends the same clip to 3.8 s. A hit starting exactly at 3.8 s opens a new clip. The viewer stops at the last complete block. Playback retains the entire WAV.

## Worked example at 4:20

In `mm/bb/074000.000000000-d9ed4dc3a4f42e98.wav`, the block from **4:19.96 to 4:20.06** has its largest rise in the **500–1,000 Hz** band. The viewer multiplies both powers by one billion for readability. The ratio stays the same.

| Calculation | Power in viewer units |
| --- | --- |
| Previous nine readings, sorted | 12.11, 14.04, **21.80**, 37.13, 62.61, 75.62, 80.09, 264.61, 333.70 |
| Background | 21.7985 |
| Current | 114.7285 |
| Threshold at 5× | 108.9924 |
| Threshold at 10× | 217.9849 |

The rise is `114.7285 ÷ 21.7985 ≈ 5.263×`. At **5×** this block triggers. At **10×** the preceding block triggered, so recording continues in release. At **100×** the recorder is off. The next 100× hit starts at **4:20.36**, when the 250–500 Hz band reaches **106.59×**.

Changing the factor affects both the number of hits and how often their release periods overlap. These results cover only the final 60 seconds of this file.

| Factor | State at 4:20 | Hit blocks | Clips in view | Time saved |
| ---: | --- | ---: | ---: | ---: |
| 2× | Hit | 454 | 1 | 60.0 s |
| 5× | Hit | 310 | 5 | 58.7 s |
| 10× | Release | 242 | 11 | 54.6 s |
| 50× | Off | 105 | 20 | 41.6 s |
| 100× | Off | 58 | 14 | 27.3 s |

## Operating limits

- **Microphone gain.** A constant gain of `g` multiplies both powers by `g²`, so it cancels in the ratio. Clipping, changing gain, microphone noise and frequency response can still change decisions. Check the factor on representative recordings after changing hardware.
- **Hum and sustained sound.** A steady hum becomes part of the background. Switching it on can cause a hit. Sustained speech or a tone can also become background, so the recorder can close while the sound continues.
- **Short impacts.** Frames that cross block boundaries are excluded. Brief sounds near those boundaries can be missed. The [detector comparison](../apps/annotator/analysis/benchmark.md) measures the effect of adding energy variation.

## Reproduce the results

From the repository root, use Node.js 22 with the annotator dependencies installed and the original `mm/` recordings in place.

```sh
cd apps/annotator
npm test
node analysis/final-minute.mjs
node analysis/final-minute.mjs --all
```

The first build writes `data/visualizations/074000-band-power.csv` and a standalone HTML view of the final minute. The CSV uses 100×. The second build writes `data/visualizations/mm-band-power/index.html`, one measurements script per file and copies of the original WAVs. Anyone with access to that folder can play or download the audio.

Open `index.html`, select `mm/bb/074000`, choose **Last 60 s** and inspect the block 20.0 seconds into the view. The full-file analysis starts its blocks at 0.06 s for this recording and aligns the FFT grid with the original excerpt. Other files start at zero. Zooming preserves the history and release state. Totals include only visible blocks and count each clip intersecting the view.
