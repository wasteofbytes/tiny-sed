# Architecture 004 · MM recording trigger

The trained DS-CNN reproduced every **100× frequency-band power** decision on the four held-out `mm/bb` WAVs. It picked the same bands and kept exactly the same 226.7 seconds of audio. The [INT8 model](../apps/classifier/mcu/mm100/mm100.tflite) is 1,656 bytes. The [WAV runner](../apps/classifier/mm_detect.py) supplies the seven power measurements, history, warm-up and one-second release.

This model answers “Should recording start or continue?” The ten-class AudioSet classifier remains separate. These scores measure agreement with the [existing rule](frequency-band-power.md). Any event the rule overlooks can also go unnoticed by the model.

## Evaluation

The primary test held out the four files under `mm/bb`. The seven training files came from the top level and `aa`, with `aa/144000` reserved for development. Two additional fits checked the top-level files and `aa` separately, always excluding the directory being scored. Those groups had already informed development. The last row summarizes one prediction per block across the three fits.

| Excluded group | Files | 100 ms blocks | Reference hits | Missed | Extra | Saved seconds | Saved clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bb, primary | 4 | 11,998 | 598 | 0 | 0 | 226.7 | 118 |
| Top level | 4 | 9,147 | 433 | 0 | 0 | 144.9 | 75 |
| aa | 4 | 7,930 | 989 | 0 | 0 | 362.3 | 170 |
| All held-out predictions | 12 | 29,075 | 2,020 | 0 | 0 | 733.9 | 363 |

All 203,525 per-band decisions and all 29,075 save/discard decisions matched. Binary hit precision, recall and F1 were 100% on the primary test. The [per-recording CSV](../apps/classifier/mcu/mm100/metrics.csv) separates the three fits from `mm100`, the final model trained on all 12 recordings. Its replay is an in-sample check. The deployed checkpoint matches the original viewer's per-band and recording states on all 12 files.

The training reference calls the annotator's JavaScript detector and interval builder. The independent Python runner reads the WAV samples directly, computes its own FFTs and feeds an actual INT8 LiteRT interpreter. The evaluation resets state at each file and checks the Python power values against the JavaScript values. The exported model agreed with the PyTorch decisions for every band. Tests include all 1,020 arrangements of readings at and just beyond the threshold over histories of length two through nine, silence, invalid inputs, release and reset.

## What the network learns

For one band with nine previous readings, the original detector sorts the readings, selects the third lowest, and checks whether the current block exceeds 100 times that value. Equivalently, at least three individual earlier readings must be less than one hundredth of the current power. This observation lets the CNN learn a comparison and a count with the same weights across all seven bands. Its input never includes a sorted history, the lower quartile, the largest rise or a trigger flag.

The frontend uses 24 kHz mono PCM16, blocks of 2,400 samples and a shared grid of 1,024-sample Hann windows every 512 samples. It averages the power in each of the seven bands from 125 Hz to 12 kHz over complete frames inside the block. The published `bb/074000` alignment starts at 60 ms with a 160-sample FFT offset. Other recordings start at zero.

For every band, calculate the change from each of the nine prior powers to the current power. The first channel uses the upper edge of a quarter-dB bin, equivalent to `ceil(40 log10(current / prior))` clipped to −127 through 127. Lookup by bin edges preserves ties. Positive power over silence uses 127. Silence over silence uses zero. The second channel is 40 for a valid reading. Both channels are zero for missing history. The INT8 input scale is 0.025 and the zero point is zero.

| Stage | Output shape, excluding batch | CNN MACs per block |
| --- | --- | ---: |
| Input, oldest history first | 9 × 7 × 2 | 0 |
| 1 × 1 projection, clipped to [0, 1] | 9 × 7 × 2 | 252 |
| 9 × 1 depthwise convolution with equal taps per channel | 1 × 7 × 2 | 126 |
| 1 × 1 pointwise convolution | 1 × 7 × 1 | 14 |

Six learned scalars control the comparison center, two temporal gains, two mixing weights and the bias. Training uses the equivalent sum over time for each tied depthwise kernel. The exporter expands these into ordinary convolution layers. The first channel learns which changes are large, while the validity channel tracks how many readings exist. The final model learned a comparison center between codes 80 and 81. A rise of exactly 100× maps to 80 and stays below the cutoff. With nine valid readings the learned head requires three large changes. With two or three it requires only one.

Training uses seed 42, Adam for 2,500 updates, a decaying initial learning rate of 0.015 and equal numbers of positive and negative band examples in batches of 1,024. The comparison sharpens gradually during training. Shortening histories to simulate startup yields 1,622,152 overlapping band windows for the final fit. These reuse the same 48 minutes and 27.5 seconds of complete audio blocks.

A positive output logit means a hit in that band. The recorder suppresses the first two blocks, combines the seven flags with OR and saves each hit plus the next ten blocks. New hits extend the release. The detector updates history during release. The graph takes 392 multiply-accumulates per block, or 3,920 per second, excluding signal processing. The model file excludes the frontend, runtime, audio buffers and firmware. There is no measured power advantage over the original rule. Both methods still need the band powers, and the learned model adds input conversion and inference.

## Run or retrain

From `apps/classifier` with Python 3.11, run a WAV through the final model.

```sh
python -m pip install numpy==2.4.6 ai-edge-litert==2.1.5
python mm_detect.py ../../mm/bb/074000*.wav > decisions.csv
python -m unittest -v test_mm_trigger
```

The output contains the block start, decision time, hit/release/off state and seven band flags ordered from low to high. For streaming input, call `Detector.push(power)` with seven linear powers every 100 ms. Call `reset()` between recordings.

To reproduce training use Node.js 22, the original WAVs in the repository's `mm` directory and the annotator's `fft.js` 4.0.4 dependency. In a standalone study bundle install it with `npm install --prefix ../annotator --no-save fft.js@4.0.4`.

```sh
python -m pip install -r edge-requirements.txt
python mm_trigger.py
python mm_detect.py ../../mm/bb/074000*.wav --model runs/mm/holdout.tflite > held-out.csv
```

The script writes separate checkpoints, TFLite graphs and per-block CSVs to `runs/mm`. Bit zero of each band mask is the 125–250 Hz band. The shipped model in `mcu/mm100` stays in place. The fixed 100× operating point was the only one trained. Board memory, energy and execution time remain unmeasured.
