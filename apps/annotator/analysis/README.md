# Recording trigger experiment

Run `node analysis/final-minute.mjs --all` from `apps/annotator` to build the full frequency-band viewer. Open `data/visualizations/mm-band-power/index.html` in a browser. Keep the numbered scripts and `audio/` folder beside it. The folder contains copies of the original WAVs, so anyone with access to it can download them.

Choose a recording, click a band to seek, or drag horizontally to zoom. **Full** restores the entire timeline. The player and slider always span the full WAV. Totals count 100 ms blocks and clips inside the visible section, including release time from hits before the left edge. Zooming preserves the background history. The detector uses complete blocks only. The 074000 blocks start at 0.06 s to preserve the original final-minute alignment. Other recordings start at zero. Run the command without `--all` to rebuild the original single-minute HTML and CSV.

Run `node analysis/explain.mjs` from `apps/annotator` to rebuild `data/visualizations/inside-the-trigger.html`. This offline visualization covers eight recordings with the 100× band rise and 1.0 energy variation settings. It embeds one 3.2 s excerpt per file. Select a preset or recording, then use the arrows to step through decisions. Append `#aa/144000` to the URL to open that recording at its first hit. Slow replay runs at quarter speed without sound. Audio playback jumps to the labeled excerpt for that file.

See [the 20-method comparison](benchmark.md) for the calibration-free experiment on the original seven recordings.

Run from `apps/annotator` with Node 22 and the existing dependencies installed.

```sh
node analysis/analyze.mjs
npm test
```

Open `data/trigger-results/report.html` locally. It includes six short excerpts from 050000. Print it to A4 PDF for a silent copy. An optional first argument sets the output directory. No storage credentials, server or network access are needed.

This is a reproducible study of the **four named source files** in the root of `mm/`. The report commentary describes these specific recordings. Keep them unchanged for reproduction. The analysis uses the recorder's 44-byte header and mono little-endian 24 kHz PCM16 format. Only 050000 has a positive file label. No event intervals were provided.

## Candidate rule

For each 100 ms of sound, take every twelfth sample for detection and keep the original buffer for recording. Compute the sum of squared differences between consecutive selected samples. This is the `step` score in the comparison. The following integer version uses the same decision as `stepPower` above −51 dBFS.

```c
bool trigger(const int16_t block[2400]) {
    int64_t energy = 0;
    for (int i = 12; i < 2400; i += 12) {
        int64_t delta = (int64_t)block[i] - block[i - 12];
        energy += delta * delta;
    }
    return energy >= 1697278;
}
```

The cutoff is the ceiling of `199 × 32768² × 10^(−51/10)`. Reset for each buffer. A practical release policy is to keep the triggering buffer, then continue recording until ten consecutive buffers have been quiet. This can miss the beginning of a sound that takes several blocks to cross threshold. Validate against fresh labeled audio before deployment. Sampling at 0.5 ms intervals can also miss short impulses and pure tones at multiples of 2 kHz.

## Reading the results

- `blocks.csv` gives threshold sensitivity for consecutive complete buffers at offset zero. `alignment.csv` repeats the chosen rule for all 2,400 sample offsets. These reuse audio and are correlated.
- `trigger.csv` gives contiguous runs in 050000 at −51 dBFS. The start and end are block boundaries in seconds. The first decision occurs at the end of the first matching block. `recordings.csv` shows the proposed release policy.
- `comparison.csv` uses trailing windows with decisions every 512 samples. It gives score distributions, limits, counts of flagged windows at three gains and counts of false trigger runs when each background file is excluded from calibration. `crossings.csv` gives decision times in 050000. There is no release delay in this comparison.
- `replays.csv` measures delay in milliseconds after mixing each selected excerpt into the same background at four start phases. Blank cells indicate misses. The block column uses consecutive 100 ms buffers. Other columns use the 512-sample hop.

## Score definitions

The FFT uses a 1,024-point periodic Hann window with the frame mean removed. For PCM divided by 32768, bin power is `16 × |FFT[k]|² / (3 × 1024²)` for bins 1–511. A count is the number of these bins above a fixed dBFS cutoff or above the frame median by a specified dB offset. A bin is 23.4375 Hz wide. Adjacent bins can describe one tone. The score is population variance across complete frames in the window.

Band scores use mean power. Level variance uses frame RMS in dB. Flux is half the L1 distance between successive magnitude spectra normalized to sum to one. Entropy is normalized Shannon entropy of the power distribution. Flatness is geometric over arithmetic mean bin power. Zero crossings are a fraction of adjacent sample pairs.

The time-domain scores use raw RMS, differences of adjacent samples (`difference`), differences sampled 12 apart (`step`) and second differences of consecutive 1 ms averages (`filtered`). `either` is the larger dB margin of `difference` and `filtered` over their separate thresholds.

All decisions use the upper tail. Level limits are the background maximum plus 6 dB, rounded up to a whole dB. Other scores use 1.25 times the background maximum. These margins are exploratory. Digital gain shifts dB levels or equivalently shifts the absolute bin cutoff in the opposite direction. Relative and normalized scores are unchanged. The guarded count columns also test a threshold rounded up from the largest background variance across −6, 0 and +6 dB. Holding out quiet files checks calibration only. Detector selection still used the same recordings.
