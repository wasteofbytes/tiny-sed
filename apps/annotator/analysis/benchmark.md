# Choosing a recording trigger

I would test **band rise OR energy variation** on the next microphone. On the three quiet recordings, the final rule saved **0 of 614.82 seconds**. It saved the expected sound around 9 s in aa/100000. It caught 706 of 864 controlled insertions under cross-validation. With the single final setting it caught 699 of 864. These are exploratory results from a small collection of sounds, with no field recall estimate.

## What to implement

Every 100 ms, check whether power in **any one** of seven bands exceeds **100 times its own recent lower quartile**. Also check for a short impact by measuring how unevenly energy is distributed across ten pieces of the block. Trigger if either test succeeds. All comparisons use ratios or normalized shapes. A microphone gain setting or absolute sound-pressure measurement is unnecessary.

```text
history = empty queue
remaining = 0
for each complete block of 2400 samples at 24 kHz:
    P = seven band powers for this block
    parts = split the block into ten consecutive 240-sample pieces
    E = [sum of squared adjacent differences within each piece]
    hit = false
    if history has at least two blocks:
        for each band k:
            Q = sorted(previous powers in k)[floor(length(history) / 4)]
            hit = hit OR (P[k] > 100 * Q)
        hit = hit OR (population_standard_deviation(E) > mean(E))
    append P and retain only the last nine blocks
    if hit: remaining = 11
    if remaining > 0:
        write the current block
        remaining = remaining - 1
```

Use a 1,024-sample Hann window with a 512-sample hop on a fixed grid from the start of the stream. Subtract the frame mean before windowing. Sum squared FFT magnitudes by bin center using edges of 125, 250, 500, 1000, 2000, 4000, 8000 and 12000 Hz. Exclude the Nyquist bin. Average the band sums over complete frames inside the block. A common power scale cancels. The grid leaves short gaps near block edges. The second test covers the full block and improved detection of the 10 ms impacts from 44.4% to 79.6%.

The reference uses previous blocks, including hits. Exact silence stays off. The first possible decision is at 300 ms. A hit saves its own 100 ms block and ten following blocks. A fresh hit resets this one-second release. A hit just after the release starts a new clip. Keep a final incomplete block only if recording is still open. Long continuous sounds can become the new background. The rule retained about 84% of the two-second inserted tones on average.

## Trade-offs

| Method | Insertions caught | Median delay | Worst quiet time | Time recorded in pulsing hum |
|---|---:|---:|---:|---:|
| Band OR energy variation | 81.7% | 75 ms | 1.14% | 1.15% |
| Band OR first difference | 82.4% | 100 ms | 2.20% | 78.33% |
| Band alone | 76.6% | 100 ms | 1.14% | 1.15% |
| Two bands over threshold | 69.9% | 100 ms | 1.52% | 1.72% |
| Second difference | 57.3% | 100 ms | 1.47% | 0% |
| First difference with running mean | 53.2% | 75 ms | 0.37% | 65.00% |
| Existing 3× first difference | 46.1% | 75 ms | 0% | 71.15% |
| Variance of frequency count | 28.2% | 175 ms | 2.13% | 0% |

- **Highest sensitivity under the quiet-time limit** came from band OR first difference. It caught six additional insertions for a substantial increase in pulsing-hum recordings. Band OR autocorrelation caught 83.8% but exceeded the 5% quiet-time limit.
- **Low compute** favors the second difference at 2.5× its recent lower quartile. The cheaper first difference at 2× its moving mean saves a subtraction per sample and avoids sorting. Either needs nine stored energies. Use wide accumulators for PCM16.
- **Hum** had little effect on the recommended rule when already present. With the same background segments, controls, steady hum and pulsing hum each averaged 1.15% recorded time. Switching the hum on and off raised this to 21.25%. Requiring two bands above 50× limited switched hum to 1.15%, but only caught 16.7% of the impacts.
- **Frequency counts** used the population variance over the preceding second of the number of bins above 100 times that frame’s median bin power. A threshold of 125 bins² missed the 9 s check. Adding this test to band rise gained three hits across 864 trials.
- **A-weighted moving energy** at a fixed 3× mean threshold caught 390 trials and saved 151.6 s of quiet audio. The first difference at the same multiplier and mean caught 392 and saved zero quiet seconds. Changing from the mean to the lower quartile brought first differences to 398 hits. The frequency weighting made a bigger difference to quiet time here. The A-weighted comparison averages linear power, using the [A-weighting curve](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/pdf/Ansys_Sound_Analysis_and_Specification_Users_Guide.pdf#page=185) at FFT bin centers and a [nominal response check](https://python-acoustics.github.io/python-acoustics/standards.html). It approximates relative A-weighted energy and gives no calibrated dBA SPL reading.

## Original files at 100× and 1

| File | First decision | Starts | Seconds written | Fraction |
|---|---:|---:|---:|---:|
| 030500 | — | 0 | 0 | 0% |
| 040500 | — | 0 | 0 | 0% |
| 101000 | — | 0 | 0 | 0% |
| 050000 | 2.1 s | 78 | 154.82 | 51.60% |
| aa/100000 | 2.6 s | 77 | 161.10 | 53.72% |
| aa/162000 | 1.4 s | 4 | 5.20 | 4.46% |
| aa/200000 | 8.3 s | 6 | 6.78 | 8.75% |

For the expected event in aa/100000, the band power ratio reached 170.4× at **7.9 s**. Additional hits at 8.2, 8.3 and 8.7 s kept the clip open through 9.7 s. The saved interval starts at 7.8 s. The earlier 2.6 s trigger is separate. Only 050000 has a positive label at file level. There are no ground-truth intervals for measuring missed activity or unnecessary recording within the active file or the aa files.

At 75× and 0.75 the final rule caught 83.8% but reached 2.28% on the worst original quiet file. At 50× and 0.5 it reached 49.46%. In the other direction, 125× and 1.25 caught 79.1% and saved zero quiet seconds. The 100× and 1 settings caught 80.9% in this same fixed-setting comparison.

## How to interpret the experiment

- Each quiet file took a turn as the held-out background. The other two set each component’s lowest passing threshold on a common grid with mantissas 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6 and 8. Training aimed for at most 1% recorded time on each file and alignment. The validation limit was 5% for every held-out file and alignment, including release time. Combinations used independently fitted component limits. The existing 3× rule stayed fixed. Results rank passing methods by hits, then mean delay, FFT rate, history size and quiet time.
- The initial 5% training target at the original alignment gave 17.96% held-out quiet time on 040500 for the single-band rule. We tightened the target after this observation and incorporated starts offset by 0 to 90 ms in 10 ms steps. The winning combination also reflects inspection of this dataset. New microphones and independent labels are needed for validation. For the recommended rule the held-out band thresholds were 80× or 100×. The final fit uses all three quiet files.
- Six half-second excerpts from 050000 start at 0, 25, 71.8, 133.2, 268.4 and 292.45 s. These are candidate sounds without verified boundaries. Additional tests use a 10 ms decaying impact and a two-second 500 Hz tone. Each of these eight sources was added to three backgrounds at four phases, three relative amplitudes and three steady hum settings. A hit requires a crossing within 500 ms after insertion in a block where the matched background did not cross. Delay runs to the end of that block. Different variants reuse the same recordings. The 864 tests are correlated.
- In the 96 separate background-only trials, four eight-second sections per quiet file were tested with 50 and 60 Hz hum plus harmonics in steady, switched and pulsing modes, a gradual gain rise and a gain step. Time recorded includes any preexisting triggers. Matched clean results are included. These constructed stress tests have no known frequency in real use.
- Multiplying all samples by ⅛, ½, 2 or 8 in floating point changed zero decisions across the seven files and 27 settings. For the recommended rule, conversion back to PCM16 at ⅛ and 8× changed 20 and 48 of 14,084 block decisions respectively. Scaling the high-frequency residual by ¼ or 4 changed 74 and 48. Gain invariance alone does not ensure microphone interchangeability.
- CPU and memory figures describe possible streaming implementations. The recommended method uses at most 46.875 1,024-point real FFTs/s on the shared grid, seven quartiles per block, about 23,900 squared differences/s and 252 bytes of float32 band history. Allow about 12 KiB for one real input and one full complex output buffer plus library workspace and the common 4,800-byte PCM block. The offline comparison computes every method together. No target-device timing, battery or peak RAM measurements were made.

## Score definitions

The method keys in the CSVs match the names in `detectors.mjs`. Scores rise with the measured change. Rising power uses the ratio to the lower quartile of the preceding two to nine blocks unless a mean is specified. The quartile is the value at zero-based index `floor(n/4)`. Shifts of a scalar spectrum statistic use the absolute distance to the prior median. Spectra use non-DC positive frequencies below Nyquist.

| Keys | Measurement |
|---|---|
| rms | Total unweighted power ratio, equivalent to a squared RMS ratio |
| aMean, aQ | A-weighted spectral power over the moving mean or lower quartile |
| dMean, dQ | Sum of squared first differences over the moving mean or lower quartile |
| second | Sum of squared second differences |
| teager | Sum of absolute Teager–Kaiser energy terms after block centering |
| cv | Population standard deviation divided by mean across ten first-difference energies |
| crest, kurt | Peak-to-RMS ratio and normalized fourth moment of first differences about zero |
| count | One-second variance of relative bin counts, available only after a full second |
| flux | Mean total variation between neighboring normalized magnitude spectra inside a block |
| entropy, flatness | Shifts in mean frame entropy and spectral flatness |
| centroid, width | Shifts in power-weighted mean frequency and standard deviation in Hz |
| js | Jensen–Shannon divergence from the preceding mean normalized power spectrum |
| band, pair | Largest and second largest of seven independent band power ratios |
| ac | Largest change from the prior mean normalized correlation of differences across eight lags |

A “direct” 9 s check looks for a triggering decision from 8.7 through 9.3 s inclusive. The separate “saved” check tests whether a saved interval contains 9.0 s. The display rounds scores up to the nearest 1% of the fitted threshold, preserving the strict comparisons at all six multipliers. CSV scores are given to seven significant figures.

## Reproduce

From `apps/annotator` use Node 22 and the existing `fft.js` dependency. The download includes the analysis source and outputs. Place your original seven WAVs under `mm/` and `mm/aa/` relative to the project root. With the standalone archive only, install the dependency using `npm install --no-save fft.js@4.0.4` inside `apps/annotator`.

```sh
node --test analysis/detectors.test.mjs
node analysis/benchmark.mjs data/benchmark
```

Open `data/benchmark/index.html` locally. The downloadable comparison works offline and contains no audio. The hosted version also links the earlier audio examples. The explanatory text describes this specific dataset. The benchmark reads the originals without changing the recorder or audio files.

- `ranking.csv` includes the 20 methods, six OR rules and the fixed baseline. Delay is in ms, time fractions in percent. Costs are estimates for each method alone. History excludes code, scratch space and input audio. A zero means no stored feature history across blocks.
- `folds.csv` gives the threshold and result for each held-out file and start offset. Rows with `trainOffsets=true` make up the main evaluation. The other rows reproduce the earlier settings.
- `events.csv` lists each insertion with paired-control delay and the fixed-fit delay. Blank delay means no qualifying hit. The sustained-tone column gives percent retained from new hits and their release.
- `nuisance.csv`, `gain-and-response.csv`, `matched-threshold.csv` and `sensitivity.csv` separate the robustness checks. The fixed-fit sensitivity sweep scales both components of an OR rule by the same factor.
- `files.csv` and `recordings.csv` contain fixed-fit per-file summaries and exact saved intervals in seconds. `scores.csv` gives the twenty raw scores every 100 ms. For a combined rule, either component exceeding its own threshold is sufficient.
