# Relative recording trigger

Use `relativeTrigger()` from `relative.mjs` for the microphone-independent gain rule. Create one instance per stream and pass consecutive 2,400-sample blocks of mono 24 kHz audio. There is no startup recording for calibration or fixed sound level. The older `analyze.mjs` reproduces the original fixed-level experiment.

```js
import { relativeTrigger } from './relative.mjs'

const trigger = relativeTrigger()
let remaining = 0
function shouldSave(block) {
  if (trigger(block)) remaining = 11
  if (!remaining) return false
  remaining--
  return true
}
```

Record a block when the function returns true. Close the recording after writing the tenth consecutive quiet block. The experiment counts a new trigger on the following block as a fresh start.

## Rule

1. Sum the squared differences of adjacent samples within each 100 ms block. This suppresses slow rumble. Use 64-bit multiplication and accumulation for PCM16 in C.
2. Keep the nine preceding energies, including those from triggered blocks. Start deciding after two previous blocks. Sort the available history and take the value at zero-based index `floor(length / 4)`. With nine values this is the third lowest.
3. Trigger when the current energy exceeds three times that value. Then append the new energy and evict the oldest if needed. No division by the energy is required. With a zero reference, exact silence stays off and any positive energy triggers.

A fixed gain multiplies both sides by the same squared factor. A changing gain, quantization, clipping, different microphone response or a different noise floor can still change decisions. The first possible decision is at 300 ms. A steady ongoing sound can become part of the reference in less than a second. If onset retention matters, keep a rolling audio buffer while evaluating.

## Reproduce

From `apps/annotator`, run `node analysis/compare-relative.mjs` with the existing dependencies installed. The optional argument is an output directory. By default the CSVs are in `data/relative-results/`. Run `npm test` for synthetic checks. This is an offline evaluation. The live recorder and audio files are unchanged.

- `triggers.csv` lists individual positive blocks and decision times in seconds. `recordings.csv` shows saved intervals including the one-second release. Both use the recommended rule.
- `comparison.csv` shows blocks, starts, first trigger and time saved by rule. Only complete blocks are scored. A recording still open at the end includes the final partial block.
- The difference, raw energy and earlier 0.5 ms step scores use the same rolling reference with the named multiplier. The spectral alternative counts bins above 100 times the median bin power within each frame. It fires at a population variance over 100 bins² across 45 consecutive 1,024-sample Hann frames with 512-sample hop. Decisions use the most recent complete frames every 100 ms.
- The run asserts identical decisions after scaling samples by 1/8, 1/2, 2 and 8 in floating point. Additional rows test 16-bit rounding and saturation, block alignment shifted by 10–90 ms and two simulated spectral changes. For the latter, update a low-pass estimate by one quarter of the input error per sample, then scale the residual by 0.25 or 4 before adding it back.
- Only the four original files have supplied labels. The three files in `mm/aa` are reported separately. Time saved is the fraction of a recording written by the simulated gate. It cannot establish event recall.
