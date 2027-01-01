import { bands, frames, hop, rate } from './features.mjs'

export const size = rate / 10
const mean = a => a.reduce((s, v) => s + v, 0) / a.length
const variance = a => {
  const m = mean(a)
  return mean(a.map(v => (v - m) ** 2))
}
const order = (values, q) => values.toSorted((a, b) => a - b)[Math.floor(values.length * q)]
const ratio = (x, ref) => ref ? x / ref : x ? Number.MAX_VALUE : 0
const relative = (key, average = false) => (now, history) => {
  const prev = history.map(f => f[key])
  return ratio(now[key], average ? mean(prev) : order(prev, .25))
}
const shift = key => (now, history) => Math.abs(now[key] - order(history.map(f => f[key]), .5))

// IEC 61672 A-weighting curve sampled at the FFT bin centers, applied to power.
export function aPower(hz) {
  const f = hz ** 2
  return 10 ** .2 * (12194 ** 2 * f ** 2 / ((f + 20.6 ** 2) * (f + 12194 ** 2))) ** 2 /
    ((f + 107.7 ** 2) * (f + 737.9 ** 2))
}
const weights = Float64Array.from({ length: hop - 1 }, (_, i) => aPower((i + 1) * rate / (2 * hop)))

function energy(x) {
  let total = 0
  for (const v of x) total += v * v
  return total
}

function differences(x) {
  let total = 0
  for (let i = 1; i < x.length; i++) total += (x[i] - x[i - 1]) ** 2
  return total
}

function second(x) {
  let total = 0
  for (let i = 2; i < x.length; i++) total += (x[i] - 2 * x[i - 1] + x[i - 2]) ** 2
  return total
}

function teager(x) {
  let total = 0
  const m = mean(x)
  for (let i = 1; i < x.length - 1; i++)
    total += Math.abs((x[i] - m) ** 2 - (x[i - 1] - m) * (x[i + 1] - m))
  return total
}

function coefficient(parts) {
  return Math.sqrt(variance(parts)) / (mean(parts) || 1)
}

function shape(x, fourth) {
  let peak = 0, sum = 0, sq = 0
  for (let i = 1; i < x.length; i++) {
    const p = (x[i] - x[i - 1]) ** 2
    sum += p
    if (fourth) sq += p * p
    else peak = Math.max(peak, p)
  }
  if (!sum) return 0
  return fourth ? (x.length - 1) * sq / sum ** 2 : Math.sqrt(peak * (x.length - 1) / sum)
}

const lags = [12, 24, 48, 80, 120, 240, 400, 480]
function correlations(x) {
  return lags.map(lag => {
    let cross = 0, a = 0, b = 0
    for (let j = lag + 1; j < x.length; j++) {
      const u = x[j] - x[j - 1], v = x[j - lag] - x[j - lag - 1]
      cross += u * v
      a += u * u
      b += v * v
    }
    return cross / (Math.sqrt(a * b) || 1)
  })
}

function divergence(now, history) {
  let js = 0
  for (let k = 0; k < now.spectrum.length; k++) {
    const p = now.spectrum[k]
    let q = 0
    for (const prev of history) q += prev.spectrum[k] / history.length
    if (p) js += p * Math.log2(2 * p / (p + q))
    if (q) js += q * Math.log2(2 * q / (p + q))
  }
  return js / 2
}

function spectral(rows, end, frameOffset) {
  const stop = Math.floor((end - frameOffset) / hop) - 1
  const block = rows.slice(Math.ceil((end - frameOffset - size) / hop), stop)
  const spectrum = new Float64Array(hop - 1)
  for (const frame of block)
    for (let k = 0; k < spectrum.length; k++) spectrum[k] += frame.power[k] / block.length
  let total = 0, weighted = 0, first = 0, secondMoment = 0
  for (let k = 0; k < spectrum.length; k++) {
    const p = spectrum[k], hz = (k + 1) * rate / (2 * hop)
    weighted += weights[k] * p
    total += p
    first += p * hz
    secondMoment += p * hz * hz
  }
  for (let k = 0; k < spectrum.length; k++) spectrum[k] /= total || 1
  const centroid = first / (total || 1)
  return {
    weighted, spectrum, centroid,
    width: Math.sqrt(Math.max(0, secondMoment / (total || 1) - centroid ** 2)),
    // The first frame's flux refers to a frame outside this block.
    flux: mean(block.slice(1).map(f => f.flux)),
    entropy: mean(block.map(f => f.entropy)),
    flatness: mean(block.map(f => f.flatness)),
    count: end < rate ? 0 : variance(rows.slice(Math.ceil((end - frameOffset - rate) / hop), stop).map(f => f.counts['+20'])),
    band: bands.slice(1, -1).map((_, k) => mean(block.map(f => f.band[k + 1]))),
  }
}

function bandRise(now, history) {
  return now.band.map((p, k) => ratio(p, order(history.map(f => f.band[k]), .25))).sort((a,b) => b - a)
}

// Only the operating threshold varies within a method. Scores always increase with novelty.
export const methods = [
  ['rms', 'Broadband power rise', relative('raw')],
  ['aMean', 'A-weighted · mean', relative('weighted', true)],
  ['aQ', 'A-weighted · quartile', relative('weighted')],
  ['dMean', 'First difference · mean', relative('delta', true)],
  ['dQ', 'First difference · quartile', relative('delta')],
  ['second', 'Second difference', relative('second')],
  ['teager', 'Teager–Kaiser', relative('teager')],
  ['cv', 'Energy variation', f => f.cv],
  ['crest', 'Crest factor', f => f.crest],
  ['kurt', 'Temporal kurtosis', f => f.kurt],
  ['count', 'Frequency-count variance', f => f.count],
  ['flux', 'Spectral flux', f => f.flux],
  ['entropy', 'Spectral entropy shift', shift('entropy')],
  ['flatness', 'Spectral flatness shift', shift('flatness')],
  ['centroid', 'Centroid shift', shift('centroid')],
  ['width', 'Bandwidth shift', shift('width')],
  ['js', 'Spectral divergence', divergence],
  ['band', 'Strongest band rise', (n, h) => bandRise(n,h)[0]],
  ['pair', 'Two-band coincidence', (n, h) => bandRise(n,h)[1]],
  ['ac', 'Autocorrelation shift', (n, h) => Math.max(...n.ac.map((v,k) => Math.abs(v - mean(h.map(x => x.ac[k])))))],
]

export function extract(samples, onBlock, frameOffset = 0) {
  if (!Number.isInteger(frameOffset) || frameOffset < 0 || frameOffset >= hop) throw new RangeError('Invalid FFT offset')
  const result = Object.fromEntries(methods.map(([id]) => [id, []]))
  const rows = frames(samples.subarray(frameOffset))
  const history = []
  for (let end = size; end <= samples.length; end += size) {
    const x = samples.subarray(end - size, end)
    const parts = Array.from({ length: 10 }, (_, j) => differences(x.subarray(j * 240, j * 240 + 240)))
    const now = {
      raw: energy(x), delta: differences(x), second: second(x), teager: teager(x),
      cv: coefficient(parts), crest: shape(x, false), kurt: shape(x, true), ac: correlations(x),
      ...spectral(rows, end, frameOffset),
    }
    onBlock?.(now.band, parts)
    for (const [id,,score] of methods)
      result[id].push(history.length < 2 ? 0 : score(now, history))
    history.push(now)
    if (history.length > 9) history.shift()
  }
  return result
}
