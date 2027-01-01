import FFT from 'fft.js'

export const rate = 24000
export const hop = 512
const size = 1024
const fft = new FFT(size)
const hann = Float64Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / size))
export const db = power => 10 * Math.log10(Math.max(1e-16, power))
export const bands = [0, 125, 250, 500, 1000, 2000, 4000, 8000, 12000]

export function spectralFrames(samples) {
  const input = new Float64Array(size)
  const bins = fft.createComplexArray()
  const magnitude = new Float64Array(hop - 1)
  const previous = new Float64Array(hop - 1)
  const rows = []
  for (let end = size; end <= samples.length; end += hop) {
    const x = samples.subarray(end - size, end)
    let sum = 0, energy = 0, crossings = 0
    for (let i = 0; i < size; i++) {
      sum += x[i]
      energy += x[i] ** 2
      if (i && (x[i] < 0) !== (x[i - 1] < 0)) crossings++
    }
    for (let i = 0; i < size; i++) input[i] = (x[i] - sum / size) * hann[i] / 32768
    fft.realTransform(bins, input)
    const power = new Float64Array(hop - 1)
    const band = new Float64Array(bands.length - 1)
    let total = 0, magSum = 0, logSum = 0, pLogP = 0, group = 0
    for (let k = 1; k < hop; k++) {
      // One-sided power, corrected for Hann mean square of 3/8.
      const p = (bins[2*k] ** 2 + bins[2*k+1] ** 2) * 16 / (3 * size ** 2)
      power[k - 1] = p
      while (k * rate / size >= bands[group + 1]) group++
      band[group] += p
      magnitude[k - 1] = Math.sqrt(p)
      magSum += magnitude[k - 1]
      total += p
      const log = Math.log(Math.max(p, 1e-30))
      logSum += log
      pLogP += p * log
    }
    let flux = 0
    for (let k = 0; k < power.length; k++) {
      const current = magnitude[k] / (magSum || 1)
      flux += Math.abs(current - previous[k]) / 2
      previous[k] = current
    }
    rows.push({
      end, power, band, flux, level: db(energy / size / 32768 ** 2), zcr: crossings / (size - 1),
      entropy: total ? (Math.log(total) - pLogP / total) / Math.log(power.length) : 0,
      flatness: total ? Math.exp(logSum / power.length) * power.length / total : 0,
    })
  }
  return rows
}

// Summarize both the background level and brief changes inside the clip.
export function clipFeatures(samples) {
  const frames = spectralFrames(samples)
  const features = []
  function summarize(values) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length
    features.push(mean, Math.max(...values), Math.sqrt(variance))
  }
  summarize(frames.map(f => f.level))
  for (let i = 0; i < bands.length - 1; i++) summarize(frames.map(f => db(f.band[i])))
  summarize(frames.slice(1).map(f => f.flux))
  summarize(frames.map(f => f.flatness))
  return features
}

export const featureCount = (bands.length + 2) * 3
