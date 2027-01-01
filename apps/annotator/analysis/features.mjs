import { readFileSync } from 'node:fs'
import FFT from 'fft.js'

export const rate = 24000
export const hop = 512
const size = 1024
const fft = new FFT(size)
const hann = Float64Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / size))
const db = power => 10 * Math.log10(Math.max(1e-16, power))
export const budgets = [100, 250, 500, 1000]
export const cuts = [-95, -90, -85, -80, -75, -70, -65, -60]
export const offsets = [6, 10, 15, 20]
export const gains = [-6, 0, 6]
export const bands = [0, 125, 250, 500, 1000, 2000, 4000, 8000, 12000]
const cutoffs = [...new Set(cuts.flatMap(c => gains.map(g => c - g)))]

// The recorder writes canonical 44-byte PCM headers.
export function readWav(path) {
  const b = readFileSync(path)
  if (b.length < 44 || b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 16) !== 'WAVEfmt ' ||
      b.readUInt32LE(16) !== 16 || b.readUInt16LE(20) !== 1 || b.readUInt16LE(22) !== 1 ||
      b.readUInt32LE(24) !== rate || b.readUInt16LE(34) !== 16 || b.toString('ascii', 36, 40) !== 'data' ||
      b.readUInt32LE(40) !== b.length - 44 || b.length % 2 || b.length < 44 + 2 * rate)
    throw new Error(`Expected at least 1 s of recorder PCM16 mono 24 kHz audio in ${path}`)
  return new Int16Array(b.buffer, b.byteOffset + 44, (b.length - 44) / 2)
}

// Squared second differences of successive 1 ms means, reset at the window boundary.
export function filteredPower(samples, start, end) {
  let prev = 0, older = 0, power = 0
  for (let i = start; i < end; i += 24) {
    let sum = 0
    for (let j = i; j < i + 24; j++) sum += samples[j]
    if (i >= start + 48) power += (sum - 2 * prev + older) ** 2
    older = prev
    prev = sum
  }
  return power / ((end - start) / 24 - 2) / (24 * 32768) ** 2
}

// At 24 kHz, samples 12 apart are half a millisecond apart.
export function stepPower(samples, start, end) {
  let energy = 0
  for (let j = start + 12; j < end; j += 12)
    energy += (samples[j] - samples[j - 12]) ** 2
  return energy / ((end - start) / 12 - 1) / 32768 ** 2
}

export function frames(samples) {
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
    const sorted = power.slice().sort()
    const counts = {}
    function above(limit) {
      let i = sorted.length
      while (i && sorted[i - 1] > limit) i--
      return sorted.length - i
    }
    for (const cut of cutoffs) counts[cut] = above(10 ** (cut / 10))
    for (const offset of offsets) counts['+' + offset] = above(sorted[255] * 10 ** (offset / 10))
    rows.push({
      end, power, band, counts, flux, level: db(energy / size / 32768 ** 2), zcr: crossings / (size - 1),
      entropy: total ? (Math.log(total) - pLogP / total) / Math.log(power.length) : 0,
      flatness: total ? Math.exp(logSum / power.length) * power.length / total : 0,
    })
  }
  return rows
}

export function scores(samples, rows, ms) {
  // Use only complete FFT frames inside the trailing window. Flux needs two such frames.
  const length = ms * rate / 1000
  const n = Math.floor(length / hop) - 1
  const first = Math.ceil(length / hop) - 2
  const values = {}
  const times = []
  function add(name, value) {
    values[name] ??= []
    values[name].push(value)
  }
  for (let i = first; i < rows.length; i++) {
    const end = rows[i].end
    times.push(end / rate)
    const window = rows.slice(i + 1 - n, i + 1)
    const mean = fn => window.reduce((s, f) => s + fn(f), 0) / n
    function variance(fn) {
      const avg = mean(fn)
      return mean(f => (fn(f) - avg) ** 2)
    }
    for (const key of Object.keys(rows[0].counts)) add('count ' + key, variance(f => f.counts[key]))
    add('level variance', variance(f => f.level))
    add('flux', window.slice(1).reduce((s, f) => s + f.flux, 0) / (n - 1))
    for (const key of ['entropy', 'flatness', 'zcr']) add(key, mean(f => f[key]))
    for (let j = 0; j < bands.length - 1; j++)
      add(`${bands[j]}–${bands[j + 1]} Hz`, db(mean(f => f.band[j])))
    add('250–4000 Hz', db(mean(f => f.band[2] + f.band[3] + f.band[4] + f.band[5])))
    let energy = 0, delta = 0
    for (let j = end - length; j < end; j++) {
      energy += samples[j] ** 2
      if (j > end - length) delta += (samples[j] - samples[j - 1]) ** 2
    }
    add('RMS', db(energy / length / 32768 ** 2))
    add('difference', db(delta / (length - 1) / 32768 ** 2))
    add('filtered', db(filteredPower(samples, end - length, end)))
    add('step', db(stepPower(samples, end - length, end)))
  }
  return { times, values }
}
