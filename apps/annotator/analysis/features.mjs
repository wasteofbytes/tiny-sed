import { readFileSync } from 'node:fs'
import { bands, db, hop, rate, spectralFrames } from '../src/frames.mjs'

export { bands, hop, rate }
export const budgets = [100, 250, 500, 1000]
export const cuts = [-95, -90, -85, -80, -75, -70, -65, -60]
export const offsets = [6, 10, 15, 20]
export const gains = [-6, 0, 6]
const cutoffs = [...new Set(cuts.flatMap(c => gains.map(g => c - g)))]

// The recorder writes canonical 44-byte PCM headers.
export function readWav(path) {
  return decodeWav(readFileSync(path), path)
}

export function decodeWav(b, path) {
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
  const rows = spectralFrames(samples)
  for (const row of rows) {
    const sorted = row.power.slice().sort()
    const counts = {}
    function above(limit) {
      let i = sorted.length
      while (i && sorted[i - 1] > limit) i--
      return sorted.length - i
    }
    for (const cut of cutoffs) counts[cut] = above(10 ** (cut / 10))
    for (const offset of offsets) counts['+' + offset] = above(sorted[255] * 10 ** (offset / 10))
    row.counts = counts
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
