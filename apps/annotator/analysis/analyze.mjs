import { report } from './report.mjs'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { budgets, cuts, frames, gains, offsets, rate, readWav, scores, stepPower } from './features.mjs'

const names = [
  '030500.000000000-b3b6affd9eb4b0f0.wav',
  '040500.000000000-159acd3f7f05b1b8.wav',
  '101000.000000000-b0d8620d5d1d561a.wav',
  '050000.000000000-66923d2a2787fac5.wav',
]
const out = process.argv[2] ?? 'data/trigger-results'
mkdirSync(out, { recursive: true })
const active = 3
const files = names.map(name => {
  const samples = readWav(new URL('../../../mm/' + name, import.meta.url))
  const rows = frames(samples)
  return { name, samples, rows, duration: samples.length / rate }
})
const results = [], intervals = []
const peak = a => Math.max(...a)
const hits = (a, threshold) => a.reduce((s, v) => s + (v > threshold), 0)
const db = p => 10 * Math.log10(Math.max(1e-16, p))
const isLevel = key => /Hz$|^RMS$|^difference$|^filtered$|^step$/.test(key)
const threshold = (key, max) => isLevel(key) ? Math.ceil(max + 6) : max * 1.25

function runs(values, limit, times) {
  const list = []
  for (let i = 0; i < values.length; i++) {
    if (values[i] <= limit) continue
    const start = i
    while (values[i + 1] > limit) i++
    list.push({ firstDecision: times[start], lastDecision: times[i], decisions: i - start + 1 })
  }
  return list
}

function compare(ms, sets, method) {
  const combo = method === 'either'
  const keys = combo ? ['filtered', 'difference'] : [method]
  const maxima = keys.map(k => sets.slice(0, active).map(s => peak(s.values[k])))
  function calibrate(skip) {
    return maxima.map((m, j) => threshold(keys[j], peak(m.filter((_, i) => i !== skip))))
  }
  const limits = calibrate()
  const limit = combo ? 0 : limits[0]
  function series(set, gain = 0, levels = limits) {
    const v = set.values
    if (combo) return v.filtered.map((x, i) => Math.max(x - levels[0], v.difference[i] - levels[1]) + gain)
    if (method.startsWith('count -')) return v['count ' + (Number(method.slice(6)) - gain)]
    if (gain && isLevel(method)) return v[method].map(x => x + gain)
    return v[method]
  }
  const all = sets.map(s => series(s))
  const bg = all.slice(0, active).flat().sort((a, b) => a - b)
  const pos = all[active], sorted = pos.toSorted((a, b) => a - b)
  const events = runs(pos, limit, sets[active].times)
  for (const event of events) intervals.push({ ms, method, ...event })
  const heldOut = sets.slice(0, active).map((s, i) => {
    const fold = calibrate(i)
    return runs(series(s, 0, fold), combo ? 0 : fold[0], s.times).length
  })
  const gainTest = {}
  for (const gain of gains) {
    const counts = sets.map(s => hits(series(s, gain), limit))
    gainTest['quietWindows' + gain] = counts[0] + counts[1] + counts[2]
    gainTest['activeWindows' + gain] = counts[active]
  }
  // Give absolute bin counts the same gain headroom as the dB thresholds.
  if (method.startsWith('count -')) {
    const guard = quiet => Math.ceil(peak(quiet.flatMap(s => gains.map(g => peak(series(s, g))))))
    const quiet = sets.slice(0, active)
    const guarded = guard(quiet)
    gainTest.guardedThreshold = guarded
    gainTest.guardedActiveWindows = hits(pos, guarded)
    gainTest.guardedHeldOutRuns = quiet.reduce((sum, s) => sum +
      runs(series(s), guard(quiet.filter(other => other !== s)), s.times).length, 0)
  }
  results.push({
    ms, method, threshold: limit, quietMedian: bg[Math.floor(bg.length / 2)],
    quietP99: bg[Math.floor(bg.length * .99)], quietMax: bg.at(-1),
    activeMedian: sorted[Math.floor(pos.length / 2)], activeP99: sorted[Math.floor(pos.length * .99)],
    activeMax: sorted.at(-1), peakGap: sorted.at(-1) - bg.at(-1),
    firstSec: events[0]?.firstDecision ?? '', activeRuns: events.length, activeTotal: pos.length, quietTotal: bg.length,
    heldOut030500: heldOut[0], heldOut040500: heldOut[1], heldOut101000: heldOut[2], ...gainTest,
  })
}

for (const ms of budgets) {
  const sets = files.map(f => scores(f.samples, f.rows, ms))
  const methods = Object.keys(sets[0].values).filter(k => !k.startsWith('count '))
  for (const k of [...cuts, ...offsets.map(v => '+' + v)]) methods.push('count ' + k)
  for (const method of [...methods, 'either']) compare(ms, sets, method)
  if (ms === 100) files.forEach((f, i) => { f.scores = sets[i] })
}

function csv(name, rows) {
  const header = [...new Set(rows.flatMap(r => Object.keys(r)))]
  const lines = rows.map(r => header.map(k => r[k]).join(','))
  writeFileSync(join(out, name + '.csv'), [header.join(','), ...lines, ''].join('\n'))
}
csv('comparison', results)
csv('crossings', intervals)

// Replay the low-cost detector on consecutive 100 ms buffers, independently of the FFT clock.
const blocks = [], alignment = []
const triggerDb = -51
for (const f of files) {
  const values = [], times = []
  for (let i = 2400; i <= f.samples.length; i += 2400) {
    values.push(db(stepPower(f.samples, i - 2400, i)))
    times.push(i / rate)
  }
  f.blocks = { values, times }
  for (let offset = 0; offset < 2400; offset++) {
    let count = 0, highest = 0
    for (let i = offset; i + 2400 <= f.samples.length; i += 2400) {
      const power = stepPower(f.samples, i, i + 2400)
      highest = Math.max(highest, power)
      if (power > 10 ** (triggerDb / 10)) count++
    }
    alignment.push({ file: f.name, offsetSamples: offset, peak: db(highest), hits: count })
  }
  for (const limit of [-60, -59, -57, -54, triggerDb, -48, -45]) {
    const events = runs(values, limit, times)
    blocks.push({
      file: f.name, threshold: limit, peak: peak(values), total: times.length,
      hits: hits(values, limit), runs: events.length, firstDecision: events[0]?.firstDecision ?? '',
    })
  }
}
csv('blocks', blocks)
csv('alignment', alignment)
const { values, times } = files[active].blocks
const starts = runs(values, triggerDb, times)
csv('trigger', starts.map(e => ({
  start: (e.firstDecision - .1).toFixed(1), end: e.lastDecision, ...e,
})))

// Insert real half-second excerpts over the same background at a known time.
// A short fade avoids a step at the splice. No file is written or altered.
const examples = [0, 25, 71.8, 133.2, 268.4, 292.45]
const delays = []
for (const sourceSec of examples) {
  for (const phase of [0, 25, 50, 75]) {
    const onset = rate + phase * 24
    const mix = Float64Array.from(files[0].samples.subarray(0, onset + rate / 2))
    for (let i = 0; i < rate / 2; i++)
      mix[onset + i] += files[active].samples[Math.round(sourceSec * rate) + i] * Math.min(1, i / 240)
    const { values, times } = scores(mix, frames(mix), 100)
    const delay = { sourceSec, phase }
    for (const key of ['count -70', '250–500 Hz', 'difference', 'filtered', 'step']) {
      const row = results.find(r => r.method === key && r.ms === 100)
      const idx = values[key].findIndex(x => x > row.threshold)
      delay[key] = idx < 0 ? '' : Math.round((times[idx] - onset / rate) * 1000)
    }
    delay.block = ''
    for (let end = 2400; end <= mix.length; end += 2400) {
      if (db(stepPower(mix, end - 2400, end)) > triggerDb) {
        delay.block = (end - onset) / 24
        break
      }
    }
    delays.push(delay)
  }
}
csv('replays', delays)

const recordings = []
for (const { firstDecision, lastDecision } of starts) {
  const start = Math.round(firstDecision * 10) - 1
  const stop = Math.min(times.length, Math.round(lastDecision * 10) + 10)
  if (recordings.length && start < recordings.at(-1).stop) recordings.at(-1).stop = stop
  else recordings.push({ start, stop })
}
csv('recordings', recordings.map(r => ({ startSec: r.start / 10, endSec: r.stop / 10 })))
writeFileSync(join(out, 'report.html'), report(files, results, blocks, delays, examples, recordings))
