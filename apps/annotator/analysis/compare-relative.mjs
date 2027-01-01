import assert from 'node:assert/strict'
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { frames, hop, rate, readWav, stepPower } from './features.mjs'
import { relativeRise, relativeTrigger } from './relative.mjs'

const out = process.argv[2] ?? 'data/relative-results'
mkdirSync(out, { recursive: true })
const summary = [], recordings = [], decisions = []

function detect(samples, trigger) {
  const hits = []
  for (let end = 2400; end <= samples.length; end += 2400)
    hits.push(trigger(samples.subarray(end - 2400, end)))
  return hits
}

function countVariance(samples) {
  const counts = frames(samples).map(r => r.counts['+20'])
  return Array.from({ length: Math.floor(samples.length / 2400) }, (_, i) => {
    const end = Math.floor((i + 1) * 2400 / hop) - 1
    if (end < 45) return false
    const a = counts.slice(end - 45, end)
    const mean = a.reduce((s, x) => s + x, 0) / 45
    return a.reduce((s, x) => s + (x - mean) ** 2, 0) / 45 > 100
  })
}

function compare(file, samples) {
  const seconds = samples.length / rate
  function evaluate(method, hits, offset = 0) {
    const clips = []
    let blocks = 0
    for (let i = 0; i < hits.length; i++) {
      if (!hits[i]) continue
      blocks++
      if (!clips.length || i >= clips.at(-1).stop) clips.push({ start: i })
      clips.at(-1).stop = i + 11
    }
    let saved = 0
    for (const { start, stop } of clips) {
      const end = Math.min(stop / 10 + offset, seconds)
      saved += end - start / 10 - offset
      if (method === 'difference x3')
        recordings.push([file, start / 10, (start + 1) / 10, end])
    }
    summary.push([file, method, seconds, blocks, clips.length, saved.toFixed(2),
      (100 * saved / seconds).toFixed(2), clips.length ? ((clips[0].start + 1) / 10 + offset).toFixed(2) : ''])
  }
  const main = detect(samples, relativeTrigger())
  evaluate('difference x3', main)
  main.forEach((v, i) => { if (v) decisions.push([file, i / 10, (i + 1) / 10]) })
  for (const factor of [2, 4, 6]) evaluate('difference x' + factor, detect(samples, relativeTrigger(factor)))
  const raw = relativeRise(3), step = relativeRise(12)
  evaluate('raw x3', detect(samples, x => raw(x.reduce((s, a) => s + a * a, 0))))
  evaluate('step x12', detect(samples, x => step(stepPower(x, 0, x.length))))
  evaluate('bin variance', countVariance(samples))

  for (let ms = 10; ms < 100; ms += 10)
    evaluate('offset ' + ms + ' ms', detect(samples.subarray(ms * 24), relativeTrigger()), ms / 1000)
  const scaled = new Float64Array(samples.length)
  for (const gain of [0.125, 0.5, 2, 8]) {
    for (let i = 0; i < samples.length; i++) scaled[i] = gain * samples[i]
    assert.deepEqual(detect(scaled, relativeTrigger()), main)
  }
  // Separate gain alone from quantization, clipping, and changes in frequency response.
  for (const gain of [0.125, 8]) {
    const pcm = samples.map(x => Math.max(-32768, Math.min(32767, Math.round(x * gain))))
    evaluate('PCM gain ' + gain, detect(pcm, relativeTrigger()))
  }
  for (const high of [0.25, 4]) {
    let low = samples[0]
    for (let i = 0; i < samples.length; i++) {
      const x = samples[i]
      low += 0.25 * (x - low)
      scaled[i] = low + high * (x - low)
    }
    evaluate('high residual x' + high, detect(scaled, relativeTrigger()))
  }
}

for (const dir of ['', 'aa/']) {
  const base = new URL('../../../mm/' + dir, import.meta.url)
  for (const name of readdirSync(base).filter(f => f.endsWith('.wav')).sort()) {
    if (!/^[\w.-]+$/.test(name)) throw new Error('Unexpected recorder filename')
    compare(dir + name, readWav(new URL(name, base)))
  }
}
function csv(name, header, rows) {
  writeFileSync(join(out, name + '.csv'), [header, ...rows.map(r => r.join(',')), ''].join('\n'))
}
csv('comparison', 'file,method,duration_s,positive_blocks,starts,saved_s,saved_percent,first_trigger_s', summary)
csv('recordings', 'file,start_s,first_trigger_s,end_s', recordings)
csv('triggers', 'file,start_s,decision_s', decisions)
