import assert from 'node:assert/strict'
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { rate, readWav } from './features.mjs'
import { extract } from './detectors.mjs'
import { intervals, trialScore } from './evaluate.mjs'
import { trials, nuisance, segment } from './trials.mjs'

const out = process.argv[2] ?? 'data/band-comparison'
mkdirSync(out, { recursive: true })
const files = {}, totals = [], clips = [], removed = [], events = [], noise = []
const round = x => +x.toFixed(3)

// Use the same input blocks for both runs. Only the combined decision sees CV.
function decisions(x) {
  const { band, cv } = extract(x)
  const power = band.map(v => Number(v > 100))
  const combined = power.map((hit, i) => Number(hit || cv[i] > 1))
  return { power, combined }
}

for (const dir of ['', 'aa/']) {
  const base = new URL('../../../mm/' + dir, import.meta.url)
  for (const name of readdirSync(base).sort()) {
    if (!/^\d{6}\.\d+-[a-f0-9]+\.wav$/.test(name)) continue
    const file = dir + name
    const x = readWav(new URL(name, base))
    const duration = x.length / rate
    const { power, combined } = decisions(x)
    if (!dir) files[name.slice(0, 6)] = x
    const kept = intervals(power, 0, duration)
    const original = intervals(combined, 0, duration)
    for (const [method, result] of [['power', kept], ['combined', original]]) {
      for (const c of result.clips) clips.push([file, method, c.start, round(c.start + .1), c.end])
    }

    // A missing trigger may still be covered by another trigger's release.
    let lost = 0, touched = 0
    for (const c of original.clips) {
      let cursor = c.start
      const before = lost
      function gap(end) {
        if (end <= cursor) return
        removed.push([file, cursor, end, round(end - cursor)])
        lost += end - cursor
      }
      for (const k of kept.clips) {
        if (k.end <= cursor || k.start >= c.end) continue
        gap(k.start)
        cursor = k.end
      }
      gap(c.end)
      if (lost > before) touched++
    }
    assert.ok(Math.abs(original.saved - kept.saved - lost) < 1e-6)
    const first = r => r.clips.length ? round(r.clips[0].start + .1) : ''
    totals.push([file, duration, round(kept.saved), round(original.saved), round(lost),
      round(kept.pct), round(original.pct), kept.hits, original.hits, kept.clips.length,
      original.clips.length, first(kept), first(original), touched])
  }
}
function csv(name, header, rows) {
  writeFileSync(join(out, name + '.csv'), [header, ...rows.map(r => r.join(',')), ''].join('\n'))
}
csv('files', 'file,duration_s,power_s,combined_s,removed_s,power_pct,combined_pct,power_hits,combined_hits,power_starts,combined_starts,power_first_s,combined_first_s,combined_clips_affected', totals)
csv('recordings', 'file,method,start_s,first_trigger_s,end_s', clips)
csv('removed', 'file,start_s,end_s,duration_s', removed)

for (const id of ['030500', '040500', '101000']) {
  for (const t of trials(files[id], files['050000'])) {
    const control = decisions(t.control)
    for (const v of t.variants) {
      const mix = decisions(v.mix)
      const a = trialScore(mix.power, control.power, t.onset, 0)
      const b = trialScore(mix.combined, control.combined, t.onset, 0)
      events.push([id,t.source,t.onset,t.hum,v.gain,a.delay,b.delay])
    }
  }
  for (const seed of [33, 34, 35, 36]) {
    for (const [condition, x] of nuisance(segment(files[id], 8, seed))) {
      const { power, combined } = decisions(x)
      noise.push([id,seed,condition,round(intervals(power,0).saved),round(intervals(combined,0).saved)])
    }
  }
}
assert.equal(events.length, 864)
assert.equal(noise.length, 96)
csv('events','background,source,onset_ms,hum_hz,gain,power_delay_ms,combined_delay_ms',events)
csv('noise','background,seed,condition,power_s,combined_s',noise)
