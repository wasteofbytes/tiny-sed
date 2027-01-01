import { readFileSync } from 'node:fs'
import { rate } from './features.mjs'

const width = 1120
const height = 88
const fmt = x => Math.abs(x) < 1 ? x.toFixed(3) : x.toFixed(2)
const pct = r => (100 * r.activeWindows0 / r.activeTotal).toFixed(2) + '%'

function traces(f, countLimit) {
  // Peak pool for display only. Detection always uses the original time resolution.
  const heat = Buffer.alloc(width * height)
  const y = k => Math.round((height - 1) * (1 - Math.log1p(k / 24) / Math.log1p(512 / 24)))
  for (const [i, row] of f.rows.entries()) {
    const x = Math.floor(width * i / f.rows.length)
    for (let k = 1; k < 512; k++) {
      const index = y(k) * width + x
      const value = (10 * Math.log10(row.power[k - 1]) + 105) * 255 / 60
      if (value > heat[index]) heat[index] = Math.min(255, value)
    }
  }
  function line(a, low, high, threshold, color) {
    const bins = new Float64Array(Math.min(width, a.length)).fill(low)
    a.forEach((v, i) => {
      const b = Math.floor(i * bins.length / a.length)
      bins[b] = Math.max(bins[b], v)
    })
    const pos = v => Math.round(32 * (high - v) / (high - low))
    const path = Array.from(bins, (v, i) => Math.round(i * width / bins.length) + ' ' + pos(v)).join(' ')
    return `<svg viewBox="0 0 1120 34" preserveAspectRatio="none"><path fill="${color}" d="M0 34 L${path} L1120 34 Z"/>
      <path d="M0 ${pos(threshold)}h1120" stroke="#ad3721" stroke-width="1.8" stroke-dasharray="7 5"/></svg>`
  }
  const count = f.scores.values['count -70'].map(v => Math.log10(v + 1))
  return `<article><b>${f.name.slice(0, 6)} · ${f.name.startsWith('05') ? 'Activity present' : 'Background'}</b>
    <div class="plot"><small class="scale"><span>12 kHz</span><span>2 kHz</span><span>500 Hz</span><span>0 Hz</span></small>
    <canvas width="${width}" height="${height}" data-spectrum="${heat.toString('base64')}"></canvas>
    <small>Step</small>${line(f.blocks.values, -85, -20, -51, '#087c73')}
    <small>Count</small>${line(count, 0, 3.5, Math.log10(1 + countLimit), '#6152a1')}
    <small>RMS</small>${line(f.scores.values.RMS, -60, 0, -8, '#5d748d')}
    <small></small><div class="ticks">${[0, .25, .5, .75, 1].map(t => '<span>' + +(f.duration * t).toFixed(1) + ' s</span>').join('')}</div></div></article>`
}

function excerpt(wav, start) {
  const offset = 44 + 2 * Math.round(Math.max(0, start - .5) * rate)
  const clip = Buffer.concat([wav.subarray(0, 44), wav.subarray(offset, offset + 4 * rate)])
  clip.writeUInt32LE(clip.length - 8, 4)
  clip.writeUInt32LE(clip.length - 44, 40)
  return `<audio controls preload="none" aria-label="Excerpt near ${start} seconds" src="data:audio/wav;base64,${clip.toString('base64')}"></audio>`
}

export function report(files, results, blocks, delays, examples, recordings) {
  const active = files.at(-1)
  const wav = readFileSync(new URL('../../../mm/' + active.name, import.meta.url))
  const lookup = (key, ms = 100) => results.find(r => r.method === key && r.ms === ms)
  const methods = {
    'RMS': 'Raw RMS', 'level variance': 'Level variance', 'flux': 'Spectral flux',
    entropy: 'Spectral entropy', flatness: 'Spectral flatness', zcr: 'Zero crossings',
    '250–500 Hz': '250–500 Hz', '250–4000 Hz': '250–4,000 Hz', 'difference': 'First difference',
    'step': '0.5 ms step', 'filtered': '1 ms means', 'either': 'Means or first diff.', 'count -70': 'Count · −70 dBFS', 'count +20': 'Count · median +20',
  }
  const notes = [
    'Tonal energy around 305 Hz with a higher harmonic. The file starts with a signal already present.',
    'Strong tones near 470 and 940 Hz. The 1 ms means respond strongly here.',
    'Tones near 305, 610 and 915 Hz. The step score peaks in this block.',
    'A brief broadband rise spanning several bands. Both filters respond.',
    'Strong low-frequency movement. A trigger here needs review to check for rumble.',
    'A high-frequency burst around 6–7 kHz. The 1 ms means suppress it. The step detector catches it.',
  ]
  function range(t, key) {
    const delaysMs = delays.filter(d => d.sourceSec === t && d[key] !== '').map(d => d[key])
    return delaysMs.length ? Math.min(...delaysMs) + '–' + Math.max(...delaysMs) : 'Miss'
  }
  const sections = {
    files: blocks.filter(b => b.threshold === -51).map(b => `<tr><td>${b.file.slice(0,6)}</td>
      <td>${files.find(f => f.name === b.file).duration.toFixed(2)} s</td><td>${fmt(b.peak)}</td>
      <td>${b.hits} / ${b.total}</td><td>${b.firstDecision ? b.firstDecision + ' s' : '—'}</td></tr>`).join(''),
    sensitivity: blocks.filter(b => b.file === active.name).map(b => `<tr><td>${b.threshold}</td>
      <td>${blocks.filter(x => x.file !== active.name && x.threshold === b.threshold).reduce((s, x) => s + x.hits, 0)}</td>
      <td>${b.hits}</td><td><div class="bar" style="width:${b.hits / 12}%"></div></td></tr>`).join(''),
    spans: recordings.length,
    saved: recordings.reduce((s, r) => s + r.stop - r.start, 0) / 10,
    methods: Object.entries(methods).map(([key, title]) => {
      const r = lookup(key)
      return `<tr><td>${title}</td><td>${fmt(r.quietMax)}</td><td>${fmt(r.activeMax)}</td><td>${fmt(r.threshold)}</td>
        <td>${pct(r)}</td><td>${r.firstSec ? fmt(r.firstSec) : '—'}</td><td>${r.quietWindows6}</td></tr>`
    }).join(''),
    sweep: [100, 250, 500, 1000].map(ms => {
      const r = lookup('count -70', ms)
      return `<tr><td>${ms} ms</td><td>${fmt(r.threshold)}</td><td>${pct(r)}</td>
        <td>${r.quietWindows6}</td><td>${pct(lookup('count +20', ms))}</td><td>${pct(lookup('step', ms))}</td></tr>`
    }).join(''),
    charts: [active, ...files.slice(0, -1)].map(f => traces(f, lookup('count -70').threshold)).join(''),
    replays: examples.map((t, i) => `<tr><td>${t.toFixed(2)} s</td><td class="note">${notes[i]}${excerpt(wav, t)}</td>
      <td>${range(t, 'block')}</td><td>${range(t, 'count -70')}</td><td>${range(t, 'filtered')}</td></tr>`).join(''),
  }
  return readFileSync(new URL('report.html', import.meta.url), 'utf8')
    .replace(/{{(\w+)}}/g, (_, key) => sections[key])
}
