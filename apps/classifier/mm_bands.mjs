// Use the same block and FFT alignment as the MM whole-recording viewer.
import { readWav, hop, rate } from '../annotator/analysis/features.mjs'
import { extract, size } from '../annotator/analysis/detectors.mjs'
import { intervals } from '../annotator/analysis/evaluate.mjs'
import { readdirSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../mm/', import.meta.url))
const original = 'bb/074000.000000000-d9ed4dc3a4f42e98.wav'
for (const name of readdirSync(root, {recursive:true}).filter(p => p.endsWith('.wav')).sort()) {
  const pcm = readWav(join(root, name))
  const start = name === original ? pcm.length % size : 0
  const offset = name === original ? (pcm.length - start - 600 * size) % hop : 0
  const power = []
  const { band } = extract(pcm.subarray(start), p => power.push(p), offset)
  const { clips } = intervals(band, 100)
  const keep = Array(band.length).fill(false)
  for (const clip of clips) keep.fill(true, Math.round(clip.start * 10), Math.round(clip.end * 10))
  console.log(JSON.stringify({name, start:start/rate, offset, power, hit:band.map(r => r > 100), keep}))
}
