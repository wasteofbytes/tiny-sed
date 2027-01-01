import assert from 'node:assert/strict'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { readWav, rate } from './features.mjs'
import { extract, size } from './detectors.mjs'
import { intervals } from './evaluate.mjs'

// Each 3.2-second excerpt and its initial selection use zero-based 100 ms blocks.
const examples = [
  ['aa/100000.000000000-aaa70e3f503ed4f1.wav', 75, 78, '9 s example'],
  ['050000.000000000-66923d2a2787fac5.wav', 2010, 2021, 'Activity'],
  ['030500.000000000-b3b6affd9eb4b0f0.wav', 2675, 2686, 'Quiet'],
  ['040500.000000000-159acd3f7f05b1b8.wav', 1522, 1533, 'Quiet'],
  ['101000.000000000-b0d8620d5d1d561a.wav', 192, 203, 'Quiet'],
  ['aa/144000.000000000-1569dc2d9ccf3736.wav', 0, 8],
  ['aa/162000.000000000-970340f9dd914aa6.wav', 344, 362],
  ['aa/200000.000000000-8ef9050b95cd8178.wav', 117, 128],
]

function inspect(name, start, focus, label = 'Unlabeled') {
  assert.ok(focus >= start && focus < start + 32, 'Focus must be inside the audio excerpt')
  const x = readWav(new URL('../../../mm/' + name, import.meta.url))
  const duration = x.length / rate
  const bands = [], energy = []
  const {band, cv} = extract(x, (power, parts) => {
    bands.push(power.map(p=>+p.toPrecision(8)))
    energy.push(parts)
  })
  const hits = band.map((ratio,i) => Number(ratio>100 || cv[i]>1))
  const {clips, saved} = intervals(hits, 0, duration)
  const pcm = x.subarray(start * size, (start + 32) * size)
  assert.equal(pcm.length, 32 * size)
  const audio = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).toString('base64')
  console.log(name, bands.length, 'blocks and', clips.length, 'clips')
  return {name:name.split('.')[0], label, duration, bands, energy, start, focus, audio, saved, starts:clips.length}
}

const files = examples.map(items => inspect(...items))
const template = readFileSync(new URL('explain.html',import.meta.url),'utf8')
const path = process.argv[2] ?? 'data/visualizations/inside-the-trigger.html'
mkdirSync(dirname(path),{recursive:true})
writeFileSync(path,template.replace('EXAMPLE_FILES',()=>JSON.stringify(files)))
