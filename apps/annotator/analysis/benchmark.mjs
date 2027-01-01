import { mkdirSync, readdirSync } from 'node:fs'
import { readWav, rate } from './features.mjs'
import { extract, size } from './detectors.mjs'
import { summarize } from './summarize.mjs'
import { scale } from './evaluate.mjs'
import { trials, nuisance, segment } from './trials.mjs'
import { relativeTrigger } from './relative.mjs'
import assert from 'node:assert/strict'

const out = process.argv[2] ?? 'data/benchmark'
mkdirSync(out, { recursive: true })
const files = {}
const quiet = ['030500','040500','101000']
const expected = {'': [...quiet,'050000'], 'aa/': ['100000','162000','200000']}
for (const dir of ['', 'aa/']) {
  const root = new URL('../../../mm/' + dir, import.meta.url)
  for (const name of readdirSync(root).sort()) {
    if (!/^\d{6}\.\d+-[a-f0-9]+\.wav$/.test(name)) continue
    const id = name.slice(0,6)
    if (!expected[dir].includes(id)) continue
    assert.ok(!files[id], 'Duplicate source for ' + id)
    const x = readWav(new URL(name, root))
    const scores = extract(x)
    const trigger = relativeTrigger()
    for (const [j, value] of scores.dQ.entries())
      assert.equal(value > 3, trigger(x.subarray(j * size, (j + 1) * size)))
    files[id] = { name: dir + name, duration: x.length / rate, scores, x }
  }
}
for (const id of Object.values(expected).flat()) assert.ok(files[id], 'Missing source ' + id)
assert.ok(files['050000'].duration >= 292.95, 'Missing the last replay excerpt')
for (const id of quiet) assert.ok(files[id].duration >= 8, 'Need eight seconds for stress tests')
const examples = [], negatives = [], offsets = []
for (const id of quiet) {
  console.log('Checking block alignment and replaying excerpts over', id)
  for (let ms = 10; ms < 100; ms += 10) {
    const x = files[id].x.subarray(ms * rate / 1000)
    offsets.push({id, ms, duration:x.length / rate, scores:extract(x)})
  }
  for (const t of trials(files[id].x, files['050000'].x)) {
    const control = extract(t.control)
    for (const { mix, gain } of t.variants)
      examples.push({ id, source:t.source, onset:t.onset, hum:t.hum, gain, control, scores:extract(mix) })
  }
  for (const seed of [33, 34, 35, 36]) {
    const background = segment(files[id].x, 8, seed)
    const control = extract(background)
    for (const [condition, x] of nuisance(background))
      negatives.push({id, seed, condition, control, scores:extract(x)})
  }
}

assert.equal(examples.length, 864)
assert.equal(negatives.length, 96)
const stress = []
const scenarios = [{gain:.125},{gain:.5},{gain:2},{gain:8},{pcm:.125},{pcm:8},{high:.25},{high:4}]
for (const [id, file] of Object.entries(files)) {
  console.log('Checking gain, PCM and response for', id)
  for (const scenario of scenarios) {
    const scores = extract(scale(file.x, scenario))
    const [[type, value]] = Object.entries(scenario)
    stress.push({id, condition:type + ' x' + value, scores})
  }
  delete file.x
}
summarize({files, quiet, examples, negatives, stress, offsets},out)
