import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { S3Client } from '@aws-sdk/client-s3'
import { migrate } from './migrate.mjs'
import { train } from './model.mjs'
import { examples } from './train.mjs'
import { prefixFor } from './storage.mjs'
import { clipSeconds, clock } from './src/clips.mjs'
import { clipFeatures, rate } from './src/frames.mjs'
import { predict } from './src/predict.mjs'

const date = '2027-01-01'
const name = prefixFor(date) + 'clip.wav'
function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'predictions-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, date + '.json')
  const save = labels => writeFileSync(file, JSON.stringify(labels.map((values, i) => ({
    name, start: clock(i * clipSeconds), end: clock((i + 1) * clipSeconds), labels: values,
  }))))
  return { dir, file, save }
}

test('migration keeps event labels and empty reviews and is repeatable', t => {
  const { dir, file, save } = fixture(t)
  save([['noise'], ['silence'], ['noise', 'silence'], ['noise', 'cough', 'speech'], ['silence', 'movement'], [], ['no_activity']])
  migrate(dir)
  const first = readFileSync(file, 'utf8')
  assert.deepEqual(JSON.parse(first).map(row => row.labels), [
    ['no_activity'], ['no_activity'], ['no_activity'], ['cough', 'speech'], ['movement'], [], ['no_activity'],
  ])
  migrate(dir)
  assert.equal(readFileSync(file, 'utf8'), first)
})

test('later reviews reuse cached audio features and changed WAVs invalidate them', async t => {
  const { dir, save } = fixture(t)
  const cache = join(dir, 'cache')
  const pcm = new Int16Array(2 * clipSeconds * rate)
  for (let i = pcm.length / 2; i < pcm.length; i++) pcm[i] = Math.round(5000 * Math.sin(i / 10))
  const wav = Buffer.alloc(44 + pcm.byteLength)
  wav.write('RIFF')
  wav.writeUInt32LE(wav.length - 8, 4)
  wav.write('WAVEfmt ', 8)
  wav.writeUInt32LE(16, 16)
  wav.writeUInt16LE(1, 20)
  wav.writeUInt16LE(1, 22)
  wav.writeUInt32LE(rate, 24)
  wav.writeUInt32LE(rate * 2, 28)
  wav.writeUInt16LE(2, 32)
  wav.writeUInt16LE(16, 34)
  wav.write('data', 36)
  wav.writeUInt32LE(pcm.byteLength, 40)
  Buffer.from(pcm.buffer).copy(wav, 44)

  const client = new S3Client()
  let downloads = 0, etag = 'original'
  client.send = async ({ input }) => {
    if (input.Prefix) return { Contents: [{ Key: name, Size: wav.length, ETag: etag }] }
    assert.equal(input.Key, name)
    assert.equal(input.IfMatch, etag)
    downloads++
    return { Body: { transformToByteArray: async () => wav } }
  }
  save([[], ['speech']])
  const first = await examples(client, dir, cache)
  assert.deepEqual(first.map(row => row.y), [0])
  assert.deepEqual(first[0].x, clipFeatures(pcm.subarray(clipSeconds * rate)))
  save([['no_activity'], ['cough', 'no_activity']])
  const updated = await examples(client, dir, cache)
  assert.deepEqual(updated.map(row => row.y), [1, 0])
  assert.ok(updated[0].x.every(Number.isFinite))
  assert.deepEqual(updated[1].x, first[0].x)
  assert.equal(downloads, 1)
  etag = 'replaced'
  await examples(client, dir, cache)
  assert.equal(downloads, 2)
  client.send = async () => ({ Contents: [] })
  await assert.rejects(examples(client, dir, cache), /Missing recording/)
})

test('validation holds out whole recordings and disables unreliable or sparse predictions', () => {
  const rows = Array.from({ length: 80 }, (_, i) => ({
    name: 'file' + Math.floor(i / 20), start: clock(i * clipSeconds), x: Array(4).fill(i % 2), y: i % 2,
  }))
  const { model, metrics } = train(rows)
  assert.equal(metrics.precision, 1)
  assert.equal(metrics.recall, 1)
  assert.equal(metrics.coverage, 0.5)
  assert.equal(metrics.recordings, 4)
  assert.deepEqual(predict(model, rows[1].x), ['no_activity'])
  assert.deepEqual(predict(model, rows[0].x), [])
  assert.deepEqual(predict(null, rows[1].x), [])
  assert.equal(train([]).model, null)
  assert.equal(train(rows.filter(r => r.y)).model, null)
  assert.equal(train(rows.filter((_, i) => i % 20 < 8)).model, null)
  const failed = train(rows.map(r => r.name === 'file0' ? { ...r, y: 0 } : r))
  assert.equal(failed.model, null)
  assert.equal(failed.metrics.mistakes.length, 10)
  assert.ok(failed.metrics.mistakes.every(id => id.startsWith('file0 ')))
})
