import { test } from 'node:test'
import assert from 'node:assert/strict'
import { once } from 'node:events'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createApi } from '../annotator/api.mjs'
import { spaces, prefixFor } from '../annotator/storage.mjs'
import { count, format, nextClip } from './src/clips.mjs'
import { levelClip } from './src/playback.mjs'
import { predict } from './src/predict.mjs'
import { trainLite } from './train.mjs'

test('playback brings soft and loud clips to the same level without boosting near-silence indefinitely', () => {
  const rate = 24000
  function tone(amplitude) {
    const samples = Float32Array.from({ length: 3 * rate }, (_, i) =>
      amplitude * Math.sin(2 * Math.PI * 440 * i / rate))
    levelClip(samples, rate)
    assert.equal(Math.abs(samples[0]), 0)
    assert.equal(Math.abs(samples.at(-1)), 0)
    return Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length)
  }
  const quiet = tone(0.002)
  assert.ok(quiet > 0.01 && quiet < 0.017)
  assert.ok(Math.abs(quiet - tone(0.9)) < 0.0001)
  assert.equal(tone(0), 0)
  assert.ok(tone(0.000001) < 0.000025)
})

test('a loud transient after silence is limited from the very first sample', () => {
  const samples = new Float32Array(72000)
  samples[60000] = -1
  levelClip(samples, 24000)
  assert.ok(samples.every(value => Math.abs(value) <= 0.08))
  assert.ok(samples[60000] < -0.07)
  assert.ok(samples.subarray(0, 60000).every(value => value === 0))
})

test('only full clips play, skipping reviews and wrapping around the day', () => {
  assert.deepEqual([2.99, 3, 8.999, 300].map(duration => count({ duration })), [0, 1, 2, 100])
  const first = { start: '00:00.00' }
  const files = [
    { duration: 7, rows: [first] }, { duration: 3, rows: [first] }, { duration: 4, rows: [] },
  ]
  assert.deepEqual(nextClip(files), { index: 0, clip: 1 })
  assert.deepEqual(nextClip(files, 0, 0), { index: 0, clip: 1 })
  files[0].rows.push({ start: '00:03.00' })
  assert.deepEqual(nextClip(files, 0, 1), { index: 2, clip: 0 })
  files[2].rows.push(first)
  assert.equal(nextClip(files), null)
  files[0].rows.shift()
  assert.deepEqual(nextClip(files, 2, 0), { index: 0, clip: 0 })
  assert.equal(nextClip([]), null)
})

test('daily reviews validate one label, reject stale writes and reload corrections', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'annotator-lite-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const date = '2027-01-01'
  const name = prefixFor(date) + 'clip.wav'
  t.mock.method(spaces, 'send', async () => ({ Contents: [{ Key: name, Size: 48000 * 7 + 44 }] }))
  const express = createRequire(new URL('../annotator/server.mjs', import.meta.url))('express')
  const server = express().use(createApi(spaces, dir, null, format)).listen(0, '127.0.0.1')
  t.after(() => server.close())
  await once(server, 'listening')
  const base = 'http://127.0.0.1:' + server.address().port
  const listing = async () => (await (await fetch(base + '/files?date=' + date)).json())[0]
  const { rows, etag } = await listing()
  assert.deepEqual(rows, [])
  const row = { name, start: '00:03.00', end: '00:06.00', labels: ['speech'] }
  function save(review, version = etag) {
    return fetch(base + '/annotations/clip.wav?date=' + date, {
      method: 'PUT', headers: { 'Content-Type': 'application/json', 'If-Match': version },
      body: JSON.stringify([review]),
    })
  }
  for (const invalid of [
    { labels: [] }, { labels: ['cough'] }, { labels: ['speech', 'activity'] },
    { start: '00:00.00', end: '00:05.00' }, { start: '00:06.00', end: '00:09.00' },
  ]) assert.equal((await save({ ...row, ...invalid })).status, 400)
  const saved = await save(row)
  assert.equal(saved.status, 204)
  assert.equal((await save(row)).status, 412)
  const updated = await listing()
  assert.deepEqual(updated.rows, [row])
  assert.equal(updated.etag, saved.headers.get('etag'))
  const correction = { ...row, labels: ['activity'] }
  assert.equal((await save(correction, updated.etag)).status, 204)
  assert.deepEqual(JSON.parse(readFileSync(join(dir, date + '.json'), 'utf8')), [correction])
})

test('only a clear, validated winner can be suggested', () => {
  const classifiers = {
    activity: { bias: 2, weights: [0] }, speech: { bias: 3, weights: [1] },
  }
  const thresholds = { activity: 0.8 }
  const model = { classifiers, thresholds }
  assert.equal(predict(null, [0]), null)
  assert.equal(predict(model, [0]), null)
  assert.equal(predict(model, [-1]), null)
  assert.equal(predict(model, [-2]), 'activity')
  thresholds.speech = 0.99
  assert.equal(predict(model, [0]), null)
  assert.equal(predict(model, [2]), 'speech')
})

test('precision and sample size are checked separately on held-out recordings', () => {
  const rows = Array.from({ length: 120 }, (_, i) => ({
    name: 'file' + Math.floor(i / 30),
    x: format.labels.map((_, j) => Number(j === i % 3)), y: format.labels[i % 3],
  }))
  assert.equal(trainLite([]).model, null)
  assert.equal(trainLite(rows.slice(0, 30)).model, null)
  assert.equal(trainLite(rows.filter((_, i) => i % 30 < 9)).model, null)
  const { model, metrics } = trainLite(rows)
  for (const label of format.labels) {
    assert.deepEqual(metrics[label], { count: 40, recordings: 4, precision: 1 })
    assert.equal(predict(model, format.labels.map(l => l === label ? 2 : 0)), label)
  }
  const noisy = rows.map(r => r.name === 'file0' && r.y === 'speech' ? { ...r, y: 'activity' } : r)
  const failed = trainLite(noisy)
  assert.ok(failed.metrics.speech.precision < 0.8)
  assert.equal(failed.model.thresholds.speech, undefined)
  assert.ok(Number.isFinite(failed.model.thresholds.no_activity))
})
