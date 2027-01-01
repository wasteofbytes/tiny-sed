import { test } from 'node:test'
import assert from 'node:assert/strict'
import { once } from 'node:events'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough, Readable } from 'node:stream'
import express from 'express'
import { S3Client } from '@aws-sdk/client-s3'
import { createApi } from './api.mjs'
import { clipCount, clock } from './src/clips.mjs'

const recorder = 'd52e282b42abc4978f0fcb17d773f4d7/'
const dec = recorder + '2026/12/31/'
const jan = recorder + '2027/01/01/'
const clip = { name: dec + 'a.wav', start: '00:00.00', end: '00:05.00', labels: ['speech', 'kettle'] }

async function fixture(t, model) {
  const dir = mkdtempSync(join(tmpdir(), 'annotator-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const client = new S3Client()
  client.send = async ({ input }) => {
    if (input.Prefix) {
      const prefix = input.Prefix
      const Contents = []
      if (prefix === dec) Contents.push({ Key: dec + 'b.wav', Size: 48000 * 12 + 44 })
      if (prefix === dec || prefix === jan) Contents.push(
        { Key: prefix + 'a.wav', Size: 48000 * 300 + 44 },
        { Key: prefix + 'private.txt', Size: 200 },
        { Key: prefix + 'nested/c.wav', Size: 200 },
        { Key: 'outside.wav', Size: 48044 }
      )
      return { Contents }
    }
    assert.equal(input.Key, jan + 'a.wav')
    assert.equal(input.Range, 'bytes=0-3')
    return { Body: Readable.from('RIFF'), ContentLength: 4, ContentRange: 'bytes 0-3/48044' }
  }

  async function start() {
    const server = express().use(createApi(client, dir, model)).listen(0, '127.0.0.1')
    await new Promise(resolve => server.once('listening', resolve))
    t.after(() => server.close())
    return 'http://127.0.0.1:' + server.address().port
  }
  return { base: await start(), start, client, file: join(dir, '2026-12-31.json') }
}

function put(url, rows, etag) {
  return fetch(url, {
    method: 'PUT', headers: { 'Content-Type': 'application/json', 'If-Match': etag },
    body: JSON.stringify(rows),
  })
}

test('only full clips are offered with recording-relative times', () => {
  assert.deepEqual([300, 12, 4.999, 5].map(duration => clipCount(duration)), [60, 2, 0, 1])
  assert.deepEqual([0, 55, 60, 190, 195].map(clock), ['00:00.00', '00:55.00', '01:00.00', '03:10.00', '03:15.00'])
})

test('only listed recordings on the requested calendar date can be read', async t => {
  const { base } = await fixture(t)
  for (const query of ['', '?date=2026-02-29', '?date=2026-13-01', '?date=../file', '?date=2026-12-31&date=2027-01-01']) {
    assert.equal((await fetch(base + '/files' + query)).status, 400)
  }
  assert.deepEqual(await (await fetch(base + '/files?date=2026-12-30')).json(), [])
  assert.deepEqual(await (await fetch(base + '/files?date=2026-12-31')).json(), [
    { name: 'a.wav', key: dec + 'a.wav', duration: 300 },
    { name: 'b.wav', key: dec + 'b.wav', duration: 12 },
  ])
  for (const path of ['/audio/outside.wav', '/annotations/..%2Fa.wav', '/audio/b.wav', '/annotations/b.wav']) {
    assert.equal((await fetch(base + path + '?date=2027-01-01')).status, 404)
  }
  const audio = await fetch(base + '/audio/a.wav?date=2027-01-01', { headers: { Range: 'bytes=0-3' } })
  assert.equal(audio.status, 206)
  assert.equal(await audio.text(), 'RIFF')
})

test('switching away during playback cancels the recording download', async t => {
  const { base, client } = await fixture(t)
  await fetch(base + '/files?date=2026-12-31')
  let signal
  client.send = async (_, { abortSignal }) => {
    signal = abortSignal
    const body = new PassThrough()
    body.write('RIFF')
    return { Body: body, ContentLength: 48044 }
  }
  const audio = await fetch(base + '/audio/a.wav?date=2026-12-31')
  const stopped = once(signal, 'abort', { signal: AbortSignal.timeout(2000) })
  await audio.body.cancel()
  await stopped
})

test('rejects invalid labels, timestamps, duplicate reviews and incomplete clips', async t => {
  const { base } = await fixture(t)
  const url = base + '/annotations/a.wav?date=2026-12-31'
  const etag = (await fetch(url)).headers.get('etag')
  for (const invalid of [
    { start: 0 }, { start: '00:00' }, { end: '00:04.99' }, { start: '00:01.00', end: '00:06.00' },
    { start: '00:60.00', end: '01:05.00' }, { start: '05:00.00', end: '05:05.00' },
    { name: dec + 'b.wav' }, { name: jan + 'a.wav' }, { labels: 'rain' }, { labels: [' '] },
    { labels: [1] }, { labels: ['rain', 'rain'] }, { id: 'legacy' },
  ]) {
    assert.equal((await put(url, [{ ...clip, ...invalid }], etag)).status, 400)
  }
  assert.equal((await put(url, [clip, clip], etag)).status, 400)
  const tail = { ...clip, name: dec + 'b.wav', start: '00:10.00', end: '00:15.00' }
  assert.equal((await put(base + '/annotations/b.wav?date=2026-12-31', [tail], etag)).status, 400)
})

test('daily JSON keeps sorted reviews across recordings, dates and restarts', async t => {
  const { base, start, file } = await fixture(t)
  const path = '/annotations/a.wav?date=2026-12-31'
  const other = base + '/annotations/b.wav?date=2026-12-31'
  const tomorrow = base + '/annotations/a.wav?date=2027-01-01'
  const first = await fetch(base + path)
  assert.deepEqual(await first.json(), [])
  const etag = first.headers.get('etag')
  const b = { ...clip, name: dec + 'b.wav' }
  const empty = { ...clip, start: '03:10.00', end: '03:15.00', labels: [] }
  assert.equal((await put(other, [b], etag)).status, 204)
  const saved = await put(base + path, [empty, clip], etag)
  assert.equal(saved.status, 204)
  assert.equal((await put(base + path, [], etag)).status, 412)
  assert.deepEqual(await (await fetch(tomorrow)).json(), [])
  assert.equal((await put(tomorrow, [{ ...clip, name: jan + 'a.wav' }], etag)).status, 204)
  assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')), [clip, empty, b])
  const reloaded = await fetch(await start() + path)
  assert.equal(reloaded.headers.get('etag'), saved.headers.get('etag'))
  assert.deepEqual(await reloaded.json(), [clip, empty])
  assert.equal((await put(base + path, [], saved.headers.get('etag'))).status, 204)
  assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')), [b])

  for (const broken of ['{', '{}', '[{"name":"bad"}]']) {
    writeFileSync(file, broken)
    assert.equal((await put(base + path, [], etag)).status, 500)
    assert.equal(readFileSync(file, 'utf8'), broken)
  }
})

test('the model is optional and training does not block manual review', async t => {
  const { promise, resolve } = Promise.withResolvers()
  const { base } = await fixture(t, promise)
  const pending = fetch(base + '/model')
  const review = await fetch(base + '/annotations/a.wav?date=2026-12-31')
  assert.equal((await put(review.url, [clip], review.headers.get('etag'))).status, 204)
  const model = { weights: [1], bias: 0, threshold: 0.9 }
  resolve(model)
  const response = await pending
  assert.equal(response.headers.get('cache-control'), 'no-store')
  assert.deepEqual(await response.json(), model)
  const disabled = await fixture(t)
  assert.equal(await (await fetch(disabled.base + '/model')).json(), null)
})
