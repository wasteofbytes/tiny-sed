import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import express from 'express'
import { S3Client } from '@aws-sdk/client-s3'
import { createApi } from './api.mjs'

test('only listed recordings can be streamed or annotated', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'annotator-'))
  const file = join(dir, 'annotations.json')
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const client = new S3Client()
  const prefix = 'd52e282b42abc4978f0fcb17d773f4d7/2026/12/31/'
  client.send = async ({ input }) => {
    if (input.Prefix) {
      assert.equal(input.Prefix, prefix)
      return { Contents: [
        { Key: prefix + 'clip.wav', Size: 48044 },
        { Key: prefix + 'private.txt', Size: 200 },
        { Key: 'outside.wav', Size: 48044 },
      ] }
    }
    assert.equal(input.Key, prefix + 'clip.wav')
    assert.equal(input.Range, 'bytes=0-3')
    return { Body: Readable.from('RIFF'), ContentLength: 4, ContentRange: 'bytes 0-3/48044' }
  }

  async function start() {
    const server = express().use(createApi(client, file)).listen(0, '127.0.0.1')
    await new Promise(resolve => server.once('listening', resolve))
    t.after(() => server.close())
    return 'http://127.0.0.1:' + server.address().port
  }
  const base = await start()
  assert.deepEqual(await (await fetch(base + '/files')).json(), [{ name: 'clip.wav', duration: 1 }])
  assert.equal((await fetch(base + '/audio/outside.wav')).status, 404)
  assert.equal((await fetch(base + '/annotations/..%2Fclip.wav')).status, 404)
  const audio = await fetch(base + '/audio/clip.wav', { headers: { Range: 'bytes=0-3' } })
  assert.equal(audio.status, 206)
  assert.equal(await audio.text(), 'RIFF')

  const path = '/annotations/clip.wav'
  const first = await fetch(base + path)
  assert.deepEqual(await first.json(), [])
  const put = (rows, etag = first.headers.get('etag')) => fetch(base + path, {
    method: 'PUT', headers: { 'Content-Type': 'application/json', 'If-Match': etag },
    body: JSON.stringify(rows),
  })
  const a = { id: 'a', start: 0.1, end: 0.5, label: 'Rain' }
  const b = { id: 'b', start: 0.4, end: 1, label: 'Car' }
  for (const invalid of [{ start: -1 }, { start: 0.5 }, { end: 2 }, { label: ' ' }]) {
    assert.equal((await put([{ ...a, ...invalid }])).status, 400)
  }
  assert.equal((await put([a, a])).status, 400)
  const saved = await put([a, b])
  assert.equal(saved.status, 204)
  assert.equal((await put([])).status, 412)
  const reloaded = await fetch(await start() + path)
  assert.deepEqual(await reloaded.json(), [a, b])
  assert.equal((await put([b], saved.headers.get('etag'))).status, 204)

  writeFileSync(file, '{')
  assert.equal((await put([])).status, 500)
  assert.equal(readFileSync(file, 'utf8'), '{')
})
