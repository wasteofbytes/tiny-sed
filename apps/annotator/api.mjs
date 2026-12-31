import { GetObjectCommand, paginateListObjectsV2 } from '@aws-sdk/client-s3'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { pipeline } from 'node:stream/promises'
import express from 'express'

const Bucket = 'sonic-edge-fra1-e720f7f4dc'
const Prefix = 'd52e282b42abc4978f0fcb17d773f4d7/2026/12/31/'

function validRows(rows, duration = Infinity) {
  return Array.isArray(rows) && rows.every(row =>
    row && typeof row.id === 'string' && row.id.length > 0 && row.id.length <= 64 &&
    typeof row.label === 'string' && row.label.trim() && row.label.length <= 120 &&
    Number.isFinite(row.start) && Number.isFinite(row.end) &&
    row.start >= 0 && row.start < row.end && row.end <= duration &&
    Object.keys(row).length === 4
  ) && new Set(rows.map(row => row.id)).size === rows.length
}

function load(filename) {
  try {
    const data = JSON.parse(readFileSync(filename, 'utf8'))
    if (!data || typeof data !== 'object' || Array.isArray(data) ||
        !Object.values(data).every(rows => validRows(rows))) throw new Error('Invalid annotations')
    return data
  } catch (error) {
    if (error.code === 'ENOENT') return {}
    throw error
  }
}

function version(rows) {
  return '"' + createHash('sha256').update(JSON.stringify(rows)).digest('hex') + '"'
}

export function createApi(client, filename) {
  const api = express.Router()
  let recordings

  async function listFiles() {
    const files = new Map()
    for await (const page of paginateListObjectsV2({ client }, { Bucket, Prefix })) {
      for (const { Key, Size } of page.Contents ?? []) {
        const name = Key.slice(Prefix.length)
        if (!Key.startsWith(Prefix) || !/^[\w.-]+\.wav$/i.test(name) || Size <= 44) continue
        // These recorders write a 44-byte WAV header and 24 kHz mono PCM16.
        files.set(name, (Size - 44) / 48000)
      }
    }
    recordings = files
    return Array.from(files, ([name, duration]) => ({ name, duration }))
  }

  api.get('/files', async (_req, res) => {
    res.json(await listFiles())
  })

  api.param('name', async (_req, res, next, name) => {
    if (!recordings) await listFiles()
    if (!recordings.has(name)) return res.sendStatus(404)
    next()
  })

  api.get('/audio/:name', async (req, res) => {
    const Range = req.get('range')
    if (Range && !/^bytes=(?:\d+-\d*|-\d+)$/.test(Range)) return res.sendStatus(416)
    const audio = await client.send(new GetObjectCommand({ Bucket, Key: Prefix + req.params.name, Range }))
    res.set({ 'Content-Type': 'audio/wav', 'Accept-Ranges': 'bytes', 'Content-Length': audio.ContentLength })
    if (audio.ContentRange) res.status(206).set('Content-Range', audio.ContentRange)
    await pipeline(audio.Body, res)
  })

  api.get('/annotations/:name', (req, res) => {
    const rows = load(filename)[Prefix + req.params.name] ?? []
    res.set({ ETag: version(rows), 'Cache-Control': 'no-store, no-transform' }).json(rows)
  })

  api.put('/annotations/:name', express.json({ limit: '1mb' }), (req, res) => {
    const { name } = req.params
    const key = Prefix + name
    if (!validRows(req.body, recordings.get(name))) return res.sendStatus(400)

    // Keep the read/check/rename synchronous so concurrent requests cannot interleave.
    const all = load(filename)
    if (req.get('if-match') !== version(all[key] ?? [])) return res.sendStatus(412)
    all[key] = req.body
    mkdirSync(dirname(filename), { recursive: true })
    writeFileSync(filename + '.tmp', JSON.stringify(all, null, 2) + '\n', { mode: 0o600 })
    renameSync(filename + '.tmp', filename)
    res.set('ETag', version(req.body)).status(204).end()
  })

  api.use((error, _req, res, next) => {
    if (res.headersSent) return next(error)
    const status = error.$metadata?.httpStatusCode
    res.sendStatus(status === 416 ? 416 : error.status ?? (status ? 502 : 500))
  })
  return api
}
