import { GetObjectCommand, paginateListObjectsV2 } from '@aws-sdk/client-s3'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import express from 'express'
import { clipSeconds, clock } from './src/clips.mjs'

const Bucket = 'sonic-edge-fra1-e720f7f4dc'
const recorder = 'd52e282b42abc4978f0fcb17d773f4d7'
const wav = /^[\w.-]+\.wav$/i

function seconds(time) {
  const [minutes, remainder] = time.split(':')
  return Number(minutes) * 60 + Number(remainder)
}

function validRows(rows, prefix, recording) {
  const seen = new Set()
  return Array.isArray(rows) && rows.every(row => {
    if (!row || Object.keys(row).length !== 4 || typeof row.name !== 'string' ||
        !row.name.startsWith(prefix) || !wav.test(row.name.slice(prefix.length)) ||
        typeof row.start !== 'string' || !Array.isArray(row.labels)) return false
    const start = seconds(row.start)
    const end = start + clipSeconds
    if (start < 0 || start % clipSeconds !== 0 || row.start !== clock(start) || row.end !== clock(end)) return false
    if (recording && (row.name !== recording.key || end > recording.duration)) return false
    const id = row.name + ':' + row.start
    if (seen.has(id)) return false
    seen.add(id)
    return row.labels.every(label => typeof label === 'string' && label && label.trim() === label && label.length <= 120) &&
      new Set(row.labels).size === row.labels.length
  })
}

function load(filename, prefix) {
  try {
    const rows = JSON.parse(readFileSync(filename, 'utf8'))
    if (!validRows(rows, prefix)) throw new Error('Invalid annotations')
    return rows
  } catch (error) {
    if (error.code === 'ENOENT') return []
    throw error
  }
}

function version(rows) {
  return '"' + createHash('sha256').update(JSON.stringify(rows)).digest('hex') + '"'
}

export function createApi(client, directory) {
  const api = express.Router()
  let listing

  api.use((req, res, next) => {
    const { date } = req.query
    if (typeof date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(date) ||
        !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0, 10) !== date) {
      return res.sendStatus(400)
    }
    res.locals.prefix = recorder + '/' + date.replaceAll('-', '/') + '/'
    res.locals.filename = join(directory, date + '.json')
    next()
  })

  async function listFiles(prefix) {
    const files = new Map()
    for await (const page of paginateListObjectsV2({ client }, { Bucket, Prefix: prefix })) {
      for (const { Key, Size } of page.Contents ?? []) {
        const name = Key.slice(prefix.length)
        if (!Key.startsWith(prefix) || !wav.test(name) || !(Size > 44)) continue
        // These recorders write a 44-byte WAV header and 24 kHz mono PCM16.
        files.set(name, { name, key: Key, duration: (Size - 44) / 48000 })
      }
    }
    listing = { prefix, files }
    return files
  }

  api.get('/files', async (_req, res) => {
    const files = await listFiles(res.locals.prefix)
    res.json([...files.values()].sort((a, b) => a.name.localeCompare(b.name)))
  })

  api.param('name', async (_req, res, next, name) => {
    const { prefix } = res.locals
    const files = listing?.prefix === prefix ? listing.files : await listFiles(prefix)
    if (!files.has(name)) return res.sendStatus(404)
    res.locals.recording = files.get(name)
    next()
  })

  api.get('/audio/:name', async (req, res) => {
    const Range = req.get('range')
    if (Range && !/^bytes=(?:\d+-\d*|-\d+)$/.test(Range)) return res.sendStatus(416)
    const controller = new AbortController()
    res.once('close', () => controller.abort())
    const command = new GetObjectCommand({ Bucket, Key: res.locals.recording.key, Range })
    const audio = await client.send(command, { abortSignal: controller.signal })
    res.set({ 'Content-Type': 'audio/wav', 'Accept-Ranges': 'bytes', 'Content-Length': audio.ContentLength })
    if (audio.ContentRange) res.status(206).set('Content-Range', audio.ContentRange)
    await pipeline(audio.Body, res, { signal: controller.signal })
  })

  api.get('/annotations/:name', (_req, res) => {
    const { filename, prefix, recording } = res.locals
    const rows = load(filename, prefix).filter(row => row.name === recording.key)
    res.set({ ETag: version(rows), 'Cache-Control': 'no-store, no-transform' }).json(rows)
  })

  api.put('/annotations/:name', express.json({ limit: '1mb' }), (req, res) => {
    const { filename, prefix, recording } = res.locals
    if (!validRows(req.body, prefix, recording)) return res.sendStatus(400)

    // Keep the read/check/rename synchronous so concurrent requests cannot interleave.
    const all = load(filename, prefix)
    const current = all.filter(row => row.name === recording.key)
    if (req.get('if-match') !== version(current)) return res.sendStatus(412)
    const next = all.filter(row => row.name !== recording.key).concat(req.body)
    next.sort((a, b) => a.name.localeCompare(b.name) || seconds(a.start) - seconds(b.start))
    mkdirSync(directory, { recursive: true })
    writeFileSync(filename + '.tmp', JSON.stringify(next, null, 2) + '\n', { mode: 0o600 })
    renameSync(filename + '.tmp', filename)
    res.set('ETag', version(next.filter(row => row.name === recording.key))).status(204).end()
  })

  api.use((error, _req, res, next) => {
    if (res.destroyed && error.name === 'AbortError') return
    if (res.headersSent) return next(error)
    const status = error.$metadata?.httpStatusCode
    res.sendStatus(status === 416 ? 416 : error.status ?? (status ? 502 : 500))
  })
  return api
}
