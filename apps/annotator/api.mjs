import { GetObjectCommand } from '@aws-sdk/client-s3'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import express from 'express'
import { Bucket, listFiles, load, prefixFor, seconds, validRows, writeRows } from './storage.mjs'

function version(rows) {
  return '"' + createHash('sha256').update(JSON.stringify(rows)).digest('hex') + '"'
}

export function createApi(client, directory, model = null, format) {
  const api = express.Router()
  let listing

  api.get('/model', async (_req, res) => {
    res.set('Cache-Control', 'no-store').json(await model)
  })

  api.use((req, res, next) => {
    const { date } = req.query
    if (typeof date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(date) ||
        !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0, 10) !== date) {
      return res.sendStatus(400)
    }
    res.locals.prefix = prefixFor(date)
    res.locals.filename = join(directory, date + '.json')
    next()
  })

  async function list(prefix) {
    const files = await listFiles(client, prefix)
    listing = { prefix, files }
    return files
  }

  api.get('/files', async (_req, res) => {
    const { prefix, filename } = res.locals
    const files = await list(prefix)
    // Lite needs the day's progress to skip completed recordings without a request per file.
    const reviews = format && Map.groupBy(load(filename, prefix, format), row => row.name)
    res.set('Cache-Control', 'no-store').json([...files.values()].map(({ name, key, duration }) => {
      if (!reviews) return { name, key, duration }
      const rows = reviews.get(key) ?? []
      return { name, key, duration, rows, etag: version(rows) }
    }))
  })

  api.param('name', async (_req, res, next, name) => {
    const { prefix } = res.locals
    const files = listing?.prefix === prefix ? listing.files : await list(prefix)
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
    const rows = load(filename, prefix, format).filter(row => row.name === recording.key)
    res.set({ ETag: version(rows), 'Cache-Control': 'no-store, no-transform' }).json(rows)
  })

  api.put('/annotations/:name', express.json({ limit: '1mb' }), (req, res) => {
    const { filename, prefix, recording } = res.locals
    if (!validRows(req.body, prefix, recording, format)) return res.sendStatus(400)

    // Keep the read/check/rename synchronous so concurrent requests cannot interleave.
    const all = load(filename, prefix, format)
    const current = all.filter(row => row.name === recording.key)
    if (req.get('if-match') !== version(current)) return res.sendStatus(412)
    const next = all.filter(row => row.name !== recording.key).concat(req.body)
    next.sort((a, b) => a.name.localeCompare(b.name) || seconds(a.start) - seconds(b.start))
    writeRows(filename, next)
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
