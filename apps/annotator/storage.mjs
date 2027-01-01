import { paginateListObjectsV2, S3Client } from '@aws-sdk/client-s3'
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { clipSeconds, clock } from './src/clips.mjs'

export const spaces = new S3Client({
  region: 'us-east-1',
  endpoint: 'https://fra1.digitaloceanspaces.com',
  credentials: {
    accessKeyId: process.env.SPACES_ACCESS_KEY,
    secretAccessKey: process.env.SPACES_SECRET_KEY,
  },
})

export const Bucket = 'sonic-edge-fra1-e720f7f4dc'
const recorder = 'd52e282b42abc4978f0fcb17d773f4d7'
const wav = /^[\w.-]+\.wav$/i

export function seconds(time) {
  const [minutes, remainder] = time.split(':')
  return Number(minutes) * 60 + Number(remainder)
}

export function validRows(rows, prefix, recording, format) {
  const duration = format?.clipSeconds ?? clipSeconds
  const seen = new Set()
  return Array.isArray(rows) && rows.every(row => {
    if (!row || Object.keys(row).length !== 4 || typeof row.name !== 'string' ||
        !row.name.startsWith(prefix) || !wav.test(row.name.slice(prefix.length)) ||
        typeof row.start !== 'string' || !Array.isArray(row.labels)) return false
    const start = seconds(row.start)
    const end = start + duration
    if (start < 0 || start % duration !== 0 || row.start !== clock(start) || row.end !== clock(end)) return false
    if (recording && (row.name !== recording.key || end > recording.duration)) return false
    if (format?.labels && (row.labels.length !== 1 || !format.labels.includes(row.labels[0]))) return false
    const id = row.name + ':' + row.start
    if (seen.has(id)) return false
    seen.add(id)
    return row.labels.every(label => typeof label === 'string' && label && label.trim() === label && label.length <= 120) &&
      new Set(row.labels).size === row.labels.length
  })
}

export function load(filename, prefix, format) {
  try {
    const rows = JSON.parse(readFileSync(filename, 'utf8'))
    if (!validRows(rows, prefix, undefined, format)) throw new Error('Invalid annotations')
    return rows
  } catch (error) {
    if (error.code === 'ENOENT') return []
    throw error
  }
}

export function prefixFor(date) {
  return recorder + '/' + date.replaceAll('-', '/') + '/'
}

export function* days(directory, format) {
  if (!existsSync(directory)) return
  for (const file of readdirSync(directory).sort()) {
    if (!/^\d{4}-\d{2}-\d{2}\.json$/.test(file)) continue
    const filename = join(directory, file)
    const prefix = prefixFor(file.slice(0, 10))
    yield { filename, prefix, rows: load(filename, prefix, format) }
  }
}

export function writeRows(filename, rows) {
  mkdirSync(dirname(filename), { recursive: true })
  writeFileSync(filename + '.tmp', JSON.stringify(rows, null, 2) + '\n', { mode: 0o600 })
  renameSync(filename + '.tmp', filename)
}

export async function listFiles(client, prefix) {
  const files = new Map()
  for await (const page of paginateListObjectsV2({ client }, { Bucket, Prefix: prefix })) {
    for (const { Key, Size, ETag } of page.Contents ?? []) {
      const name = Key.slice(prefix.length)
      if (!Key.startsWith(prefix) || !wav.test(name) || !(Size > 44)) continue
      // These recorders write a 44-byte WAV header and 24 kHz mono PCM16.
      files.set(name, { name, key: Key, etag: ETag, duration: (Size - 44) / 48000 })
    }
  }
  return new Map([...files].sort(([a], [b]) => a.localeCompare(b)))
}
