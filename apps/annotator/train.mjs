import { GetObjectCommand } from '@aws-sdk/client-s3'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { parentPort, workerData } from 'node:worker_threads'
import { train } from './model.mjs'
import { decodeWav } from './analysis/features.mjs'
import { Bucket, days, listFiles, seconds, spaces, writeRows } from './storage.mjs'
import { clipCount, clipSeconds } from './src/clips.mjs'
import { clipFeatures, featureCount, rate } from './src/frames.mjs'

async function recordingFeatures(client, file, cache, secondsPerClip) {
  const count = clipCount(file.duration, secondsPerClip)
  const id = createHash('sha256').update(file.key + ':' + file.etag).digest('hex')
  const path = join(cache, id + '.json')
  if (file.etag) {
    try {
      const rows = JSON.parse(readFileSync(path, 'utf8'))
      if (Array.isArray(rows) && rows.length === count && rows.every(row =>
        Array.isArray(row) && row.length === featureCount && row.every(Number.isFinite))) return rows
    } catch (error) {
      if (error.code !== 'ENOENT' && !(error instanceof SyntaxError)) throw error
    }
  }

  const command = new GetObjectCommand({ Bucket, Key: file.key, IfMatch: file.etag })
  const { Body } = await client.send(command)
  const pcm = decodeWav(Buffer.from(await Body.transformToByteArray()), file.key)
  if (pcm.length / rate !== file.duration) throw new Error('Recording length changed')
  const size = secondsPerClip * rate
  const rows = Array.from({ length: count }, (_, i) => clipFeatures(pcm.subarray(i * size, (i + 1) * size)))
  if (file.etag) writeRows(path, rows)
  return rows
}

export async function examples(client, directory, cache = join(dirname(directory), 'features-v1'), format) {
  const secondsPerClip = format?.clipSeconds ?? clipSeconds
  const result = []
  for (const { prefix, rows } of days(directory, format)) {
    const labeled = rows.filter(row => row.labels.length)
    if (!labeled.length) continue
    const files = await listFiles(client, prefix)
    for (const [name, reviews] of Map.groupBy(labeled, row => row.name)) {
      const file = files.get(name.slice(prefix.length))
      if (!file) throw new Error('Missing recording ' + name)
      const features = await recordingFeatures(client, file, cache, secondsPerClip)
      for (const { start, labels } of reviews) {
        const x = features[seconds(start) / secondsPerClip]
        if (!x) throw new Error('Clip outside recording ' + name)
        const y = format?.labels ? labels[0] : Number(labels.length === 1 && labels[0] === 'no_activity')
        result.push({ name, start, x, y })
      }
    }
  }
  return result
}

if (import.meta.main && parentPort) {
  const rows = await examples(spaces, workerData)
  const { model, metrics } = train(rows)
  console.log('no_activity validation', metrics, model ? { threshold: model.threshold } : 'suggestions disabled')
  parentPort.postMessage(model)
}
