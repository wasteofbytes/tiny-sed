import { spaces } from './storage.mjs'
import express from 'express'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'
import { createApi } from './api.mjs'

export async function startServer(root, productionPort, devPort, format) {
  const app = express()
  const server = createServer(app)
  const dev = process.argv.includes('--dev')
  const directory = join(root, 'data/annotations')
  const model = new Promise((resolve, reject) => {
    const worker = new Worker(join(root, 'train.mjs'), { workerData: directory })
    worker.once('message', resolve)
    worker.once('error', reject)
    worker.once('exit', () => resolve(null))
  }).catch(error => {
    console.error('Suggestions disabled, training failed', error.message)
    return null
  })
  app.use('/api', createApi(spaces, directory, model, format))
  if (dev) {
    const { createServer: createVite } = await import('vite')
    const vite = await createVite({ root, server: { middlewareMode: true, ws: { server } } })
    app.use(vite.middlewares)
  } else {
    app.use(express.static(join(root, 'dist')))
  }
  const port = dev ? devPort : productionPort
  server.listen(port, '127.0.0.1', () => console.log(`Listening on http://127.0.0.1:${port}`))
}

if (import.meta.main) await startServer(import.meta.dirname, 3000, 5173)
