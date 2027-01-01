import { spaces } from './storage.mjs'
import express from 'express'
import { createServer } from 'node:http'
import { Worker } from 'node:worker_threads'
import { createApi } from './api.mjs'

const app = express()
const server = createServer(app)
const dev = process.argv.includes('--dev')
const directory = 'data/annotations'
const model = new Promise((resolve, reject) => {
  const worker = new Worker(new URL('./train.mjs', import.meta.url), { workerData: directory })
  worker.once('message', resolve)
  worker.once('error', reject)
  worker.once('exit', () => resolve(null))
}).catch(error => {
  console.error('Suggestions disabled, training failed', error.message)
  return null
})
app.use('/api', createApi(spaces, directory, model))
if (dev) {
  const { createServer: createVite } = await import('vite')
  const vite = await createVite({ server: { middlewareMode: true, ws: { server } } })
  app.use(vite.middlewares)
} else {
  app.use(express.static('dist'))
}
const port = dev ? 5173 : 3000
server.listen(port, '127.0.0.1', () => console.log(`Listening on http://127.0.0.1:${port}`))
