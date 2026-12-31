import { S3Client } from '@aws-sdk/client-s3'
import express from 'express'
import { createServer } from 'node:http'
import { createApi } from './api.mjs'

const app = express()
const server = createServer(app)
const dev = process.argv.includes('--dev')
const spaces = new S3Client({
  region: 'us-east-1',
  endpoint: 'https://fra1.digitaloceanspaces.com',
  credentials: {
    accessKeyId: process.env.SPACES_ACCESS_KEY,
    secretAccessKey: process.env.SPACES_SECRET_KEY,
  },
})

app.use('/api', createApi(spaces, 'data/annotations.json'))
if (dev) {
  const { createServer: createVite } = await import('vite')
  const vite = await createVite({ server: { middlewareMode: true, hmr: { server } } })
  app.use(vite.middlewares)
} else {
  app.use(express.static('dist'))
}
const port = dev ? 5173 : 3000
server.listen(port, '127.0.0.1', () => console.log(`Listening on http://127.0.0.1:${port}`))
