import { startServer } from '../annotator/server.mjs'
import { format } from './src/clips.mjs'

await startServer(import.meta.dirname, 3001, 5174, format)
