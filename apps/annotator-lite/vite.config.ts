import { resolve } from 'node:path'
import base from '../annotator/vite.config.ts'

const shared = resolve(import.meta.dirname, '../annotator')
const modules = resolve(shared, 'node_modules')
export default {
  ...base,
  resolve: {
    alias: {
      '@': resolve(shared, 'src'),
      react: resolve(modules, 'react'),
      'react-dom': resolve(modules, 'react-dom'),
      'lucide-react': resolve(modules, 'lucide-react'),
    },
  },
  server: {
    ...base.server,
    fs: {
      ...base.server?.fs,
      allow: [import.meta.dirname, resolve(shared, 'src'), modules],
    },
  },
}
