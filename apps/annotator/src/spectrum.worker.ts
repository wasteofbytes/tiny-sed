import FFT from 'fft.js'
import { clipSeconds } from './clips.mjs'
import { clipFeatures, rate as recorderRate } from './frames.mjs'

const size = 1024
const fft = new FFT(size)
const frame = new Float32Array(size)
const bins = fft.createComplexArray()
const windowFn = Float32Array.from(frame, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / size))

// Interpolate the palette once, outside the FFT loop.
const stops = [
  [10, 9, 28], [26, 19, 64], [59, 33, 117], [108, 48, 153],
  [175, 55, 144], [236, 82, 102], [253, 143, 66], [255, 208, 93], [255, 250, 184],
]
const colors = new Uint8ClampedArray(256 * 4)
for (let i = 0; i < 256; i++) {
  const pos = i / 256 * (stops.length - 1)
  const n = Math.floor(pos)
  for (let c = 0; c < 3; c++) colors[i*4+c] = stops[n][c] + (stops[n+1][c] - stops[n][c]) * (pos-n)
  colors[i*4+3] = 255
}
const palette = new Uint32Array(colors.buffer)
let analyzed = false

self.onmessage = ({ data }) => {
  const { samples, rate, width, height } = data
  const pixels = new Uint32Array(width * height)
  const column = new Float32Array(size / 2)
  const scale = Math.log1p(rate / 1400)
  const edges = Array.from({ length: height + 1 }, (_, y) =>
    Math.floor(700 * Math.expm1(scale * y / height) * size / rate))
  const step = samples.length / width
  for (let x = 0; x < width; x++) {
    column.fill(0)
    // Keep short events visible even when a pixel spans many analysis windows.
    const count = Math.ceil(step / (size / 2))
    for (let j = 0; j < count; j++) {
      const offset = Math.round((x + (j + 0.5) / count) * step) - size / 2
      for (let i = 0; i < size; i++) frame[i] = (samples[offset+i] ?? 0) * windowFn[i]
      fft.realTransform(bins, frame)
      for (let i = 0; i < column.length; i++) {
        const power = bins[i*2] ** 2 + bins[i*2+1] ** 2
        if (power > column[i]) column[i] = power
      }
    }
    for (let y = 0; y < height; y++) {
      let peak = column[edges[y]]
      for (let i = edges[y]+1; i < edges[y+1]; i++) peak = Math.max(peak, column[i])
      const db = 10 * Math.log10(peak / (size / 4) ** 2)
      const level = Math.max(0, Math.min(255, Math.round((db + 104) * 5.3)))
      pixels[(height-y-1)*width+x] = palette[level]
    }
  }
  self.postMessage({ pixels, width, height }, { transfer: [pixels.buffer] })
  // Each worker handles one clip. Redrawing on resize doesn't change its features.
  if (!analyzed && rate === recorderRate && samples.length === rate * clipSeconds) {
    analyzed = true
    self.postMessage({ features: clipFeatures(samples.map((v: number) => v * 32768)) })
  }
}
