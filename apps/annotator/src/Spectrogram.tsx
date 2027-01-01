import { useEffect, useRef, useState } from 'react'
import { LoaderCircle } from 'lucide-react'
import { clipSeconds as defaultSeconds, clock } from './clips.mjs'

type Props = {
  buffer?: AudioBuffer, start: number, position: number, clipSeconds?: number,
  onFeatures: (features: { start: number, values: number[] }) => void,
}

export default function Spectrogram({ buffer, start, position, onFeatures, clipSeconds = defaultSeconds }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!buffer) return
    const el = canvas.current!
    const fft = new Worker(new URL('./spectrum.worker.ts', import.meta.url), { type: 'module' })
    const rate = buffer.sampleRate
    const samples = buffer.getChannelData(0).slice(start * rate, (start + clipSeconds) * rate)
    fft.onerror = () => setFailed(true)
    fft.onmessage = ({ data }) => {
      if (data.features) {
        onFeatures({ start, values: data.features })
        return
      }
      el.width = data.width
      el.height = data.height
      const pixels = new Uint8ClampedArray(data.pixels.buffer as ArrayBuffer)
      el.getContext('2d')!.putImageData(new ImageData(pixels, data.width, data.height), 0, 0)
      setReady(true)
    }
    const observer = new ResizeObserver(([{ contentRect }]) => {
      const ratio = Math.min(devicePixelRatio, 2)
      const width = Math.round(contentRect.width * ratio)
      const height = Math.round(contentRect.height * ratio)
      if (width && height) fft.postMessage({ samples, rate, width, height, clipSeconds })
    })
    observer.observe(el)
    return () => {
      observer.disconnect()
      fft.terminate()
    }
  }, [buffer, start, onFeatures, clipSeconds])

  return <div className="spectrum">
    <div className="plot">
      <canvas ref={canvas} role="img" aria-label={`Spectrogram from ${clock(start)} to ${clock(start + clipSeconds)}, frequency increases upward`} />
      {[0, 500, 1000, 2000, 4000, 8000, 12000].map(hz =>
        <div key={hz} className="frequency" style={{ bottom: Math.log1p(hz/700)/Math.log1p(12000/700)*100+'%' }}>
          <span>{hz >= 1000 ? hz/1000 + ' kHz' : hz + ' Hz'}</span>
        </div>)}
      {Array.from({ length: clipSeconds + 1 }, (_, i) =>
        <div key={i} className="tick" style={{ left: i / clipSeconds * 100 + '%' }}>
          <span>{clock(start + i).slice(0, -3)}</span>
        </div>)}
      {failed || !ready ?
        <div className="loading">{failed ? 'Unable to draw spectrogram' : <><LoaderCircle className="size-4 animate-spin"/> Loading spectrogram…</>}</div> :
        <div className="playhead" style={{ left: (position - start) / clipSeconds * 100 + '%' }}/>}
    </div>
  </div>
}
