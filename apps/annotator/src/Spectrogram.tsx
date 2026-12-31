import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { LoaderCircle } from 'lucide-react'
import { clock, type Annotation, type Interval } from './audio'

type Props = {
  buffer?: AudioBuffer
  view: Interval
  position: number
  start: number | null
  end: number | null
  rows: Annotation[]
  onSelect: (start: number, end: number | null) => void
}

export default function Spectrogram({ buffer, view, position, start, end, rows, onSelect }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const worker = useRef<Worker | null>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(false)
  const gesture = useRef<{ id: number, x: number, time: number } | null>(null)
  const [drag, setDrag] = useState<Interval | null>(null)

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setSize({
      width: Math.round(entry.contentRect.width), height: Math.round(entry.contentRect.height),
    }))
    observer.observe(canvas.current!)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!buffer) return
    const fft = new Worker(new URL('./spectrum.worker.ts', import.meta.url), { type: 'module' })
    worker.current = fft
    fft.onerror = () => setFailed(true)
    fft.postMessage({ samples: buffer.getChannelData(0), rate: buffer.sampleRate })
    return () => fft.terminate()
  }, [buffer])

  useEffect(() => {
    const fft = worker.current
    if (!fft || !size.width || !size.height) return
    const id = performance.now()
    const ratio = Math.min(devicePixelRatio, 2)
    const timer = setTimeout(() => {
      fft.postMessage({ ...view, id, width: Math.round(size.width*ratio), height: Math.round(size.height*ratio) })
    }, 40)
    fft.onmessage = ({ data }) => {
      if (data.id !== id) return
      const el = canvas.current!
      el.width = data.width
      el.height = data.height
      const pixels = new Uint8ClampedArray(data.pixels.buffer as ArrayBuffer)
      el.getContext('2d')!.putImageData(new ImageData(pixels, data.width, data.height), 0, 0)
      setReady(true)
    }
    return () => clearTimeout(timer)
  }, [buffer, size, view])

  const span = view.end - view.start
  const x = (time: number) => (time - view.start) / span * 100 + '%'
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120]
    .find(s => s * size.width / span >= (span < 10 ? 84 : 65)) ?? 300
  const ticks = []
  for (let i = Math.ceil(view.start/step); i*step <= view.end; i++) ticks.push(i*step)

  function timeAt(e: PointerEvent) {
    const rect = e.currentTarget.getBoundingClientRect()
    const time = view.start + (e.clientX - rect.left) / rect.width * span
    return Math.max(view.start, Math.min(view.end, Math.round(time * 1000) / 1000))
  }

  function pointerDown(e: PointerEvent) {
    if (!ready || e.button !== 0 || !e.isPrimary) return
    e.currentTarget.setPointerCapture(e.pointerId)
    gesture.current = { id: e.pointerId, x: e.clientX, time: timeAt(e) }
  }

  function move(e: PointerEvent, finish = false) {
    const from = gesture.current
    if (!from || e.pointerId !== from.id) return
    const time = timeAt(e)
    if (Math.abs(e.clientX - from.x) >= 5) {
      const range = { start: Math.min(from.time, time), end: Math.max(from.time, time) }
      if (finish) onSelect(range.start, range.end)
      else setDrag(range)
    } else if (finish) {
      if (start !== null && end === null && start !== time) onSelect(Math.min(start, time), Math.max(start, time))
      else onSelect(time, null)
    } else setDrag(null)
    if (finish) clearGesture()
  }

  function clearGesture() {
    gesture.current = null
    setDrag(null)
  }

  const left = drag?.start ?? start
  const right = drag?.end ?? end
  return <div className="spectrum">
    <div className="plot" onPointerDown={pointerDown} onPointerMove={e => move(e)}
      onPointerUp={e => move(e, true)} onPointerCancel={clearGesture}>
      <canvas ref={canvas} role="img" aria-label="FFT spectrogram. Time from left to right, frequency from bottom to top." />
      {[0, 500, 1000, 2000, 4000, 8000, 12000].map(hz =>
        <div key={hz} className="frequency" style={{ bottom: Math.log1p(hz/700)/Math.log1p(12000/700)*100+'%' }}>
          <span>{hz >= 1000 ? hz/1000 + ' kHz' : hz + ' Hz'}</span>
        </div>)}
      {ticks.map(t => <div key={t} className="tick" style={{ left: x(t) }}>
        <span>{clock(t, step < 0.1 ? 2 : step < 1 ? 1 : 0)}</span>
      </div>)}
      <div className="layers">
        {rows.map(row => <div className="saved-region" key={row.id}
          style={{ left: x(row.start), width: (row.end-row.start)/span*100 + '%' }} />)}
        {left !== null && <div className={'region' + (right === null ? ' marking' : '')}
          style={{ left: x(left), width: Math.max(0, (right ?? left)-left)/span*100 + '%' }} />}
        <div className="playhead" style={{ left: x(position) }} />
      </div>
      {!ready && <div className="loading">{failed ? 'Unable to draw spectrogram' : <><LoaderCircle className="size-4 animate-spin"/> Loading spectrogram…</>}</div>}
    </div>
  </div>
}
