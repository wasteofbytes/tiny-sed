import { useEffect, useRef, useState } from 'react'

export function useAudio(url: string) {
  const [buffer, setBuffer] = useState<AudioBuffer>()
  const [position, setPosition] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState('')
  const context = useRef<AudioContext | null>(null)
  const source = useRef<AudioBufferSourceNode | null>(null)
  const frame = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      const res = await fetch(url, { signal: controller.signal })
      if (!res.ok) throw new Error()
      const bytes = await res.arrayBuffer()
      const data = await new OfflineAudioContext(1, 1, 24000).decodeAudioData(bytes)
      if (!controller.signal.aborted) setBuffer(data)
    }
    load().catch(() => {
      if (!controller.signal.aborted) setError('Could not load this recording. Reload to try again.')
    })
    return () => {
      controller.abort()
      cancelAnimationFrame(frame.current)
      source.current?.stop()
      source.current = null
      void context.current?.close()
      context.current = null
    }
  }, [url])

  function pause() {
    cancelAnimationFrame(frame.current)
    source.current?.stop()
    source.current = null
    setPlaying(false)
  }

  function seek(time: number) {
    pause()
    setPosition(time)
  }

  function play(start: number, end: number) {
    if (!buffer || end <= start) return
    pause()
    const ctx = context.current ??= new AudioContext()
    void ctx.resume().catch(() => setError('Audio playback was blocked.'))
    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(ctx.destination)
    source.current = node
    const began = ctx.currentTime
    node.start(began, start, end - start)
    setPlaying(true)
    function tick() {
      if (source.current !== node) return
      const time = start + ctx.currentTime - began
      setPosition(Math.min(time, end))
      if (time < end) frame.current = requestAnimationFrame(tick)
      else pause()
    }
    tick()
  }

  return { buffer, position, playing, error, play, pause, seek }
}
