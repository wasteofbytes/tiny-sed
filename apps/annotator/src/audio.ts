import { useEffect, useEffectEvent, useRef, useState } from 'react'

type Recording = { url: string, buffer?: AudioBuffer, error?: string }

export function useAudio(url: string, autoplay?: { start: number, duration: number }) {
  const [recording, setRecording] = useState<Recording>()
  const buffer = recording?.url === url ? recording.buffer : undefined
  const error = recording?.url === url ? recording.error : undefined
  const [position, setPosition] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [blocked, setBlocked] = useState(false)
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
      if (!controller.signal.aborted) setRecording({ url, buffer: data })
    }
    load().catch(() => {
      if (!controller.signal.aborted) setRecording({ url, error: 'Could not load this recording. Reload to try again.' })
    })
    return () => {
      controller.abort()
      cancelAnimationFrame(frame.current)
      source.current?.stop()
      source.current = null
    }
  }, [url])

  // Keep the user-activated context when advancing to another recording.
  useEffect(() => () => {
    void context.current?.close()
    context.current = null
  }, [])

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
    seek(start)
    const ctx = context.current ??= new AudioContext()
    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(ctx.destination)
    source.current = node
    const began = ctx.currentTime
    node.start(began, start, end - start)
    function tick() {
      if (source.current !== node) return
      const time = start + ctx.currentTime - began
      setPosition(Math.min(time, end))
      if (time < end) frame.current = requestAnimationFrame(tick)
      else pause()
    }
    setBlocked(ctx.state !== 'running')
    void ctx.resume().then(() => {
      if (source.current !== node) return
      setBlocked(false)
      setPlaying(true)
      tick()
    }).catch(() => {
      if (source.current !== node) return
      pause()
      setBlocked(true)
      if (!autoplay) setRecording({ url, error: 'Audio playback was blocked.' })
    })
  }

  const playClip = useEffectEvent(play)
  const { start, duration } = autoplay ?? {}
  useEffect(() => {
    if (!buffer || start === undefined || !duration) return
    const id = requestAnimationFrame(() => playClip(start, start + duration))
    return () => cancelAnimationFrame(id)
  }, [buffer, start, duration])

  return { buffer, position, playing, error, blocked, play, pause, seek }
}
