import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Activity, AudioLines, Check, ChevronLeft, CircleCheck, FileAudio2, Play, RotateCcw, Speech, Star, VolumeX } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { clock } from '@/clips.mjs'
import { useAudio } from '@/audio'
import Spectrogram from '@/Spectrogram'
import { format, count, nextClip } from './clips.mjs'
import { levelClip } from './playback.mjs'
import { predict } from './predict.mjs'

type Review = { name: string, start: string, end: string, labels: string[] }
type Recording = { name: string, key: string, duration: number, rows: Review[], etag: string }
type Position = { index: number, clip: number }
type Model = {
  classifiers: Record<string, { weights: number[], bias: number }>
  thresholds: Record<string, number>
}

const choices = [
  { label: 'activity', text: 'Activity', Icon: Activity },
  { label: 'no_activity', text: 'No Activity', Icon: VolumeX },
  { label: 'speech', text: 'Speech', Icon: Speech },
]
const duration = format.clipSeconds

function Player({ path, file, clip, model, saving, error, previous, save }: {
  path: string, file: Recording, clip: number, model: Model | null, saving: boolean, error: string,
  previous?: () => void, save: (label: string) => void,
}) {
  const start = clip * duration
  const audio = useAudio('/api/audio/' + path, { start, duration, gap: 0.5, levelClip })
  const [features, setFeatures] = useState<{ key: string, start: number, values: number[] }>()
  const onFeatures = useCallback((data: { start: number, values: number[] }) => {
    setFeatures({ key: file.key, ...data })
  }, [file.key])
  const saved = file.rows.find(row => row.start === clock(start))?.labels[0]
  const suggested = !saved && features?.key === file.key && features.start === start
    ? predict(model, features.values) : null

  return <>
    <div className="progress">
      <strong>Clip {clip + 1} of {count(file)}</strong>
      <span>{clock(start)} – {clock(start + duration)}</span>
      <span role="status">{saving ? 'Saving…' : file.rows.length + ' reviewed'}</span>
    </div>
    {audio.error ? <p role="alert">{audio.error}</p> :
      <Spectrogram key={file.key + start} clipSeconds={duration} buffer={audio.buffer} start={start}
        position={audio.position} onFeatures={onFeatures}/>}
    <div className="controls">
      <Button variant="outline" disabled={!previous || saving} onClick={previous}><ChevronLeft/>Previous</Button>
      <Button variant={audio.blocked ? 'default' : 'outline'} disabled={!audio.buffer || saving}
        onClick={() => audio.play(start, start + duration)}>
        {audio.blocked ? <><Play/>Start audio</> : <><RotateCcw/>Replay</>}
      </Button>
    </div>
    <div className="choices" role="group" aria-label="Label this clip">
      {choices.map(({ label, text, Icon }) =>
        <Button key={label} variant="outline" disabled={!audio.buffer || audio.blocked || saving}
          data-suggested={suggested === label} aria-pressed={saved === label}
          onClick={event => {
            // A second tap can land on the next clip after a fast save.
            if (event.detail > 1 && !error) return
            audio.pause()
            save(label)
          }}>
          <Icon/>{text}
          {suggested === label && <span><Star fill="currentColor"/>Suggested</span>}
          {saved === label && <span><Check/>Saved</span>}
        </Button>)}
    </div>
    {error && <p role="alert">{error}</p>}
  </>
}

export default function App() {
  const [date, setDate] = useState(() => new Date().toISOString().slice(0, 10))
  const [files, setFiles] = useState<Recording[]>([])
  const [position, setPosition] = useState<Position | null>(null)
  const [history, setHistory] = useState<Position[]>([])
  const [model, setModel] = useState<Model | null>(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const pending = useRef(false)
  const index = position?.index ?? history.at(-1)?.index ?? files.length - 1
  const file = files[index]
  const path = file && encodeURIComponent(file.name) + '?date=' + date
  const options = useMemo(() => files.map((item, i) =>
    <SelectItem key={item.key} value={i}>
      <span className="whitespace-normal break-all">{item.name}</span>
    </SelectItem>
  ), [files])

  useEffect(() => {
    fetch('/api/model').then(async res => {
      if (res.ok) setModel(await res.json())
    }).catch(() => console.warn('Predictions unavailable'))
  }, [])

  useEffect(() => {
    if (!date) return
    const controller = new AbortController()
    fetch('/api/files?date=' + date, { signal: controller.signal }).then(async res => {
      if (!res.ok) throw new Error()
      const list: Recording[] = (await res.json()).filter((f: Recording) => count(f) > 0)
      if (controller.signal.aborted) return
      setFiles(list)
      setPosition(nextClip(list))
      if (!list.length) setMessage('No complete three-second clips for this date.')
    }).catch(() => {
      if (!controller.signal.aborted) setMessage('Could not load recordings. Reload to try again.')
    })
    return () => controller.abort()
  }, [date])

  function changeDate(value: string) {
    if (value === date) return
    setDate(value)
    setFiles([])
    setPosition(null)
    setHistory([])
    setMessage('')
    setError('')
  }

  function selectRecording(i: number | null) {
    if (i === null) return
    const next = nextClip([files[i]])
    setPosition({ index: i, clip: next?.clip ?? count(files[i]) - 1 })
    setHistory([])
    setError('')
  }

  function previous() {
    setError('')
    if (history.length) {
      setPosition(history.at(-1)!)
      setHistory(history.slice(0, -1))
    } else {
      setPosition({ index, clip: (position?.clip ?? count(file)) - 1 })
    }
  }

  async function save(label: string) {
    if (!position || pending.current) return
    const time = position.clip * duration
    const rows = file.rows.filter(row => row.start !== clock(time))
    rows.push({ name: file.key, start: clock(time), end: clock(time + duration), labels: [label] })
    pending.current = true
    setSaving(true)
    setError('')
    try {
      const res = await fetch('/api/annotations/' + path, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', 'If-Match': file.etag },
        body: JSON.stringify(rows),
      })
      if (res.status === 412) {
        setError('Another browser changed this recording. Reload before trying again.')
        return
      }
      if (!res.ok) throw new Error()
      const updated = files.with(index, { ...file, rows, etag: res.headers.get('etag')! })
      setFiles(updated)
      setHistory([...history, position])
      setPosition(nextClip(updated, index, position.clip))
    } catch {
      setError('Could not save this label. Check your connection and try again.')
    } finally {
      pending.current = false
      setSaving(false)
    }
  }

  return <main>
    <h1><AudioLines aria-hidden="true"/>Audio Annotator Lite</h1>
    <div className="source">
      <div>
        <label htmlFor="date">Date</label>
        <Input type="date" id="date" value={date} disabled={saving} onChange={e => changeDate(e.target.value)}/>
      </div>
      {file && <div>
        <label htmlFor="recording">Recording</label>
        <Select value={index} disabled={saving} onValueChange={selectRecording}>
          <SelectTrigger id="recording">
            <FileAudio2/><SelectValue>
              <span className="truncate max-sm:hidden">{file.name}</span>
              <span className="truncate sm:hidden">{file.name.replace(/^(\d\d)(\d\d)(\d\d)\..*$/, '$1:$2:$3')}</span>
            </SelectValue>
          </SelectTrigger>
          <SelectContent alignItemWithTrigger={false}>{options}</SelectContent>
        </Select>
      </div>}
    </div>
    {!file ? <p role="status">{!date ? 'Select a date.' : message || 'Loading recordings…'}</p> :
      !position ? <div className="complete">
        <p role="status"><CircleCheck/> All clips reviewed for this day.</p>
        <Button variant="outline" onClick={previous}><ChevronLeft/>Previous</Button>
      </div> :
      <Player path={path} file={file} clip={position.clip} model={model} saving={saving} error={error}
        previous={history.length || position.clip ? previous : undefined} save={save}/>}
  </main>
}
