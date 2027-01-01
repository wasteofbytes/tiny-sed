import { useEffect, useMemo, useState } from 'react'
import { AudioLines, ChevronLeft, ChevronRight, CircleCheck, FileAudio2, Pause, Play, Plus, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useAudio } from './audio'
import { clipCount, clipSeconds, clock } from './clips.mjs'
import { predict } from './predict.mjs'
import Spectrogram from './Spectrogram'
import './App.css'

type Recording = { name: string, key: string, duration: number }
type Annotation = { name: string, start: string, end: string, labels: string[] }
type Model = { weights: number[], bias: number, threshold: number }

function Player({ url, start, count, reviewed, saving, navigate, model, onConfirm }: {
  url: string, start: number, count: number, reviewed?: Map<string, string[]>,
  saving: boolean, navigate: (start: number) => boolean,
  model: Model | null, onConfirm?: (labels: string[]) => Promise<boolean | undefined>,
}) {
  const audio = useAudio(url)
  const [features, setFeatures] = useState<{ start: number, values: number[] }>()
  const end = start + clipSeconds
  const prediction = reviewed && !reviewed.has(clock(start)) && !audio.error && features?.start === start
    ? predict(model, features.values) : []
  const options = useMemo(() => Array.from({ length: count }, (_, i) => {
    const time = i * clipSeconds
    return <SelectItem key={time} value={time}>
      {clock(time)} – {clock(time + clipSeconds)}
      {reviewed?.has(clock(time)) && <><CircleCheck className="text-emerald-700"/><span className="sr-only">Reviewed</span></>}
    </SelectItem>
  }), [count, reviewed])

  function select(time: number) {
    if (navigate(time)) audio.seek(time)
  }

  return <>
    <div className="heading">
      <label htmlFor="clip">Clip</label>
      {reviewed && <span>{reviewed.size} of {count} reviewed</span>}
    </div>
    <Select value={start} disabled={saving} onValueChange={time => {
      if (time !== null && time !== start) select(time)
    }}>
      <SelectTrigger id="clip">
        <SelectValue>{clock(start)} – {clock(start + clipSeconds)}</SelectValue>
      </SelectTrigger>
      <SelectContent alignItemWithTrigger={false}>
        {options}
      </SelectContent>
    </Select>
    {audio.error ? <p role="alert">{audio.error}</p> :
      <Spectrogram key={start} buffer={audio.buffer} start={start} position={audio.position} onFeatures={setFeatures}/>}
    <div className="transport">
      <Button variant="outline" disabled={saving || !start} onClick={() => select(start - clipSeconds)}>
        <ChevronLeft/>Previous
      </Button>
      <Button disabled={!audio.buffer} onClick={() =>
        audio.playing ? audio.pause() : audio.play(audio.position >= end ? start : audio.position, end)
      }>
        {audio.playing ? <><Pause fill="currentColor"/>Pause</> : <><Play fill="currentColor"/>Play</>}
      </Button>
      <Button variant="outline" disabled={saving || end >= count * clipSeconds} onClick={() => select(end)}>
        Next<ChevronRight/>
      </Button>
    </div>
    {!!prediction.length && <div className="prediction">
      <div role="status">Predicted label<strong>{prediction.join(', ')}</strong></div>
      <Button disabled={saving || !onConfirm} onClick={async () => {
        if (await onConfirm?.(prediction) && end < count * clipSeconds) select(end)
      }}>Confirm Prediction</Button>
    </div>}
  </>
}

export default function App() {
  const [model, setModel] = useState<Model | null>(null)
  const [date, setDate] = useState(() => new Date().toISOString().slice(0, 10))
  const [files, setFiles] = useState<Recording[]>([])
  const [index, setIndex] = useState(0)
  const [message, setMessage] = useState('')
  const [start, setStart] = useState(0)
  const [rows, setRows] = useState<Annotation[]>([])
  const [etag, setEtag] = useState('')
  const [draft, setDraft] = useState('')
  const [suggestions, setSuggestions] = useState<string[]>([])
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const file = files[index]
  const count = file ? clipCount(file.duration) : 0
  const path = file ? '/' + encodeURIComponent(file.name) + '?date=' + date : ''
  const url = '/api/annotations' + path
  const fileOptions = useMemo(() => files.map((item, i) =>
    <SelectItem key={item.key} value={i}>
      <span className="whitespace-normal break-all">{item.name}</span>
    </SelectItem>
  ), [files])
  const reviewed = useMemo(() => new Map(rows.map(row => [row.start, row.labels])), [rows])
  const labels = reviewed.get(clock(start))
  const label = draft.trim()
  const duplicate = labels?.includes(label)

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/model', { signal: controller.signal }).then(async res => {
      if (res.ok) setModel(await res.json())
    }).catch(() => {
      if (!controller.signal.aborted) console.warn('Predictions unavailable')
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!date) return
    const controller = new AbortController()
    fetch('/api/files?date=' + date, { signal: controller.signal }).then(async res => {
      if (!res.ok) throw new Error()
      const list = await res.json()
      if (controller.signal.aborted) return
      setFiles(list)
      if (!list.length) setMessage('No recordings for this date.')
    }).catch(() => {
      if (!controller.signal.aborted) setMessage('Unable to load recordings. Check the Spaces connection.')
    })
    return () => controller.abort()
  }, [date])

  useEffect(() => {
    if (!count) return
    const controller = new AbortController()
    fetch(url, { signal: controller.signal, cache: 'no-store' }).then(async res => {
      if (!res.ok) throw new Error()
      const saved: Annotation[] = await res.json()
      if (controller.signal.aborted) return
      setRows(saved)
      setEtag(res.headers.get('etag')!)
      setSuggestions(previous => [...new Set([...previous, ...saved.flatMap(row => row.labels)])])
    }).catch(() => {
      if (!controller.signal.aborted) setError('Could not read the annotation file. Reload to try again.')
    })
    return () => controller.abort()
  }, [url, count])

  function navigate(time: number, recording = index, day = date) {
    if (saving || (draft && !confirm('Discard this unsaved label?'))) return false
    setDraft('')
    setStart(time)
    if (recording !== index || day !== date) {
      setIndex(recording)
      setRows([])
      setEtag('')
      setError('')
    }
    if (day !== date) {
      setDate(day)
      setFiles([])
      setMessage('')
    }
    return true
  }

  async function save(nextLabels?: string[]) {
    if (!etag || saving) return
    const next = rows.filter(row => row.start !== clock(start))
    if (nextLabels) next.push({
      name: file.key, start: clock(start), end: clock(start + clipSeconds), labels: nextLabels,
    })
    setSaving(true)
    setError('')
    try {
      const res = await fetch(url, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', 'If-Match': etag },
        body: JSON.stringify(next),
      })
      if (res.status === 412) {
        setError('Another browser changed this recording. Copy any draft and reload before editing.')
        return
      }
      if (!res.ok) throw new Error()
      setRows(next)
      setEtag(res.headers.get('etag')!)
      if (nextLabels?.length) setSuggestions(previous => [...new Set([...previous, ...nextLabels])])
      return true
    } catch {
      setError('Unable to save. Check the server and try again.')
    } finally {
      setSaving(false)
    }
  }

  return <main>
    <h1><AudioLines aria-hidden="true"/>Audio Annotator</h1>
    <div className="source">
      <div>
        <label htmlFor="date">Date</label>
        <Input type="date" id="date" value={date} disabled={saving} onChange={e => navigate(0, 0, e.target.value)}/>
      </div>
      {file && <div>
        <label htmlFor="recording">Recording</label>
        <Select value={index} disabled={saving} onValueChange={i => {
          if (i !== null && i !== index) navigate(0, i)
        }}>
          <SelectTrigger id="recording">
            <FileAudio2/><SelectValue><span className="truncate">{file.name}</span></SelectValue>
          </SelectTrigger>
          <SelectContent alignItemWithTrigger={false}>
            {fileOptions}
          </SelectContent>
        </Select>
      </div>}
    </div>
    {!file ? <p role="status">{!date ? 'Select a date.' : message || 'Loading recordings…'}</p> :
      !count ? <p role="status">This recording has no complete five-second clips.</p> : <>
        <Player key={file.key} url={'/api/audio' + path} start={start} count={count}
          reviewed={etag ? reviewed : undefined} saving={saving} navigate={navigate}
          model={model} onConfirm={draft ? undefined : save}/>

        <section>
          <div className="heading">
            <label htmlFor="label">Labels</label>
            <span role="status">{saving ? 'Saving…' : error ? 'Save unavailable' :
              !etag ? 'Loading…' : labels ? <><CircleCheck className="size-4 text-emerald-700"/>Saved</> : 'Unreviewed'}</span>
          </div>
          {error && <p role="alert">{error}</p>}
          {!!labels?.length && <div className="labels">
            {labels.map(value => <Button key={value} variant="secondary" disabled={saving}
              aria-label={'Remove ' + value} onClick={() => save(labels.filter(v => v !== value))}>
              <span>{value}</span><X/>
            </Button>)}
          </div>}
          <form onSubmit={async e => {
            e.preventDefault()
            if (label && !duplicate && await save([...(labels ?? []), label])) setDraft('')
          }}>
            <Input id="label" placeholder="Add a label…" value={draft} list="suggestions" maxLength={120}
              autoComplete="off" disabled={!etag} readOnly={saving} onChange={e => setDraft(e.target.value)}/>
            <datalist id="suggestions">{suggestions.map(v => <option value={v} key={v}/>)}</datalist>
            <Button type="submit" disabled={!etag || saving || !label || duplicate}><Plus/>Add</Button>
          </form>
          {duplicate && <p role="status">This label is already on the clip.</p>}
          {labels ?
            <Button variant="ghost" disabled={saving} onClick={() => {
              if (!labels.length || confirm('Clear this review and its labels?')) void save()
            }}>Clear review</Button> :
            <Button variant="ghost" disabled={saving || !etag || !!label} onClick={() => save([])}>
              <CircleCheck/>Mark reviewed without labels
            </Button>}
        </section>
      </>}
  </main>
}
