import { useEffect, useMemo, useState } from 'react'
import {
  AudioLines, Brackets, Check, ChevronLeft, ChevronRight, CircleCheck,
  FileAudio2, Focus, ListMusic, Maximize, Minus, MousePointerClick, Pause, Pencil,
  Play, Plus, ScanLine, SkipBack, Tag, Trash2, X, ZoomIn, ZoomOut,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { clock, useAudio, type Annotation, type Recording } from './audio'
import Spectrogram from './Spectrogram'
import './App.css'

function seconds(value: string) {
  if (!/^(?:\d+:[0-5]\d|\d+)(?:[.,]\d{1,3})?$/.test(value)) return null
  const [s, m = 0] = value.replace(',', '.').split(':').reverse().map(Number)
  return Math.round((m * 60 + s) * 1000) / 1000
}

function TimeField({ title, value, set, position, duration }: {
  title: string, value: string, set: (v: string) => void, position: number, duration: number,
}) {
  const time = seconds(value)
  const valid = time !== null && time <= duration
  function mark(t: number) {
    set(clock(Math.min(duration, Math.max(0, t))))
  }
  return <div className="time-field">
    <div className="field-title">
      <label htmlFor={title}>{title}</label>
      <button type="button" className="mark" onClick={() => mark(position)}
        aria-label={'Set ' + title.toLowerCase() + ' at playhead'} title="Set at playhead">
        <ScanLine/> Set
      </button>
    </div>
    <div className="stepper">
      <Button type="button" variant="ghost" size="icon" aria-label={title + ' minus 10 ms'}
        onClick={() => mark((time ?? position) - .01)}><Minus/></Button>
      <input id={title} inputMode="decimal" value={value} placeholder="00:00.000" autoComplete="off"
        aria-invalid={!!value && !valid} onFocus={e => e.currentTarget.select()}
        onChange={e => set(e.target.value)} onBlur={() => { if (valid) mark(time) }}/>
      <Button type="button" variant="ghost" size="icon" aria-label={title + ' plus 10 ms'}
        onClick={() => mark((time ?? position) + .01)}><Plus/></Button>
    </div>
  </div>
}

export default function App() {
  const [files, setFiles] = useState<Recording[]>([])
  const [index, setIndex] = useState(0)
  const [message, setMessage] = useState('')
  const [labels, setLabels] = useState<string[]>([])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/files', { signal: controller.signal }).then(async res => {
      if (!res.ok) throw new Error()
      const list = await res.json()
      setFiles(list)
      if (!list.length) setMessage('No WAV recordings found in this collection.')
    }).catch(() => {
      if (!controller.signal.aborted) setMessage('Unable to load recordings. Check the Spaces connection.')
    })
    return () => controller.abort()
  }, [])

  return <>
    <header>
      <div className="wrap">
        <div className="brand"><AudioLines strokeWidth={2.5}/></div>
        <h1>Audio Annotator</h1>
        <div className="collection"><span/>31 Dec 2026</div>
      </div>
    </header>
    <main className="wrap">
      {files.length ? <Editor key={index} {...{files, index, setIndex, labels, setLabels}}/> :
        <div role="status" className="my-12 text-center">{message || 'Loading recordings…'}
          {message && <Button className="ml-3" variant="outline" onClick={() => location.reload()}>Retry</Button>}
        </div>}
    </main>
  </>
}

function Editor({ files, index, setIndex, labels, setLabels }: {
  files: Recording[], index: number, setIndex: (i: number) => void,
  labels: string[], setLabels: (v: string[]) => void,
}) {
  const { name, duration } = files[index]
  const audio = useAudio(name)
  const url = '/api/annotations/' + name
  const [view, setView] = useState({ start: 0, end: duration })
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [label, setLabel] = useState('')
  const [editing, setEditing] = useState('')
  const [rows, setRows] = useState<Annotation[]>([])
  const [etag, setEtag] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const start = seconds(from)
  const end = seconds(to)
  const valid = start !== null && end !== null && start < end && end <= duration
  const span = view.end - view.start
  const zoom = duration / span
  const suggestions = useMemo(() => [...new Set([...labels, ...rows.map(r => r.label)])], [labels, rows])
  const fileOptions = useMemo(() => files.map((file, i) =>
    <SelectItem key={file.name} value={i}>{file.name}</SelectItem>
  ), [files])

  useEffect(() => {
    const controller = new AbortController()
    fetch(url, { signal: controller.signal, cache: 'no-store' }).then(async res => {
      if (!res.ok) throw new Error()
      setRows(await res.json())
      setEtag(res.headers.get('etag')!)
    }).catch(() => {
      if (!controller.signal.aborted) setError('Could not read the annotation file. Reload to try again.')
    })
    return () => controller.abort()
  }, [url])

  function navigate(i: number | null) {
    if (i === null || i === index || saving) return
    if ((label || editing) && !confirm('Discard this unsaved label?')) return
    setLabels(suggestions)
    setIndex(i)
  }

  function focus(center: number, length: number) {
    const width = Math.min(duration, Math.max(0.1, length))
    const left = Math.max(0, Math.min(center - width/2, duration-width))
    setView({ start: left, end: left+width })
  }

  function changeZoom(factor: number) {
    const center = valid ? (start+end)/2 : start ?? audio.position
    focus(center >= view.start && center <= view.end ? center : (view.start+view.end)/2, span*factor)
  }

  function select(a: number, b: number | null) {
    if (saving) return
    setFrom(clock(a))
    setTo(b === null ? '' : clock(b))
    audio.seek(a)
  }

  function clear() {
    setFrom('')
    setTo('')
    setLabel('')
    setEditing('')
  }

  async function save(next: Annotation[], resetDraft = true) {
    setSaving(true)
    setError('')
    try {
      const res = await fetch(url, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', 'If-Match': etag },
        body: JSON.stringify(next),
      })
      if (res.status === 412) {
        setError('Another browser changed this file. Reload before editing again. Your changes were not saved.')
        return
      }
      if (!res.ok) throw new Error()
      setRows(next)
      setEtag(res.headers.get('etag')!)
      if (resetDraft) clear()
    } catch {
      setError('Unable to save. Check the server and try again.')
    } finally {
      setSaving(false)
    }
  }

  function submit() {
    if (saving || !etag || !valid || !label.trim()) return
    const row = { id: editing || crypto.randomUUID(), label: label.trim(), start, end }
    void save([...rows.filter(r => r.id !== editing), row].sort((a,b) => a.start-b.start))
  }

  function edit(row: Annotation) {
    if (label && !confirm('Discard the current draft?')) return
    setEditing(row.id)
    select(row.start, row.end)
    setLabel(row.label)
    if (row.start < view.start || row.end > view.end) focus((row.start+row.end)/2, (row.end-row.start)*1.25)
    document.getElementById('editor')?.scrollIntoView({ block: 'nearest' })
  }

  let hint = 'Tap twice or drag to select a range'
  if (from && !to) hint = 'Tap again to set the end'
  if (to && !from) hint = 'Set the start of the selection'
  if ((from && (start === null || start > duration)) || (to && (end === null || end > duration))) {
    hint = 'Enter a time within the recording in seconds or mm:ss.sss'
  } else if (from && to && !valid) {
    hint = 'Start must be before end'
  }

  return <>
    <div className="file-bar">
      <Select value={index} onValueChange={navigate} disabled={saving}>
        <SelectTrigger aria-label="Recording" className="file-picker">
          <FileAudio2/><SelectValue>{name}</SelectValue>
        </SelectTrigger>
        <SelectContent align="start" alignItemWithTrigger={false} className="file-options">
          {fileOptions}
        </SelectContent>
      </Select>
      <div className="navigation">
        <Button size="icon" variant="outline" disabled={!index || saving} aria-label="Previous recording" onClick={() => navigate(index-1)}><ChevronLeft/></Button>
        <span>{index+1} <span className="text-muted-foreground">of {files.length}</span></span>
        <Button size="icon" variant="outline" disabled={index === files.length-1 || saving} aria-label="Next recording" onClick={() => navigate(index+1)}><ChevronRight/></Button>
      </div>
    </div>

    <section className="panel" id="editor" aria-label="Recording editor">
      <div className="toolbar">
        <h2>Spectrogram</h2>
        <div className="zoom">
          <Button size="icon" variant="ghost" disabled={zoom <= 1} aria-label="Zoom out" onClick={() => changeZoom(2)}><ZoomOut/></Button>
          <span>{Number(zoom.toFixed(1))}×</span>
          <Button size="icon" variant="ghost" disabled={span <= .100001} aria-label="Zoom in" onClick={() => changeZoom(.5)}><ZoomIn/></Button>
          <i/>
          <Button variant="ghost" title="Zoom to selection" aria-label="Zoom to selection" disabled={!valid}
            onClick={() => { if (valid) focus((start+end)/2, (end-start)*1.2) }}>
            <Focus/><span>Zoom to selection</span>
          </Button>
          <Button variant="ghost" title="Fit recording" aria-label="Fit recording" disabled={zoom <= 1}
            onClick={() => setView({start:0, end:duration})}><Maximize/><span>Fit</span></Button>
        </div>
      </div>

      {audio.error ? <div role="alert" className="p-8">{audio.error}</div> :
        <Spectrogram buffer={audio.buffer} view={view} position={audio.position} rows={rows}
          start={start} end={valid ? end : null} onSelect={select} />}
      <input type="range" className="scrubber" min={0} max={duration} step={.001} aria-label="Playback position"
        value={audio.position} aria-valuetext={clock(audio.position)}
        style={{backgroundSize: audio.position / duration * 100 + '% 100%'}}
        onChange={e => {
          const t = e.target.valueAsNumber
          audio.seek(t)
          if (t < view.start || t > view.end) focus(t, span)
        }}/>
      <div className="transport">
        <Button size="icon" variant="ghost" aria-label="Back to start" onClick={() => { audio.seek(0); focus(0, span) }}><SkipBack fill="currentColor"/></Button>
        <Button size="icon" className="play" disabled={!audio.buffer} aria-label={audio.playing ? 'Pause' : 'Play'}
          onClick={() => audio.playing ? audio.pause() : audio.play(audio.position >= duration ? 0 : audio.position, duration)}>
          {audio.playing ? <Pause fill="currentColor"/> : <Play fill="currentColor"/>}
        </Button>
        <span className="elapsed">{clock(audio.position, 2)} <span>/ {clock(duration, Number.isInteger(duration) ? 0 : 2)}</span></span>
        <Button variant="outline" aria-label="Play selection" className="preview" disabled={!valid || !audio.buffer}
          onClick={() => { if (valid) audio.play(start, end) }}><Brackets/> Play selection</Button>
        <span className="hint" role="status"><MousePointerClick/>{hint}</span>
      </div>
      <form onSubmit={e => { e.preventDefault(); submit() }}>
        <fieldset disabled={saving}>
          <TimeField title="Start" value={from} set={setFrom} position={audio.position} duration={duration}/>
          <TimeField title="End" value={to} set={setTo} position={audio.position} duration={duration}/>
          <div className="label-field">
            <label htmlFor="label" className="field-title">Label</label>
            <Input id="label" placeholder="Enter a label" value={label} list="suggestions" maxLength={120}
              autoComplete="off" onChange={e => setLabel(e.target.value)}/>
            <datalist id="suggestions">{suggestions.map(v => <option value={v} key={v}/>)}</datalist>
          </div>
          <div className="actions">
            {(from || to || label) && <Button type="button" size="icon" variant="ghost" aria-label="Clear selection" onClick={clear}><X/></Button>}
            <Button className="add" type="submit" disabled={!etag || !valid || !label.trim() || saving}>
              {editing ? <Check/> : <Plus/>}{editing ? 'Save changes' : 'Add label'}
            </Button>
          </div>
        </fieldset>
      </form>
    </section>

    <section className="annotations">
      <div className="heading">
        <h2>Annotations</h2><span className="count">{rows.length}</span>
        <span className="status" role="status">{saving ? 'Saving…' : error ? 'Save unavailable' : etag && <><CircleCheck/> Saved locally</>}</span>
      </div>
      {error && <div role="alert" className="mb-3 text-sm text-destructive">{error}</div>}
      <div className="panel">
        {rows.length ? rows.map(row => <div key={row.id} className={'row' + (editing === row.id ? ' editing' : '')}>
          <Button variant="outline" size="icon" disabled={!audio.buffer} aria-label={'Play ' + row.label}
            onClick={() => audio.play(row.start, row.end)}><Play/></Button>
          <button type="button" className="row-label" onClick={() => edit(row)} disabled={saving}>
            <strong><Tag/>{row.label}</strong><span>{clock(row.start)} – {clock(row.end)}</span>
          </button>
          <Button variant="ghost" size="icon" aria-label={'Edit ' + row.label} disabled={saving} onClick={() => edit(row)}><Pencil/></Button>
          <Button variant="ghost" size="icon" aria-label={'Delete ' + row.label} disabled={saving}
            onClick={() => { if (confirm('Delete “' + row.label + '”?')) void save(rows.filter(r => r.id !== row.id), editing === row.id) }}><Trash2/></Button>
        </div>) : <div className="empty">
          <ListMusic/>
          <strong>No annotations yet</strong>
          <p>Select a range and add a label to get started.</p>
        </div>}
      </div>
    </section>
  </>
}
