import assert from 'node:assert/strict'
import { copyFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { bands, hop, rate, readWav } from './features.mjs'
import { extract, size } from './detectors.mjs'
import { intervals } from './evaluate.mjs'

const root = fileURLToPath(new URL('../../../mm/', import.meta.url))
const original = 'bb/074000.000000000-d9ed4dc3a4f42e98.wav'
const all = process.argv[2] === '--all'
const out = process.argv[all ? 3 : 2] ?? (all ? 'data/visualizations/mm-band-power' : 'data/visualizations')
const factors = [2, 5, 10, 50, 100]
const threshold = 100
const template = readFileSync(new URL('final-minute.html',import.meta.url),'utf8')
mkdirSync(out,{recursive:true})

function analyze(samples, lead, frameOffset) {
  const power = []
  const { band } = extract(samples, p => power.push(p), frameOffset)
  const runs = {}
  for (const factor of factors) {
    const { clips } = intervals(band, factor)
    const ranges = clips.map(c => [Math.max(0, Math.round(c.start * 10) - lead), Math.round(c.end * 10) - lead])
      .filter(([,end]) => end > 0)
    const states = band.slice(lead).map((ratio, i) => {
      const saved = ranges.some(([s,e])=>s<=i && i<e)
      assert.equal(saved,band.slice(Math.max(0,lead+i-10),lead+i+1).some(v=>v>factor))
      return ratio > factor ? 'hit' : saved ? 'release' : 'off'
    })
    runs[factor] = {ranges, states}
  }
  const units = p => p.map(v=>v*1e9)
  const rows = power.slice(lead).map((p,i) => {
    const j = i + lead
    const history = power.slice(Math.max(0,j-9),j)
    // The detector waits for two readings, then uses the lower quartile of up to nine.
    const rank = Math.floor(history.length / 4)
    const b = j < 2 ? null : p.map((_,k)=>history.map(v=>v[k]).sort((a,c)=>a-c)[rank])
    if (b) assert.ok(b.every(v=>v>0))
    const r = p.map((v,k)=>b ? v/b[k] : 0)
    assert.equal(Math.max(...r), band[j])
    return { current:units(p), background:b && units(b), r }
  })
  const prior = power.slice(Math.max(0,lead-9),lead).map(units)
  return { rows, runs, prior }
}

function excerptCsv({offset,rows,runs}) {
  const edges = bands.slice(1)
  const csv = ['excerpt_start_s,file_start_s,file_end_s,band_low_Hz,band_high_Hz,current_power,background_power,threshold_power,power_ratio,band_trigger,recorder']
  for (const [i,{current,background,r}] of rows.entries()) {
    for (const [k,v] of current.entries()) {
      csv.push([i/10,(offset+i/10).toFixed(2),(offset+(i+1)/10).toFixed(2),edges[k],edges[k+1],
        v,background[k],threshold*background[k],r[k],Number(r[k]>threshold),runs[threshold].states[i]].join(','))
    }
  }
  writeFileSync(join(out,'074000-band-power.csv'),csv.join('\n')+'\n')
}

const paths = all ? readdirSync(root,{recursive:true,withFileTypes:true})
  .filter(entry=>entry.isFile() && /^\d{6}\.\d+-[a-f0-9]+\.wav$/.test(entry.name))
  .map(entry=>join(entry.parentPath,entry.name).slice(root.length)).sort() : [original]
const files = []
for (const file of paths) {
  const source = join(root,file)
  const samples = readWav(source)
  // Align 074000 to the previous final-minute analysis, including its FFT grid.
  const lead = all ? 0 : 32
  const start = all ? (file === original ? samples.length % size : 0) : samples.length - (600 + lead) * size
  assert.ok(start >= 0)
  const frameOffset = file === original ? (samples.length - start - 600 * size) % hop : 0
  const result = analyze(samples.subarray(start),lead,frameOffset)
  const entry = {file, duration:samples.length/rate, offset:(start+lead*size)/rate}
  if (all) {
    const audio = join(out,'audio',file)
    mkdirSync(dirname(audio),{recursive:true})
    copyFileSync(source,audio)
    // A local script per file works offline and only loads the selected recording.
    const index = files.length
    writeFileSync(join(out,index+'.js'),'Object.assign(files['+index+'],'+JSON.stringify(result)+')\n')
  } else {
    Object.assign(entry,result)
    excerptCsv(entry)
  }
  files.push(entry)
  console.log(file,entry.duration+' s',result.rows.length+' blocks',result.runs[threshold].ranges.length+' clips')
}
const data = {files, factors, threshold, original, all}
const page = template.replace('BAND_DATA',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
writeFileSync(join(out,all?'index.html':'074000-band-power.html'),page)
