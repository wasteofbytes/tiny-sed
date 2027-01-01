import { writeFileSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { cost } from './costs.mjs'
import { methods } from './detectors.mjs'
import { fit, intervals, nineSecondCheck, trialScore } from './evaluate.mjs'

const average = a => a.reduce((s, v) => s + v, 0) / a.length
const clean = n => typeof n === 'number' ? +n.toPrecision(7) : n
const pct = a => 100 * average(a.map(x => Number(x.delay !== null)))
const factors = [.5, .75, 1, 1.25, 1.5, 2]

function replay(examples, score, threshold) {
  return examples.map(e => ({
    background:e.id, source:e.source, gain:e.gain, hum:e.hum, onset:e.onset,
    ...trialScore(score(e.scores,e.id), score(e.control,e.id), e.onset, threshold),
  }))
}

function describe(r) {
  const delays = r.filter(e => e.delay !== null).map(e => e.delay).sort((a,b) => a - b)
  return {
    detected: delays.length, total:r.length, detection:pct(r),
    medianMs:delays.length ? (delays[(delays.length - 1) >> 1] + delays[delays.length >> 1]) / 2 : '', meanMs:delays.length ? average(delays) : '',
    noHum:pct(r.filter(e=>!e.hum)), withHum:pct(r.filter(e=>e.hum)),
    weak:pct(r.filter(e=>e.gain===.0625)), impact:pct(r.filter(e=>e.source==='impact')),
    excerpt:pct(r.filter(e=>e.source.startsWith('clip'))),
    sustainedTime:average(r.filter(e=>e.source==='sustained').map(e=>e.kept)),
  }
}

export function summarize({files,quiet,examples,negatives,stress,offsets}, out) {
  function csv(name, rows) {
    const keys = Object.keys(rows[0])
    const body = rows.map(r => keys.map(k => clean(r[k])).join(','))
    writeFileSync(join(out,name+'.csv'), [keys.join(','),...body,''].join('\n'))
  }
  const scenarios = [], recordings = [], outputs = [], sensitivity = [], validation = [], controls = []
  const trialDetails = [], tuning = [], ranking = [], traces = {}
  const ids = [...quiet,'050000','100000','162000','200000']
  const blocks = ids.flatMap(id=>{
    const {name,scores} = files[id]
    return scores.rms.map((_,j)=>({
      file:name, decision:(j+1)/10, ...Object.fromEntries(methods.map(([k])=>[k,scores[k][j]])),
    }))
  })
  csv('scores',blocks)
  const choices = methods.map(([key,label])=>({key,label,keys:[key]}))
  choices.push({key:'baseline',label:'Current 3× rule',keys:['dQ'],fixed:3})
  for (const other of ['dQ','ac','count','cv','crest']) {
    const name = {dQ:'first difference',ac:'autocorrelation',count:'bin variance',cv:'energy variation',crest:'crest factor'}[other]
    choices.push({key:'band+'+other,label:'Band OR '+name,keys:['band',other]})
  }
  choices.push({key:'dMean+cv',label:'Difference mean OR variation',keys:['dMean','cv']})
  const backgrounds = [...quiet.map(id=>({...files[id],id,ms:0})),...offsets]
  const grids = new Map()
  function limit(k,skip,budget,shifted) {
    const name = [k,skip,budget,shifted].join('/')
    if (!grids.has(name)) {
      const train = backgrounds.filter(e=>e.id!==skip && (shifted || !e.ms))
      grids.set(name,fit(train.map(e=>({duration:e.duration,values:e.scores[k]})),budget))
    }
    return grids.get(name)
  }
  for(const {key,label,keys,fixed} of choices) {
    function limits(skip, budget, shifted=true) {
      return keys.map(k=>fixed ?? limit(k,skip,budget,shifted))
    }
    const full = limits(null,1)
    // An OR rule fires on the larger of the two margins. Fit each part inside each fold.
    function margins(scores, thresholds) {
      const first = scores[keys[0]]
      if(keys.length===1)return first.map(x=>x/thresholds[0])
      return first.map((x,j)=>Math.max(x/thresholds[0],scores[keys[1]][j]/thresholds[1]))
    }
    const fitted = scores => margins(scores,full)
    const holdout = Object.fromEntries(quiet.map(id=>[id,limits(id,1)]))
    const fold = (scores, id) => margins(scores, holdout[id])
    const labelLimit = limits => limits.map(clean).join(' / ')
    const fp = []
    for (const {id,ms,scores,duration} of backgrounds) {
      for (const [budget,shifted] of [[5,false],[1,false],[1,true]]) {
        const rule = limits(id,budget,shifted)
        const result = intervals(margins(scores,rule),1,duration)
        validation.push({key,trainingBudgetPct:budget,trainOffsets:shifted,heldOut:id,offsetMs:ms,
          threshold:labelLimit(rule),starts:result.clips.length,recordedPct:result.pct})
        if (shifted) fp.push(result.pct)
      }
    }
    const r = replay(examples,fold,1)
    const deployed = replay(examples,fitted,1)
    for (const [i,v] of r.entries())
      trialDetails.push({key,...v,kept:v.source==='sustained'?v.kept:'',fullFitDelay:deployed[i].delay})
    const nine = nineSecondCheck(fitted(files['100000'].scores),1)
    const adverse = negatives.map(n=>{
      const result = intervals(fold(n.scores,n.id),1)
      const paired = intervals(fold(n.control,n.id),1)
      controls.push({key,background:n.id,seed:n.seed,condition:n.condition,recordedPct:result.pct,
        starts:result.clips.length,controlPct:paired.pct,controlStarts:paired.clips.length})
      return {condition:n.condition,pct:result.pct,control:paired.pct}
    })
    const nuisanceMean = kind=>average(adverse.filter(r=>r.condition.endsWith(kind)).map(r=>r.pct))
    const trace = {}
    for(const id of ids) {
      const {duration,scores,name} = files[id]
      const values = fitted(scores)
      // Rounding up preserves strict comparisons at all six integer percentage thresholds.
      trace[id] = values.map(x => Math.min(401,Math.ceil(x * 100)))
      const {hits,clips,saved,pct} = intervals(values,1,duration)
      outputs.push({key,file:name,duration,hits,starts:clips.length,saved,pct,first:clips.length?clips[0].start+.1:''})
      for(const c of clips) recordings.push({key,file:name,start:c.start,firstTrigger:c.start+.1,end:c.end})
    }
    traces[key]=trace
    let gainChanges=0
    for(const {id,condition,scores} of stress) {
      const values=fitted(scores), original=fitted(files[id].scores)
      const changes=values.filter((x,i)=>(x>1)!==(original[i]>1)).length
      if(condition.startsWith('gain'))gainChanges+=changes
      const result=intervals(values,1,files[id].duration)
      scenarios.push({key,file:files[id].name,condition,changes,starts:result.clips.length,pct:result.pct})
    }
    for (const factor of factors) {
      const q=quiet.map(id=>intervals(fitted(files[id].scores),factor,files[id].duration))
      sensitivity.push({key,factor,threshold:labelLimit(full.map(t=>t*factor)),
        worstQuietPct:Math.max(...q.map(x=>x.pct)),quietStarts:q.reduce((s,x)=>s+x.clips.length,0),
        activityPct:intervals(fitted(files['050000'].scores),factor,files['050000'].duration).pct,
        detection:pct(replay(examples,fitted,factor)),nine:nineSecondCheck(fitted(files['100000'].scores),factor).covered})
    }
    if(['aMean','aQ','dMean','dQ'].includes(key)){
      const score = s=>s[key]
      const q=quiet.map(id=>intervals(score(files[id].scores),3,files[id].duration))
      tuning.push({key,threshold:3,quietSeconds:q.reduce((s,x)=>s+x.saved,0),
        worstQuietPct:Math.max(...q.map(x=>x.pct)),...describe(replay(examples,score,3))})
    }
    ranking.push({key,label,...cost(keys),threshold:labelLimit(full),...describe(r),worstQuietPct:Math.max(...fp),
      meetsBudget:Math.max(...fp)<=5, directNine:nine.trigger,savedNine:nine.covered,
      fullFitDetection:pct(deployed),nuisancePct:nuisanceMean(''),
      controlPct:average(adverse.map(r=>r.control)),steadyPct:nuisanceMean('steady'),
      switchedPct:nuisanceMean('switched'),pulsingPct:nuisanceMean('pulsing'),gainChanges})
  }
  ranking.sort((a,b)=>Number(b.meetsBudget)-Number(a.meetsBudget)||b.detected-a.detected||
    (a.meanMs||Infinity)-(b.meanMs||Infinity)||a.fftPerSec-b.fftPerSec||
    a.historyBytes-b.historyBytes||a.worstQuietPct-b.worstQuietPct)
  csv('ranking',ranking)
  csv('folds',validation)
  csv('files',outputs)
  csv('recordings',recordings)
  csv('sensitivity',sensitivity)
  csv('gain-and-response',scenarios)
  csv('nuisance',controls)
  csv('events',trialDetails)
  csv('matched-threshold',tuning)
  const data = { ranking, factors, traces, sensitivity, tuning, files:ids.map(id=>({id,duration:files[id].duration})) }
  const template = readFileSync(new URL('comparison.html',import.meta.url),'utf8')
  writeFileSync(join(out,'index.html'),template.replace('INTERVALS_FUNCTION',()=>intervals.toString()).replace('BENCHMARK_DATA',()=>JSON.stringify(data)))
}
