import { test } from 'node:test'
import assert from 'node:assert/strict'
import { aPower, extract, methods, size } from './detectors.mjs'
import { hop, rate } from './features.mjs'
import { fit, intervals, nineSecondCheck, scale, trialScore } from './evaluate.mjs'

test('A-weighted power matches the nominal response in dB', () => {
  for (const [f, db] of [[100,-19.1], [1000,0], [8000,-1.1]]) {
    assert.ok(Math.abs(10 * Math.log10(aPower(f)) - db) < .1)
  }
})

test('all twenty scores are causal, silent at start and insensitive to pure gain', () => {
  const x = Float64Array.from({ length: 2 * rate }, (_, i) =>
    (i * 193 % 389) + (i >= rate ? 2000 * Math.sin(2 * Math.PI * 500 * i / rate) : 0))
  const original = extract(x), prefix = extract(x.slice(0, rate)), quiet = extract(new Int16Array(rate))
  const scaled = extract(scale(x, {gain:.125}))
  assert.equal(new Set(methods.map(([k]) => k)).size, 20)
  for (const [k] of methods) {
    assert.deepEqual(original[k].slice(0, 10), prefix[k], k)
    assert.deepEqual(original[k].slice(0, 2), [0,0], k)
    assert.ok(quiet[k].every(v => v === 0), k)
    assert.ok(original[k].every((v,i) => Number.isFinite(v) &&
      Math.abs(v - scaled[k][i]) < 1e-8 * Math.max(1, v)), k)
  }
  assert.ok(original.band[10] > 60)
  assert.ok(original.count.slice(0, 9).every(x=>x === 0))
  const rise = extract(Float64Array.from({length:3*size}, (_,i) => (i%2)*(i<2*size?1:2)))
  assert.equal(rise.dQ[2],4)
  assert.equal(rise.dMean[2],4)
})

test('a full recording can use the same FFT grid as an excerpt', () => {
  const x = Float64Array.from({length: 24 * size}, (_,i) => Math.sin(i * i / 12345))
  const start = 3 * size
  const full = extract(x, undefined, start % hop)
  const excerpt = extract(x.subarray(start))
  assert.deepEqual(full.band.slice(3 + 9), excerpt.band.slice(9))
  assert.throws(() => extract(x, undefined, hop), RangeError)
})

test('strict thresholds include the hit block and reset a ten-block release', () => {
  const scores = Array(30).fill(1)
  scores[1] = scores[4] = scores[15] = scores[29] = 2
  assert.deepEqual(intervals(scores,1,3.04).clips,[
    {start:.1,end:1.5},{start:1.5,end:2.6},{start:2.9,end:3.04},
  ])
  assert.equal(fit([{values:scores, duration:3}]),2)
  assert.throws(() => fit([{values:[1e9],duration:.1}]))
})

test('a saved instant may come from the release alone and matched background gets no credit', () => {
  const values = Array(100).fill(0)
  values[84] = 1
  assert.deepEqual(nineSecondCheck(values,.5),{trigger:false,covered:true})
  values[89] = 1
  assert.deepEqual(nineSecondCheck(values,.5),{trigger:true,covered:true})
  assert.equal(trialScore(values,values,8875,.5).delay,null)
  assert.equal(trialScore(values,Array(100).fill(0),8875,.5).delay,125)
  assert.equal(trialScore(values,Array(100).fill(0),7800,.5).delay,null)
})
