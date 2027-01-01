import { relativeTrigger } from './relative.mjs'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { budgets, frames, hop, rate, scores, stepPower } from './features.mjs'

test('the integer trigger matches the −51 dBFS decision on a 100 ms buffer', () => {
  const block = new Int16Array(2400)
  assert.equal(Math.ceil(199 * 32768 ** 2 * 10 ** -5.1), 1697278)
  for (const delta of [0, 92, 93, 65535]) {
    block.fill(-32768)
    for (let i = 12; i < block.length; i += 24) block[i] += delta
    const power = stepPower(block, 0, block.length)
    assert.equal(power, delta ** 2 / 32768 ** 2)
    assert.equal(power > 10 ** -5.1, 199 * delta ** 2 >= 1697278)
  }
})

test('steady tones have stable bin counts and a sudden onset increases variance', () => {
  const samples = new Int16Array(2 * rate)
  for (let i = rate; i < samples.length; i++)
    samples[i] = Math.round(5000 * Math.sin(2 * Math.PI * 375 * i / rate))
  const rows = frames(samples)
  assert.equal(rows[0].counts[-70], 0)
  assert.equal(rows.at(-1).counts[-70], 3)
  for (const ms of budgets) {
    const { values, times } = scores(samples, rows, ms)
    const v = values['count -70']
    assert.ok(times[0] >= ms / 1000 && times[0] < ms / 1000 + hop / rate)
    assert.ok(v.every((x, i) => times[i] > 1 || x === 0))
    assert.ok(Math.max(...v) > 0)
    assert.equal(v.at(-1), 0)
    assert.ok(Object.values(values).every(a => a.every(Number.isFinite)))
  }
})

test('relative trigger adapts to a steady background at different gains', () => {
  for (const gain of [0.125, 1, 16]) {
    const trigger = relativeTrigger()
    const block = x => Float64Array.from({ length: 2400 }, (_, i) => gain * (90 + (i % 2) * x))
    assert.throws(() => trigger([]), RangeError)
    assert.equal(trigger(block(2)), false)
    assert.equal(trigger(block(2)), false)
    assert.equal(trigger(block(4)), true)
    for (let i = 0; i < 9; i++) trigger(block(4))
    assert.equal(trigger(block(4)), false)
    assert.equal(trigger(block(0)), false)
  }
})
