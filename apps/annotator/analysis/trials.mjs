import { rate } from './features.mjs'

// Rotate through the full quiet recording. Copy samples so replay cannot alter a source.
export function segment(quiet, seconds, seed) {
  const count = Math.round(rate * seconds)
  const start = Math.floor((seed * 13 % 37) / 37 * (quiet.length - count))
  return new Float64Array(quiet.subarray(start, start + count))
}

function addHum(x, hz, mode) {
  for (let i = 0; i < x.length; i++) {
    const t = i / rate, angle = 2 * Math.PI * hz * t
    let gain = 1
    if (mode === 'switched') gain = t >= 2 && t < 5 ? 1 : 0
    if (mode === 'pulsing') gain = .55 + .45 * Math.sin(Math.PI * t)
    x[i] += 3000 * gain * (Math.sin(angle) + .25 * Math.sin(2 * angle) + .1 * Math.sin(3 * angle))
  }
}

export function* nuisance(control) {
  for (const hz of [50, 60]) {
    for (const mode of ['steady', 'switched', 'pulsing']) {
      const x = control.slice()
      addHum(x, hz, mode)
      yield [hz + ' Hz ' + mode, x]
    }
  }
  const ramp = control.slice(), step = ramp.slice()
  for (let i = 0; i < ramp.length; i++) {
    ramp[i] *= 2 ** (i / (2 * rate) - 2)
    if (i >= 2 * rate && i < 5 * rate) step[i] *= 4
  }
  yield ['gradual rise', ramp]
  yield ['gain step', step]
}

function events(active) {
  const events = []
  for (const sec of [0, 25, 71.8, 133.2, 268.4, 292.45]) {
    const start = Math.round(sec * rate)
    const x = new Float64Array(active.subarray(start, start + rate / 2))
    const mean = x.reduce((s, v) => s + v, 0) / x.length
    for (let i = 0; i < x.length; i++) x[i] = (x[i] - mean) * Math.min(1, i / 240, (x.length - 1 - i) / 240)
    events.push(['clip ' + sec, x])
  }
  const impulse = new Float64Array(240)
  for (let i = 0; i < impulse.length; i++)
    impulse[i] = 3000 * Math.exp(-i / 35) * Math.sin(2 * Math.PI * 3200 * i / rate)
  events.push(['impact', impulse])
  const tone = new Float64Array(2 * rate)
  for (let i = 0; i < tone.length; i++)
    tone[i] = 1200 * Math.min(1, i / 240, (tone.length - 1 - i) / 240) * Math.sin(2 * Math.PI * 500 * i / rate)
  events.push(['sustained', tone])
  return events
}

export function* trials(quiet, active) {
  let seed = 0
  for (const [source, signal] of events(active)) {
    for (const phase of [0, 25, 50, 75]) {
      const onset = 1200 + phase
      const background = segment(quiet, source === 'sustained' ? 3.4 : 1.9, ++seed)
      for (const hum of [0, 50, 60]) {
        const control = background.slice()
        if (hum) addHum(control, hum, 'steady')
        const variants = [1, .25, .0625].map(gain => {
          const mix = control.slice()
          for (let j = 0; j < signal.length; j++) mix[onset * 24 + j] += gain * signal[j]
          return { mix, gain }
        })
        yield { source, onset, hum, control, variants }
      }
    }
  }
}
