export function intervals(scores, threshold, seconds = scores.length / 10) {
  const clips = []
  let hits = 0
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] <= threshold) continue
    hits++
    if (!clips.length || i >= clips.at(-1).end) clips.push({ start: i })
    clips.at(-1).end = i + 11
  }
  let saved = 0
  for (const clip of clips) {
    clip.start /= 10
    clip.end = Math.min(seconds, clip.end / 10)
    saved += clip.end - clip.start
  }
  return { clips, hits, saved, pct: 100 * saved / seconds }
}

// The same geometric grid for every score, including fractional spectral shifts.
const grid = Array.from({length: 10}, (_, i) =>
  [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8].map(x => x * 10 ** (i - 5))).flat()
export function fit(quiet, budget = 1) {
  const limit = grid.find(t => quiet.every(q => intervals(q.values, t, q.duration).pct <= budget))
  if (limit === undefined) throw new RangeError('No threshold meets the quiet budget')
  return limit
}

export function trialScore(mix, control, onset, threshold) {
  let delay = null, kept = 0
  const stop = onset + 2000
  let release = 0
  for (let i = Math.floor(onset / 100); i < mix.length; i++) {
    const time = (i + 1) * 100
    if (mix[i] > threshold && control[i] <= threshold) {
      if (delay === null && time - onset <= 500) delay = time - onset
      release = time + 1000
    }
    if (time <= release) kept += Math.max(0, Math.min(time, stop) - Math.max(time - 100, onset))
  }
  return { delay, kept: kept / 20 }
}

export function nineSecondCheck(scores, threshold) {
  const trigger = scores.slice(86, 93).some(x => x > threshold)
  const covered = intervals(scores, threshold).clips.some(c => c.start <= 9 && c.end > 9)
  return { trigger, covered }
}

export function scale(samples, change) {
  const out = new Float64Array(samples.length)
  let low = samples[0]
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i]
    if (change.pcm) out[i] = Math.max(-32768, Math.min(32767, Math.round(x * change.pcm)))
    else if (change.gain) out[i] = x * change.gain
    else {
      low += .25 * (x - low)
      out[i] = low + change.high * (x - low)
    }
  }
  return out
}
