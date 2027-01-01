import { clipCount, clock } from '../../annotator/src/clips.mjs'

export const format = { clipSeconds: 3, labels: ['activity', 'no_activity', 'speech'] }

export function count(file) {
  return clipCount(file.duration, format.clipSeconds)
}

// Search once around the day, starting just after the selected clip.
export function nextClip(files, index = 0, after = -1) {
  for (let step = 0; step < files.length; step++) {
    const i = (index + step) % files.length
    const file = files[i]
    if (file.rows.length >= count(file)) continue
    const saved = new Set(file.rows.map(row => row.start))
    for (let n = 0; n < count(file); n++) {
      const clip = (n + (step ? 0 : after + 1)) % count(file)
      if (!saved.has(clock(clip * format.clipSeconds))) return { index: i, clip }
    }
  }
  return null
}
