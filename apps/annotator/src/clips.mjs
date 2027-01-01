export const clipSeconds = 5

export function clipCount(duration, seconds = clipSeconds) {
  return Math.floor(duration / seconds)
}

export function clock(seconds) {
  return String(Math.floor(seconds / 60)).padStart(2, '0') + ':' +
    String(seconds % 60).padStart(2, '0') + '.00'
}
