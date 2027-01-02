// Only process the playback copy. The spectrogram and model need the original levels.
export function levelClip(samples, rate) {
  // Two high-pass stages keep the recorder's low-frequency rumble from setting the gain.
  const alpha = 1 - Math.exp(-2 * Math.PI * 55 / rate)
  for (let pass = 0; pass < 2; pass++) {
    let low = samples[0]
    for (let i = 0; i < samples.length; i++) {
      low += alpha * (samples[i] - low)
      samples[i] -= low
    }
  }

  // Measure the loudest 100 ms before playback so a sudden sound after silence stays quiet.
  const window = Math.round(rate * 0.1)
  let power = 0, loudest = 0, peak = 0
  for (let i = 0; i < samples.length; i++) {
    peak = Math.max(peak, Math.abs(samples[i]))
    power += samples[i] ** 2
    if (i >= window) power -= samples[i - window] ** 2
    loudest = Math.max(loudest, power)
  }
  if (!peak) return

  // Use one gain throughout, targeting -36 dBFS RMS with a -22 dBFS sample ceiling.
  const gain = Math.min(24, 0.016 / Math.sqrt(loudest / window), 0.08 / peak)
  const fade = Math.round(rate * 0.005)
  for (let i = 0; i < samples.length; i++) {
    samples[i] *= gain * Math.min(1, i / fade, (samples.length - 1 - i) / fade)
  }
}
