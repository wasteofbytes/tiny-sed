// Feed one nonnegative energy per 100 ms. Reset at each new stream.
export function relativeRise(factor) {
  const history = []
  return energy => {
    // A lower quartile keeps a short burst from raising its own reference too quickly.
    const sorted = history.toSorted((a, b) => a - b)
    const trigger = sorted.length >= 2 && energy > factor * sorted[Math.floor(sorted.length / 4)]
    history.push(energy)
    if (history.length > 9) history.shift()
    return trigger
  }
}

// Feed consecutive 100 ms blocks of 24 kHz mono samples.
export function relativeTrigger(factor = 3) {
  const rise = relativeRise(factor)
  return block => {
    if (block.length !== 2400) throw new RangeError('Expected 2400 samples')
    let energy = 0
    for (let i = 1; i < block.length; i++) energy += (block[i] - block[i - 1]) ** 2
    return rise(energy)
  }
}
