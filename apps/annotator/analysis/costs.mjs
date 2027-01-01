// Standalone streaming implementations at 24 kHz. Count history separately from FFT workspace.
// Each row gives FFT use, retained float32 features and the main work after any shared transform.
const resources = {
  rms:      [0, 9, '24000 squares/s'],
  aMean:    [1, 9, '511 weighted bins per spectrum'],
  aQ:       [1, 9, '511 weighted bins per spectrum and quartile'],
  dMean:    [0, 9, '23990 squared differences/s and running mean'],
  dQ:       [0, 9, '23990 squared differences/s and quartile'],
  second:   [0, 9, '23980 squared second differences/s'],
  teager:   [0, 9, '23980 two-product energy terms/s and centering'],
  cv:       [0, 0, '23900 squared differences/s and 100 subblock energies/s'],
  crest:    [0, 0, '23990 squared differences/s and peak tracking'],
  kurt:     [0, 0, '23990 squares and fourth powers/s'],
  count:    [1, 45, 'median of 511 bins per frame and count variance'],
  flux:     [1, 511, '511 magnitude differences per adjacent frame pair'],
  entropy:  [1, 9, '511 power-log terms per frame'],
  flatness: [1, 9, '511 logs per frame'],
  centroid: [1, 9, '511 first-moment terms per spectrum'],
  width:    [1, 9, '511 first and second moments per spectrum'],
  js:       [1, 9 * 511, '511 historical bin means and up to 1022 logs per block'],
  band:     [1, 9 * 7, 'sum 506 bins into seven bands per spectrum and seven quartiles per block'],
  pair:     [1, 9 * 7, 'same seven bands plus second highest ratio'],
  ac:       [0, 9 * 8, 'eight lags with three products per sample pair'],
}
export function cost(keys) {
  const rows = keys.map(k => resources[k])
  return {
    fftPerSec: rows.some(r => r[0]) ? 24000 / 512 : 0,
    historyBytes: 4 * rows.reduce((s, r) => s + r[1], 0),
    work: rows.map(r => r[2]).join(' + '),
  }
}
