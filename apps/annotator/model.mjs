import { score } from './src/predict.mjs'

const precisionTarget = 0.95

// Fit standardized, L2-regularized logistic regression on this training fold only.
function fit(rows) {
  if (!rows.some(r => r.y) || !rows.some(r => !r.y)) return null
  const n = rows.length
  const mean = rows[0].x.map((_, j) => rows.reduce((s, r) => s + r.x[j], 0) / n)
  const scale = mean.map((m, j) => Math.sqrt(rows.reduce((s, r) => s + (r.x[j] - m) ** 2, 0) / n) || 1)
  const inputs = rows.map(r => r.x.map((v, j) => (v - mean[j]) / scale[j]))
  const weights = mean.map(() => 0)
  const model = { weights, bias: 0 }
  for (let step = 0; step < 200; step++) {
    const gradient = weights.map(w => 0.02 * w * n)
    let offset = 0
    for (let i = 0; i < n; i++) {
      const error = score(model, inputs[i]) - rows[i].y
      offset += error
      for (let j = 0; j < weights.length; j++) gradient[j] += error * inputs[i][j]
    }
    for (let j = 0; j < weights.length; j++) weights[j] -= 0.2 * gradient[j] / n
    model.bias -= 0.2 * offset / n
  }
  // Fold normalization into the coefficients for browser inference.
  for (let j = 0; j < weights.length; j++) {
    weights[j] /= scale[j]
    model.bias -= mean[j] * weights[j]
  }
  return model
}

// Keep every clip of a recording on the same side of each split.
function heldOut(rows, tune) {
  const names = [...new Set(rows.map(r => r.name))]
  const folds = new Map(names.map((name, i) => [name, i % 10]))
  const predictions = []
  for (const fold of new Set(folds.values())) {
    const training = rows.filter(r => folds.get(r.name) !== fold)
    const model = fit(training)
    if (!model) return []
    // The test recording must also stay out of threshold selection.
    const threshold = tune ? chooseThreshold(heldOut(training, false)) : 0
    for (const row of rows) {
      if (folds.get(row.name) !== fold) continue
      const value = score(model, row.x)
      if (value >= threshold) predictions.push({ ...row, value })
    }
  }
  return predictions
}

function chooseThreshold(predictions) {
  predictions.sort((a, b) => b.value - a.value)
  let correct = 0
  let threshold = Infinity
  for (let i = 0; i < predictions.length; i++) {
    const { value, y } = predictions[i]
    if (value < 0.90) break
    correct += y
    if (value !== predictions[i + 1]?.value && correct / (i + 1) >= precisionTarget) threshold = value
  }
  return threshold
}

export function train(rows) {
  const suggestions = heldOut(rows, true)
  const positives = rows.filter(r => r.y).length
  const mistakes = suggestions.filter(r => !r.y).map(r => r.name + ' ' + r.start)
  const count = suggestions.length
  const correct = count - mistakes.length
  const recordings = new Set(suggestions.map(r => r.name)).size
  const precision = count ? correct / count : 0
  const metrics = {
    clips: rows.length, positives, suggestions: count, recordings, precision,
    recall: positives ? correct / positives : 0, coverage: rows.length ? count / rows.length : 0, mistakes,
  }
  let model = null
  if (precision >= precisionTarget && count >= 20 && recordings >= 2) {
    const threshold = chooseThreshold(heldOut(rows, false))
    if (Number.isFinite(threshold)) model = { ...fit(rows), threshold }
  }
  return { model, metrics }
}
