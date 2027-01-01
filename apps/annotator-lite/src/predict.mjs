import { score } from '../../annotator/src/predict.mjs'
import { format } from './clips.mjs'

// A disabled winner must not promote a lower-scoring label.
export function winner(classifiers, features) {
  let label = null, value = -Infinity
  for (const candidate of format.labels) {
    const model = classifiers[candidate]
    if (!model) continue
    if (model.weights.length !== features.length) return null
    const result = score(model, features)
    if (result === value) label = null
    if (result > value) {
      label = candidate
      value = result
    }
  }
  return label ? { label, value } : null
}

export function predict(model, features) {
  if (!model || !features) return null
  const best = winner(model.classifiers, features)
  if (!best) return null
  const threshold = model.thresholds[best.label]
  return Number.isFinite(threshold) && best.value >= threshold ? best.label : null
}
