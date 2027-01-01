import { parentPort, workerData } from 'node:worker_threads'
import { fit, recordingFolds, chooseThreshold } from '../annotator/model.mjs'
import { spaces } from '../annotator/storage.mjs'
import { examples } from '../annotator/train.mjs'
import { format } from './src/clips.mjs'
import { winner } from './src/predict.mjs'

const target = 0.8

function fitAll(rows) {
  const classifiers = {}
  for (const label of format.labels) {
    const model = fit(rows.map(({ x, y }) => ({ x, y: Number(y === label) })))
    if (model) classifiers[label] = model
  }
  return classifiers
}

function thresholdsFor(predictions) {
  const thresholds = {}
  for (const label of format.labels) {
    const winners = predictions.filter(p => p.label === label)
    const threshold = chooseThreshold(winners, target, 0.5)
    if (Number.isFinite(threshold)) thresholds[label] = threshold
  }
  return thresholds
}

// Only the winning class contributes to precision, just as in the browser.
function heldOut(rows, tune) {
  const results = []
  for (const { training, test } of recordingFolds(rows)) {
    const classifiers = fitAll(training)
    const thresholds = tune && thresholdsFor(heldOut(training, false))
    for (const row of test) {
      const best = winner(classifiers, row.x)
      if (!best || (tune && !(best.value >= thresholds[best.label]))) continue
      results.push({ ...best, name: row.name, y: Number(row.y === best.label) })
    }
  }
  return results
}

export function trainLite(rows) {
  const thresholds = {}
  const metrics = {}
  const validation = heldOut(rows, true)
  const candidates = thresholdsFor(heldOut(rows, false))
  for (const label of format.labels) {
    const suggestions = validation.filter(p => p.label === label)
    const count = suggestions.length
    const recordings = new Set(suggestions.map(p => p.name)).size
    const precision = count ? suggestions.filter(p => p.y).length / count : 0
    metrics[label] = { count, recordings, precision }
    if (count >= 20 && recordings >= 2 && precision >= target && Number.isFinite(candidates[label])) {
      thresholds[label] = candidates[label]
    }
  }
  const model = Object.keys(thresholds).length ? { classifiers: fitAll(rows), thresholds } : null
  return { model, metrics }
}

if (import.meta.main && parentPort) {
  const rows = await examples(spaces, workerData, undefined, format)
  const { model, metrics } = trainLite(rows)
  console.log('Lite validation', metrics, model?.thresholds ?? 'suggestions disabled')
  parentPort.postMessage(model)
}
