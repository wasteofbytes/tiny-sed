export function score({ weights, bias }, features) {
  let z = bias
  for (let i = 0; i < weights.length; i++) z += weights[i] * features[i]
  return 1 / (1 + Math.exp(-z))
}

export function predict(model, features) {
  if (!features || model?.weights?.length !== features.length || !Number.isFinite(model.threshold)) return []
  return score(model, features) >= model.threshold ? ['no_activity'] : []
}
