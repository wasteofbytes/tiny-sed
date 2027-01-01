# Tiny multi-label audio classifier

Label: wayfinder:map

## Destination

Train the PDF's compact model from scratch on 1,000 AudioSet recordings and measure ten-class, whole-recording performance on held-out videos.

## Notes

The user approved implementation of the proposed plan. Use local Markdown tracking, the supplied PDF, the research skill for source checks and the approved experiment protocol for decisions. See the [classifier](../../apps/classifier/README.md) for code and results.

## Decisions so far

- [Confirm target sounds and label coverage](issues/01-coverage.md) — The ten classes have sufficient annotated clips in both source splits.
- [Establish balanced sampling and evaluation splits](issues/02-splits.md) — Allocate each recording once and preserve all target tags.
- [Resolve missing CNN architecture details](issues/03-cnn.md) — The five-layer CNN has 16,946 trainable parameters.
- [Agree on accuracy and success criteria](issues/04-metrics.md) — Score the complete recording with macro-F1 and exact match.
- [Establish the training and evaluation protocol](issues/05-protocol.md) — Select checkpoints and thresholds on validation recordings only.

## Not yet specified

## Out of scope

INT8 export, hardware deployment, annotator changes and recreating an unavailable earlier CNN.
