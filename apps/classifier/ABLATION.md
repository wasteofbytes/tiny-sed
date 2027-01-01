# What changed the AudioSet scores?

The [comparison report](IMPACT.md) estimates what happens when one part of the final training recipe changes. This is a separate study. It leaves the original and tuned production checkpoints unchanged.

## Reproduce the study

Use the environment in [the README](README.md). The study needs the original and tuned checkpoints, including the individual trial files, original evaluation predictions, and the two training manifests. The study bundle also includes the fitted comparison models and cached predictions.

```bash
python prepare.py --expanded
python contribution.py prepare
for name in original_data narrow clip_only bands40 no_pcen no_log no_shift no_mask low_rate low_dropout light_frames constant_rate small_batch repeat_data linear windows; do
    python ablate.py "$name" || exit 1
done
python contribution.py score
python impact_stats.py
python -m unittest -v
```

With the study bundle, skip the training loop to rescore the saved models. To reproduce only the reported statistics, run `python impact_stats.py` against the included `runs/ablation/scores.npz`. No WAVs are needed for that step. Output CSVs store proportions. Multiply differences by 100 for percentage points.

## Recordings and controls

The original 2,000 training and 200 validation clips remained fixed except in the two data comparisons. [The additional audit sample](audit.csv) uses the same sources, target IDs and exclusions as [the baseline](README.md). It was drawn from the remaining Google evaluation recordings with seed 797 and 30 primary slots per class. Two duplicate cough waveforms were replaced with unused clips with the same tag. All 2,800 source video IDs and decoded waveforms were distinct. The 300 audit recordings were never used for fitting, checkpoint choice or threshold tuning.

The reference is the strongest individual trial, `both`, at its selected epoch 18. Each of the 16 variants trains from scratch with seed 42, the same 18 epochs and the same 26-epoch cosine schedule up to that point unless specified. The reference epoch was chosen on validation. The alternatives were evaluated at that fixed epoch, so these results do not tell us how well each alternative could do with its own training budget or a separate hyperparameter search.

- **Data.** The original 1,000 clips are compared at equal epochs and separately with every clip repeated twice to equalize the number of examples and optimizer steps.
- **Network.** Channel multipliers stay fixed when the first layer drops from 16 to 6 filters. This gives a 15,514-parameter version of the new network. The original 16,946-parameter architecture is used for the overall comparison only.
- **Features.** Muting one channel before training and inference preserves input shape and initial weights. The 40-band condition resamples those 40 bands to 64 positions before standardization, so the CNN geometry stays fixed.
- **Event timing.** The frame loss weight is changed from 5 to 0 or 3. All variants retain the same whole-file tag objective.
- **Context and pooling.** The short-context control runs five overlapping seven-bin chunks of about 2.26 seconds and retains each time bin once. It isolates a shorter CNN context with the full-clip features fixed. It approximates the old two-second windowing. The linear pooling control uses the old sum-of-squares over sum rule on the new network's 31 bins.
- **Augmentation and optimization.** Time shifts and frequency masking are removed separately. Other trials change the initial learning rate, dropout, cosine decay or batch size. Holding epochs constant means changing the batch size also changes the optimizer step count.

Every training variant gets the same two-parameter threshold search on validation. A supplementary comparison uses a fixed 0.25 cutoff to isolate sensitivity to calibration. The ensemble and member-removal tests keep the deployed cutoffs identical. The older per-class rule is recalibrated from the ensemble's own validation scores. The original classifier already used tuned cutoffs.

## Reading the evidence

Each pair is scored on the same recordings. Macro-F1 is the primary outcome. Mean average precision (mAP) describes ranking before thresholding. Exact match requires every predicted tag on a recording to be right. Pooled scores are computed from all 600 recordings together. They are not averages of the two cohort scores.

The 95% intervals are paired percentile bootstrap intervals. Resample whole recordings within the 20 cohort-by-primary-class groups, with 20,000 draws for macro-F1 and exact match, and 5,000 for mAP. Intervals are pointwise. For the primary outcome, a two-sided paired permutation test randomly exchanges the complete predictions of the two classifiers within each clip 20,000 times. Holm correction covers all 24 macro-F1 comparisons together at 5%. An interval can exclude zero even when a result does not survive correction.

These comparisons measure sample uncertainty conditional on the fitted models, annotations and selected thresholds. One training seed cannot establish how stable the effects are across repeated training. Moving from the old to the new system changes many interacting choices. The comparisons are local effects and must not be added together. The original framing, normalization and convolution changes are not all separable. The benchmark excludes background-only clips and uses published labels without independent human review.
