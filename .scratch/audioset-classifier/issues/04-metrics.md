# Agree on accuracy and success criteria

Type: grilling
Status: resolved
Blocked by: 01

## Question

How should multi-label accuracy and overlap performance be assessed?

## Answer

The approved plan uses macro-F1 as the primary measure, with 0.80 as the target. Report the fraction of recordings whose complete predicted tag set is correct, micro-F1, macro average precision and per-class precision and recall. Report exact match and micro-F1 separately on recordings where distinct annotated targets coincide for positive duration. Those scores measure whole-file tags. They do not measure localization.
