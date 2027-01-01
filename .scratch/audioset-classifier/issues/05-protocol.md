# Establish the training and evaluation protocol

Type: grilling
Status: resolved
Blocked by: 02, 03, 04

## Question

How should the model, checkpoint and thresholds be selected without using the held-out test data?

## Answer

The approved plan calls for AdamW at 0.001 with eight files per step. Train seeds 42, 43 and 44 for up to 50 epochs each with eight epochs of patience. Save the epoch with highest validation mAP per seed, then select the best of those three. Use per-class validation F1 to set cutoffs and score the chosen checkpoint once on the held-out split.
