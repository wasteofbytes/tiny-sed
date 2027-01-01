# Establish balanced sampling and evaluation splits

Type: grilling
Status: resolved
Blocked by: 01

## Question

How should a file with two sounds count toward the requested 1,000 files?

## Answer

The approved experiment uses 100 primary slots per class, 20 validation slots per class and 30 evaluation slots per class. Allocate each video once. Retain all co-occurring targets. The [manifest](../../../apps/classifier/manifest.csv) has 80 two-label training clips and 920 single-label clips. All ten targets have 108 positives. Use official training videos for training and validation and official evaluation videos for testing.

The waveform check found two test uploads that duplicated a validation clip despite distinct video IDs. Before evaluation, both were replaced with unused official evaluation clips matching the original tags and overlap status. All selected waveforms are now distinct.
