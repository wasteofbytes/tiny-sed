# Confirm target sounds and label coverage

Type: research
Status: resolved

## Question

Which ten sounds and how many usable recordings are available from the source manifests?

## Answer

The [AudioSet-Strong-10 event manifests](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10#coverage-in-this-release) list 14,521 train and 2,161 evaluation clips. I joined each filename stem to the corresponding [Google AudioSet strong annotations](https://research.google.com/audioset/download_strong.html). Every segment ID matched and the two splits share no source video IDs.

Excluding whole clips with any Music event (`/m/04rlf`) removes 2,998 train and 545 evaluation clips, leaving **11,523 train and 1,616 evaluation candidates**. Counts below use each clip once per target, even when the event repeats. These are manifest counts. Audio availability and unannotated music remain unverified.

| Target | Train | Evaluation |
| --- | ---: | ---: |
| Alarm | 599 | 113 |
| Bark | 1,382 | 136 |
| Cough | 784 | 130 |
| Explosion | 536 | 78 |
| Gunshot | 893 | 99 |
| Laughter | 5,411 | 792 |
| Screaming | 462 | 87 |
| Vehicle horn | 897 | 120 |
| Whispering | 653 | 107 |
| Whistling | 838 | 97 |

Of these candidates, **912 train and 139 evaluation clips** have multiple distinct targets. In **285 train and 53 evaluation clips**, two distinct targets overlap for a positive duration based on the event intervals in [train_events.csv](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10/blob/main/train_events.csv) and [eval_events.csv](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10/blob/main/eval_events.csv).

For the implemented run, [preparation](../../../apps/classifier/prepare.py) additionally excludes singing, humming and choir labels. This leaves 11,283 training candidates and 1,571 evaluation candidates. Screaming is the smallest training class with 447 positives. Explosion has the fewest evaluation positives with 77. All 1,500 selected files were downloaded and decoded.
