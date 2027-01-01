# Hello Edge · DS-CNN for streaming AudioSet

**DS-CNN-S is the only published width under the weight budget.** See the [AudioSet validation](architecture-003.md) for measured size and accuracy. With ten outputs, its INT8 kernels alone take 21,888 bytes. M and L need 133,128 and 407,100 bytes respectively, already beyond the 100 KiB graph limit (102,400 bytes). These counts follow from [Arm’s model definitions](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/models.py#L996-L1104) and [training commands](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/train_commands.txt). For width C and B blocks, count `40C + B(9C + C²) + 10C` coefficients. Check the actual [export](../apps/classifier/edge_export.py) for biases, quantization data and graph overhead.

## What the paper measured

[Table 7](https://arxiv.org/pdf/1711.07128#page=13) reports single-label accuracy on [one-second Speech Commands recordings](https://arxiv.org/pdf/1711.07128#page=5) with ten keywords, silence and unknown. Dimensions below are time × feature. Each model keeps one channel width throughout.

| Model | Channels | 10 × 4 stem stride | DS blocks | First DS stride | Before pooling | Memory | MOps/inference | Test accuracy |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| S | 64 | 2 × 2 | 4 | 1 × 1 | 25 × 5 | 38.6 KB | 5.4 | 94.4% |
| M | 172 | 2 × 1 | 4 | 2 × 2 | 13 × 5 | 189.2 KB | 19.8 | 94.9% |
| L | 276 | 2 × 1 | 5 | 2 × 2 | 13 × 5 | 497.6 KB | 56.9 | 95.4% |

- [Arm’s 16 kHz defaults](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/train.py#L348-L357) and [DS-CNN settings](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/train_commands.txt) yield 49 frames of 10 MFCCs from 40 ms windows every 20 ms. [Arm’s frontend](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/input_data.py) uses the [TensorFlow MFCC defaults](https://github.com/tensorflow/tensorflow/blob/v1.8.0/tensorflow/core/ops/audio_ops.cc#L135-L143) of 40 mel filters spanning 20–4,000 Hz.
- [Arm’s implementation](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/models.py#L1020-L1104) follows the dense stem with 3 × 3 depthwise filters, one per channel, then a 1 × 1 pointwise convolution in each block. All block strides after the first are 1 × 1. Batch normalization and ReLU follow each convolution. Global averaging across both axes feeds a linear classifier trained with [softmax cross-entropy](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/train.py#L142-L145).
- The stem and [depthwise layers](https://github.com/tensorflow/tensorflow/blob/v1.8.0/tensorflow/contrib/layers/python/layers/layers.py#L2349-L2356) use [TensorFlow SAME](https://github.com/tensorflow/tensorflow/blob/v1.8.0/tensorflow/core/framework/common_shape_fns.cc#L36-L45). The stem pads 4 frames before and 5 after, plus 1 feature on each side for S or 1 before and 2 after for M/L. That time alignment uses future frames within the window.

[Sections 4.1–4.3](https://arxiv.org/pdf/1711.07128#page=6) assume 8-bit storage and reuse activation buffers. For S, this gives 22,016 weights + 588 biases + two 8,000-byte feature maps = 38,604 bytes. Its 2,656,768 multiply-accumulates (MACs) per window count as two operations each, plus 72,012 bias additions, consistent with 5.4 MOps. [Table 6 and the Cortex-M7 trial](https://arxiv.org/pdf/1711.07128#page=10) give no DS-CNN INT8 accuracy or device latency.

## What the earlier AudioSet runs tested

[Tiny and Small](../apps/classifier/edge_experiments.sh) use [32-band log-mel and PCEN](../apps/classifier/edge_features.py). [Tiny](../apps/classifier/edge_net.py) starts with a 3 × 3 stem at 16 channels, then four 3 × 3 separable blocks at 24, 32, 48 and 64 channels and two 3 × 1 blocks at 64. Small doubles each width. Their total stride is 16 × 32. Both use past-only time padding and ten independent sigmoid scores every 320 ms.

The [INT8 graphs](../apps/classifier/mcu/validation.csv) fit at 40,560 and 100,488 bytes. Their [benchmark macro-F1 after quantization-aware training](../apps/classifier/mcu/comparison.csv) was 55.71% and 62.02% respectively. Both designs downsample much more aggressively than S. We evaluated the constant-width networks on the [same clip and continuous playback tests](architecture-002.md#continuous-replay).
