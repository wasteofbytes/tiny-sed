"""One causal multi-label student. A step consumes 16 frames (320 ms)."""

import torch.nn.functional as F
from torch import nn

from prepare import CLASSES


def pad_right(c):
    if c.kernel_size == (10, 4):
        return 1
    return (
        0 if getattr(c, "valid_freq", False) or c.kernel_size[1] % 2 == 0 else c.kernel_size[1] // 2
    )


def pad_left(c, w):
    if not pad_right(c):
        return 0
    if c.kernel_size == (10, 4):
        return 1
    if c.kernel_size[1] == 5:
        return 2
    return int(c.kernel_size[1] == 3 and (c.stride[1] == 1 or w % 2))


class Student(nn.Module):
    def __init__(
        self,
        width=1,
        mode="log",
        temporal=2,
        dense=False,
        hybrid=False,
        compact=False,
        slim=False,
        channels=12,
        dscnn=None,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        cin = 2 if mode == "both" else 1

        def conv(out, kernel, stride=(1, 1), depth=False):
            nonlocal cin
            layer = nn.Conv2d(cin, out, kernel, stride, groups=cin if depth else 1, bias=False)
            self.layers.append(nn.Sequential(layer, nn.BatchNorm2d(out), nn.ReLU()))
            cin = out

        self.pool_layers = range(4 if hybrid else 0)
        if compact or slim:
            self.pool_layers = range(3)
            conv(channels, (5, 5), (2, 2))
            conv(channels * 2, (3, 3))
            conv(channels * 4, (3, 3))
            conv(channels * 6, (3, 3 if slim else 4))
            self.layers[-1][0].valid_freq = slim
            conv(channels * 8, (1, 2 if slim else 1))
        elif dscnn:
            self.pool_layers = (0, 2, 4)
            conv(16 if dscnn == "64" else 32, (10, 4), (2, 2))
            for block, out in enumerate((64, 96, 128, 128)):
                reduce_freq = block >= (2 if dscnn == "64" else 3)
                conv(cin, (3, 3), (1, 2 if reduce_freq else 1), depth=True)
                conv(out, (1, 1))
        elif hybrid:
            for size in [12, 24, 40, 56]:
                conv(size, (3, 3))
            conv(80, (1, 2))
        else:
            conv(16 * width, (3, 3), (2, 2))
        sizes = [80] * temporal if hybrid else [24, 32, 48, 64] + [64] * temporal
        for i, size in enumerate([] if compact or slim or dscnn else sizes, len(self.pool_layers)):
            kernel = (3, 3 if i < 4 else 1)
            stride = (2 if i < 3 else 1, 2 if i < 4 else 1)
            if dense:
                conv(size * width, kernel, stride)
            else:
                conv(cin, kernel, stride, depth=True)
                conv(size * width, (1, 1))
        self.head = nn.Conv2d(cin, len(CLASSES), 1)
        self.dropout = nn.Dropout2d(0.3 if compact or slim or dscnn else 0.15)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            c = layer[0]
            if c.kernel_size[0] > 1:
                freq = pad_right(c)
                x = F.pad(x, (pad_left(c, x.size(3)), freq, c.kernel_size[0] - c.stride[0], 0))
            x = layer(x)
            if i in self.pool_layers:
                x = F.max_pool2d(x, 2)
        return self.head(self.dropout(x)).mean(-1).transpose(1, 2)


def pool(logits):
    p = logits.sigmoid()
    return p.square().sum(1) / p.sum(1).clamp_min(1e-8)


def select_view(x, mode):
    return x[:, {"both": slice(None), "log": slice(0, 1), "pcen": slice(1, 2)}[mode]]


def same(x, c):
    # TensorFlow SAME puts the extra cell on the right or bottom.
    def pad(size, k, s):
        total = max(k - 1 - (size - 1) % s, 0)
        return total // 2, total - total // 2

    return F.pad(
        x,
        (
            *pad(x.size(3), c.kernel_size[1], c.stride[1]),
            *pad(x.size(2), c.kernel_size[0], c.stride[0]),
        ),
    )
