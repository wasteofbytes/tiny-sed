"""Full-clip CNN trained with both event times and recording tags."""
import math

import torch
from torch import nn
from torchaudio.functional import lfilter
from torchaudio.transforms import MelSpectrogram

from prepare import CLASSES


class Features(nn.Module):
    def __init__(self, mode, bands=64):
        super().__init__()
        self.mode = mode
        self.mel = MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400,
                                  hop_length=323, n_mels=bands, f_min=40, power=1.0)

    def forward(self, audio):
        mag = self.mel(audio)[..., :496]
        channels = []
        if self.mode in ("log", "both"):
            floor = mag.amax((1, 2), keepdim=True) * 1e-4
            channels.append(torch.maximum(mag, floor).clamp_min(1e-6).log())
        if self.mode in ("pcen", "both"):
            # Exponential smoother with a 400 ms time constant, initialized from the first 200 ms.
            start = mag[..., :10].mean(-1, keepdim=True)
            a = mag.new_tensor([1., -0.95])
            b = mag.new_tensor([0.05, 0.])
            smooth = lfilter(mag - start, a, b, clamp=False) + start
            channels.append((mag / smooth.clamp_min(1e-5).pow(0.98) + 2).sqrt() - math.sqrt(2))
        x = torch.stack(channels, dim=1).transpose(2, 3)
        if x.size(-1) != 64:
            # Keep the CNN and parameter count fixed for the mel resolution comparison.
            x = nn.functional.interpolate(x, size=(496, 64), mode="bilinear", align_corners=False)
        std, mean = torch.std_mean(x, dim=(2, 3), keepdim=True)
        return ((x - mean) / std.clamp_min(1e-5)).contiguous()


class EventCNN(nn.Module):
    def __init__(self, mode, width, dropout, pooling="smooth", windows=False):
        super().__init__()
        self.pooling = pooling
        self.windows = windows
        channels = 2 if mode == "both" else 1
        blocks = []
        for i, (mult, kernel, pad) in enumerate([(1, 5, 2), (2, 3, 1), (4, 3, 1),
                                                   (6, 3, (1, 0)), (8, (1, 2), 0)]):
            out = width * mult
            blocks.extend([nn.Conv2d(channels, out, kernel, stride=2 if i == 0 else 1,
                                     padding=pad, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU(inplace=True)])
            if i < 3:
                blocks.append(nn.MaxPool2d(2))
            channels = out
        self.net = nn.Sequential(*blocks, nn.Dropout2d(dropout), nn.Conv2d(channels, len(CLASSES), 1))

    def logits(self, x):
        if self.windows:
            # Five seven-bin chunks, overlapping at one bin. Restore each of the 31 bins once.
            chunks = x.unfold(2, 112, 96).permute(0, 2, 1, 4, 3).flatten(0, 1)
            parts = self.net(chunks).squeeze(-1).transpose(1, 2).unflatten(0, (len(x), 5))
            frames = torch.cat([parts[:, :, :6].flatten(1, 2), parts[:, -1, 6:]], dim=1)
        else:
            frames = self.net(x).squeeze(-1).transpose(1, 2)
        if self.pooling == "linear":
            p = frames.sigmoid()
            clip = torch.logit(p.square().sum(1) / p.sum(1).clamp_min(1e-8), eps=1e-6)
        else:
            clip = (torch.logsumexp(2 * frames, dim=1) - math.log(frames.shape[1])) / 2
        return clip, frames

    def forward(self, x):
        return self.logits(x)[0].sigmoid()
