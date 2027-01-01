"""One ten-second clip -> nine log-mel windows -> ten recording-level scores."""
import torch
from torch import nn
from torchaudio.transforms import MelSpectrogram

from prepare import CLASSES


class LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400,
                                  hop_length=160, n_mels=40, center=False)

    def forward(self, audio):
        windows = audio.unfold(1, 32000, 16000)
        return self.mel(windows).clamp_min(1e-8).log().transpose(-1, -2).contiguous()


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(40))
        self.register_buffer("std", torch.ones(40))
        layers = []
        channels = 1
        for i, (filters, kernel) in enumerate([(8, 3), (16, (3, 4)), (24, 3), (32, 3), (32, 2)]):
            layers.extend([nn.Conv2d(channels, filters, kernel, stride=2 if i == 0 else 1,
                                     padding=1 if i < 4 else 0, bias=False),
                           nn.BatchNorm2d(filters), nn.ReLU(inplace=True)])
            if i < 3:
                layers.append(nn.MaxPool2d(2))
            channels = filters
        self.cnn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(64, len(CLASSES)), nn.Sigmoid())

    def forward(self, features):
        batch, windows, time, bands = features.shape
        x = (features - self.mean) / self.std
        x = self.cnn(x.reshape(batch * windows, 1, time, bands)).squeeze(-1)
        x = torch.cat([x.mean(-1), x.amax(-1)], dim=1)
        p = self.head(x).reshape(batch, windows, -1)
        return p.square().sum(1) / p.sum(1).clamp_min(1e-8)


def loss(scores, targets):
    known = targets >= 0
    if not known.any():
        return scores[known].sum()
    return nn.functional.binary_cross_entropy(scores[known], targets[known])
