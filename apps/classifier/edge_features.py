"""Causal feature cache. No statistic uses evaluation clips or future audio."""

import argparse
import csv

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from prepare import DATA, read_audio
from scale import MANIFEST
from train import RUNS
from wide import splits

OUT = RUNS / "edge"
# sampling rate, FFT length, time window, bands
FRONTS = {
    "base": (16000, 512, 400, 32),
    "short": (16000, 256, 256, 32),
    "8k": (8000, 256, 200, 32),
    "win": (16000, 512, 256, 32),
    **{str(n): (16000, 512, 400, n) for n in (24, 40, 64)},
}


def training_rows():
    with MANIFEST.open() as f:
        return list(csv.DictReader(f))


def bank(front):
    rate, fft, _win, bands = FRONTS[front]
    return AF.melscale_fbanks(fft // 2 + 1, 40, rate / 2, bands, rate)


def mel(audio, front):
    rate, fft, win, _bands = FRONTS[front]
    if rate == 8000:
        audio = AF.resample(audio, 16000, rate)
    hop = rate // 50
    # Frames end on the 20 ms clock. Left-pad only at stream start.
    frames = F.pad(audio, (win - hop, 0)).unfold(1, win, hop)
    spectrum = torch.fft.rfft(frames * torch.hann_window(win), n=fft)
    return spectrum.abs() @ bank(front)


def channels(m):
    # The first measured magnitude initializes the per-band state.
    start = m[:, :1]
    smooth = (
        AF.lfilter(
            (m - start).transpose(1, 2),
            m.new_tensor([1.0, -0.95]),
            m.new_tensor([0.05, 0.0]),
            clamp=False,
        ).transpose(1, 2)
        + start
    )
    pcen = (m / smooth.clamp_min(1e-5).pow(0.98) + 2).sqrt() - 2**0.5
    return torch.stack([m.clamp_min(1e-5).log(), pcen], 1)


def cache(front):
    train = training_rows()
    rows = train + splits()[1]
    out = torch.empty(len(rows), 2, 496, FRONTS[front][-1], dtype=torch.float16)
    for i in range(0, len(rows), 24):
        audio = np.stack([read_audio(DATA / r["path"]) for r in rows[i : i + 24]])
        m = mel(torch.from_numpy(audio), front)
        out[i : i + 24] = channels(m[:, :496])
    # One affine transform per channel, folded into the MCU input quantizer.
    parts = out[: len(train)].split(64)
    mean = sum(t.float().sum((0, 2, 3)) for t in parts) / out[: len(train), 0].numel()
    var = (
        sum(t.float().square().sum((0, 2, 3)) for t in parts) / out[: len(train), 0].numel()
        - mean.square()
    )
    stats = (mean[None, :, None, None], var.sqrt()[None, :, None, None])
    for batch in out.split(64):
        batch.copy_(((batch.float() - stats[0]) / stats[1]).clamp(-5, 5))
    print(front, len(rows), mean, var.sqrt(), flush=True)
    torch.save((out, stats), DATA / f"edge_{front}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("front", nargs="+", choices=FRONTS)
    torch.set_num_threads(1)
    for name in parser.parse_args().front:
        cache(name)
