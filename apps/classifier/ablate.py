"""One change at a time around the strongest individual trial, at its fixed epoch."""
import argparse

import torch

from train import RUNS
from tune import TRIALS, train_trial

OUT = RUNS / "ablation"
CHANGES = {
    "original_data": dict(expanded=False),
    "narrow": dict(width=6),
    "clip_only": dict(weight=0.),
    "bands40": dict(bands=40),
    "no_pcen": dict(mute=1),
    "no_log": dict(mute=0),
    "no_shift": dict(shift_time=False),
    "no_mask": dict(mask_frequency=False),
    "low_rate": dict(lr=0.003),
    "low_dropout": dict(dropout=0.25),
    "light_frames": dict(weight=3.),
    "constant_rate": dict(decay=False),
    "small_batch": dict(batch=8),
    "repeat_data": dict(expanded=False, repeat=True),
    "linear": dict(pooling="linear"),
    "windows": dict(windows=True),
}


def train_variant(name):
    config = dict(zip(("mode", "width", "lr", "dropout", "weight"), TRIALS["both"]))
    train_trial(name, **(config | CHANGES[name]), out=OUT, fixed_epoch=18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CHANGES)
    torch.set_num_threads(1)
    train_variant(parser.parse_args().name)
