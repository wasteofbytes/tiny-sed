"""Train wider event CNNs on the 3,500-clip balanced AudioSet split."""
import argparse
import csv
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from contribution import audit_rows
from prepare import CLASSES, DATA, ROOT, candidates, fetch, load_manifest, overlaps, verify_audio
from train import RUNS, targets
from tune import event_targets, features, fit_features

OUT = RUNS / "wide"
CACHE = DATA / "wide_inputs.pt"
# Base channel count, initial learning rate, temporal pooling
TRIALS = {
    "full": (16, 0.005, "smooth"),
    "original_data": (32, 0.003, "linear"),
    "width16": (16, 0.003, "linear"),
    "slow": (32, 0.0015, "linear"),
    "medium": (32, 0.003, "linear"),
    "fast": (32, 0.005, "linear"),
    "smooth": (32, 0.003, "smooth"),
}


def splits():
    base = load_manifest(True)
    with (ROOT / "wide_train.csv").open() as f:
        extra = list(csv.DictReader(f))
    with (ROOT / "wide_check.csv").open() as f:
        check = list(csv.DictReader(f))
    train = [r for r in base if r["split"] == "train"] + extra
    val = [r for r in base if r["split"] == "validation"]
    test = [r for r in base if r["split"] == "test"] + audit_rows(base)
    videos = [Path(r["path"]).stem[:11] for r in train + val + test + check]
    if len(set(videos)) != len(videos) or any(r["split"] != "train" for r in extra):
        raise ValueError("Check training split and video IDs")
    if len(train) != 3500 or not (targets(train).sum(0) == 381).all():
        raise ValueError("Unbalanced training manifest")
    if Counter(r["primary"] for r in check) != {c: 10 for c in CLASSES} or any(
            r["split"] != "test" or r["primary"] not in r["labels"].split("|") for r in check):
        raise ValueError("Invalid additional evaluation split")
    return train, val, test, check


def fetch_batches(rows):
    # The audio host can stop accepting connections for several minutes.
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(rows), 40):
            batch = rows[i:i + 40]
            for delay in (0, 20, 40, 80, 160):
                if delay:
                    time.sleep(delay)
                errors = [error for error in pool.map(fetch, batch) if error]
                if not errors:
                    break
                print(errors[0], flush=True)
            if errors:
                raise RuntimeError(f"{errors[0]}. Rerun prepare to resume.")


def verified_splits():
    train, val, test, check = splits()
    annotations = candidates("train")
    for rows, source in ((train + val, annotations), (test + check, candidates("eval"))):
        for row in rows:
            events = source[row["path"]]
            if {e[2] for e in events} != set(row["labels"].split("|")) or int(row["overlap"]) != overlaps(events):
                raise ValueError(row["path"])
    fetch_batches(train + val + test + check)
    seen = verify_audio(train + val + test + check)
    return train, val, test, check, annotations, seen


def prepare():
    train, val, _, _, annotations, _ = verified_splits()
    labels = event_targets(train, annotations)
    torch.testing.assert_close(labels.amax(1), targets(train))
    print("Verified 4,400 clips. Extracting log-mel and PCEN features.", flush=True)
    torch.save((features(train, "both"), labels, features(val, "both"), targets(val)), CACHE)


def crop(x, labels, ids, bins=8):
    # Three in four crops include a random active bin. Uniform crops can be background.
    last = labels.size(1) - bins
    anchor = torch.multinomial(labels[ids].amax(-1), 1).flatten()
    low, high = (anchor - bins + 1).clamp_min(0), anchor.clamp_max(last)
    start = low + (torch.rand(len(ids)) * (high - low + 1)).long()
    start = torch.where(torch.rand(len(ids)) < 0.75, start, torch.randint(last + 1, (len(ids),)))
    windows = x.unfold(2, bins * 16, 16).permute(0, 2, 1, 4, 3)
    events = labels.unfold(1, bins, 1).transpose(-1, -2)
    return windows[ids, start], events[ids, start]


def train(name):
    width, lr, pooling = TRIALS[name]
    x, labels, vx, vy = torch.load(CACHE, weights_only=True, mmap=True)
    if name == "original_data":
        x, labels = x[:2000], labels[:2000]
    config = dict(mode="both", width=width, dropout=0.35, pooling=pooling)
    torch.manual_seed(42)
    # Repeat the earlier dual-channel trial with only the training manifest expanded.
    if name == "full":
        fit_features(name, config, x, labels, vx, vy, lr=lr, weight=5., out=OUT, batch=32)
    else:
        fit_features(name, config, x, labels, vx, vy, lr=lr, weight=3., out=OUT, batch=16, epochs=18, crop=crop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", *TRIALS])
    action = parser.parse_args().action
    torch.set_num_threads(1)
    if action == "prepare":
        prepare()
    else:
        train(action)
