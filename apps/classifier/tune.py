"""Train a fixed, validation-only comparison on the expanded training split."""
import argparse
import csv

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from prepare import CLASSES, DATA, candidates, load_manifest, read_audio
from train import RUNS, predict, targets
from tuned_model import EventCNN, Features

OUT = RUNS / "tuned"
# feature channels, width, peak learning rate, dropout, frame loss weight
TRIALS = {
    "log": ("log", 16, 0.003, 0.25, 3.0),
    "pcen": ("pcen", 16, 0.003, 0.25, 3.0),
    "log_fast": ("log", 16, 0.005, 0.35, 5.0),
    "both": ("both", 16, 0.005, 0.35, 5.0),
}


def features(rows, mode, bands=64):
    transform = Features(mode, bands)
    x = torch.empty(len(rows), 2 if mode == "both" else 1, 496, 64)
    for i in range(0, len(rows), 16):
        batch = np.stack([read_audio(DATA / r["path"]) for r in rows[i:i + 16]])
        x[i:i + 16] = transform(torch.from_numpy(batch))
    return x


def event_targets(rows, annotations):
    y = torch.zeros(len(rows), 31, len(CLASSES))
    for i, row in enumerate(rows):
        for start, end, label in annotations[row["path"]]:
            # Each time bin spans 16 hops of 323 samples at 16 kHz, exactly 323 ms.
            a = min(30, round(start * 1000) // 323)
            b = max(a + 1, (round(end * 1000) + 322) // 323)
            y[i, a:b, CLASSES.index(label)] = 1
    return y


def augment(x, events, shift_time=True, mask_frequency=True):
    shift = int(torch.randint(31, ()))
    if not shift_time:
        shift = 0
    x = x.roll(shift * 16, dims=2)
    bands = torch.arange(64) - torch.randint(0, 60, (len(x), 1))
    mask = (bands >= 0) & (bands < torch.randint(0, 6, (len(x), 1)))
    if mask_frequency:
        x.masked_fill_(mask[:, None, None, :], 0)
    return x, events.roll(shift, dims=1)


def fit(name):
    train_trial(name, *TRIALS[name])


def train_trial(name, mode, width, lr, dropout, weight, *, expanded=True, bands=64,
                shift_time=True, mask_frequency=True, batch=32, decay=True, mute=None,
                fixed_epoch=None, out=OUT, repeat=False, pooling="smooth", windows=False):
    torch.manual_seed(42)
    rows = load_manifest(expanded)
    train = [r for r in rows if r["split"] == "train"]
    if repeat:
        train = train * 2
    val = [r for r in rows if r["split"] == "validation"]
    labels = event_targets(train, candidates("train"))
    y, vy = targets(train), targets(val)
    torch.testing.assert_close(labels.amax(1), y)
    x, vx = features(train, mode, bands), features(val, mode, bands)
    if mute is not None:
        x[:, mute] = 0
        vx[:, mute] = 0
    config = dict(mode=mode, width=width, dropout=dropout, pooling=pooling, windows=windows)
    fit_features(name, config, x, labels, vx, vy, lr=lr, weight=weight, out=out, batch=batch,
                 shift_time=shift_time, mask_frequency=mask_frequency, decay=decay, fixed_epoch=fixed_epoch)


def fit_features(name, config, x, labels, vx, vy, *, lr, weight, out, batch, epochs=26,
                 shift_time=True, mask_frequency=True, decay=True, fixed_epoch=None, crop=None,
                 orders=None):
    model = EventCNN(**config).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    best = -1
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "val_bce", "val_map"])
        for epoch in range(1, (fixed_epoch or epochs) + 1):
            model.train()
            total = 0.
            order = torch.randperm(len(x)) if orders is None else orders[epoch - 1]
            for ids in order.split(batch):
                if crop and epoch <= epochs - 2:
                    inputs, events = crop(x, labels, ids)
                    inputs, events = augment(inputs, events, False, mask_frequency)
                else:
                    inputs, events = augment(x[ids], labels[ids], shift_time, mask_frequency)
                opt.zero_grad()
                clip, frames = model.logits(inputs)
                error = bce(clip, events.amax(1)) + weight * bce(frames, events)
                error.backward()
                opt.step()
                total += error.item() * len(ids)
            if decay:
                schedule.step()
            scores = predict(model, vx)
            ap = float(average_precision_score(vy, scores))
            val_loss = torch.nn.functional.binary_cross_entropy(scores, vy).item()
            writer.writerow([epoch, total / len(order), val_loss, ap])
            f.flush()
            print(f"{name} epoch {epoch} loss {total/len(order):.4f} validation mAP {ap:.4f}", flush=True)
            if epoch == fixed_epoch or (fixed_epoch is None and ap > best):
                best = ap
                torch.save(dict(state=model.state_dict(), config=config, epoch=epoch, val_map=ap,
                                validation=scores, classes=CLASSES), out / f"{name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TRIALS)
    torch.set_num_threads(1)
    fit(parser.parse_args().name)
