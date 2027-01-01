"""Fit one random seed. Select checkpoints using only validation mean AP."""
import argparse
import csv

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from model import Classifier, LogMel, loss
from prepare import CLASSES, DATA, ROOT, load_manifest, read_audio

RUNS = ROOT / "runs"
SEEDS = (42, 43, 44)


def targets(rows):
    return torch.tensor([[float(c in r["labels"].split("|")) for c in CLASSES] for r in rows])


def examples(rows):
    transform = LogMel()
    batches = []
    for i in range(0, len(rows), 16):
        audio = np.stack([read_audio(DATA / r["path"]) for r in rows[i:i + 16]])
        batches.append(transform(torch.from_numpy(audio)))
    return torch.cat(batches), targets(rows)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(16)])


def thresholds(y, scores):
    cutoffs = []
    for truth, p in zip(y.T, scores.T):
        precision, recall, cuts = precision_recall_curve(truth, p)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        cutoffs.append(cuts[f1[:-1].argmax()])
    return torch.tensor(cutoffs)


def fit(seed):
    torch.manual_seed(seed)
    rows = load_manifest()
    x, y = examples([r for r in rows if r["split"] == "train"])
    vx, vy = examples([r for r in rows if r["split"] == "validation"])
    model = Classifier().to(memory_format=torch.channels_last)
    std, mean = torch.std_mean(x, dim=(0, 1, 2))
    model.mean.copy_(mean)
    model.std.copy_(std.clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = -1
    RUNS.mkdir(exist_ok=True)
    with (RUNS / f"{seed}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "train_bce", "val_bce", "val_map"])
        for epoch in range(1, 51):
            total = 0.0
            model.train()
            for ids in torch.randperm(len(x)).split(8):
                optimizer.zero_grad()
                error = loss(model(x[ids]), y[ids])
                error.backward()
                optimizer.step()
                total += error.item() * len(ids)
            scores = predict(model, vx)
            ap = float(average_precision_score(vy, scores))
            val_loss = loss(scores, vy).item()
            writer.writerow([epoch, total / len(x), val_loss, ap])
            f.flush()
            print(f"seed {seed} epoch {epoch} loss {total/len(x):.4f} validation mAP {ap:.4f}",
                  flush=True)
            if ap > best:
                best, best_epoch = ap, epoch
                torch.save(dict(state=model.state_dict(), classes=CLASSES, seed=seed,
                                epoch=epoch, val_map=ap, thresholds=thresholds(vy, scores)),
                           RUNS / f"{seed}.pt")
            if epoch - best_epoch >= 8:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    torch.set_num_threads(1)
    fit(parser.parse_args().seed)
