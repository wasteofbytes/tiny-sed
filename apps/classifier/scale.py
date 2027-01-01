"""Retrain the five fixed CNNs with balanced exposure to the larger AudioSet pool."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import torch

from prepare import CLASSES, DATA, ROOT, overlaps, read_audio
from train import RUNS, targets
from tune import TRIALS, event_targets, features, fit_features
from wide import OUT as WIDE, crop, fetch_batches, verified_splits

OUT = RUNS / "scale"
CACHE = DATA / "scale_inputs.pt"
MANIFEST = ROOT / "scale_train.csv"
MEMBERS = ("both", "log_fast", "pcen", "slow", "full")
# Confirmed shorter than the 9.5-second minimum on the pinned mirror.
SHORT = {"audio/train/08/ql2X0iGDZdo_13000.wav": "9.198 s"}


def assign(y):
    # Assign the sampling quota to the rarest positive label, retaining all targets.
    if not y.bool().any(1).all():
        raise ValueError("A training recording has no target sound")
    return y.sum(0).expand_as(y).masked_fill(~y.bool(), float("inf")).argmin(1)


def balanced_orders(primary, epochs, seed):
    rng = torch.Generator().manual_seed(seed)
    pools = [torch.where(primary == i)[0] for i in range(len(CLASSES))]
    size = min(map(len, pools))
    if epochs * size < max(map(len, pools)):
        raise ValueError("Too few balanced draws to cover every training recording")
    # Each pool wraps independently, without a repeated clip in any one epoch.
    positions = torch.arange(epochs * size).reshape(epochs, size)
    orders = torch.cat([pool[torch.randperm(len(pool), generator=rng)][positions % len(pool)]
                        for pool in pools], dim=1)
    return torch.stack([row[torch.randperm(len(row), generator=rng)] for row in orders])


def prepare():
    train, val, test, check, annotations, seen = verified_splits()
    videos = {Path(r["path"]).stem[:11] for r in train + val + test + check}
    extra = [dict(path=p) for p in sorted(annotations) if p not in SHORT and Path(p).stem[:11] not in videos]
    OUT.mkdir(exist_ok=True, parents=True)
    fetch_batches(extra)

    with (OUT / "excluded.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path", "reason", "duplicate_of"])
        writer.writerows((p, f"short ({length})", "") for p, length in SHORT.items())
        for row in extra:
            path = row["path"]
            video = Path(path).stem[:11]
            audio = read_audio(DATA / path)
            digest = sha256(audio).digest()
            if video in videos or not audio.any() or digest in seen:
                reason = "video" if video in videos else "silent" if not audio.any() else "waveform"
                writer.writerow([path, reason, seen.get(digest, "")])
                continue
            events = annotations[path]
            row.update(labels="|".join(sorted({e[2] for e in events})), overlap=str(int(overlaps(events))))
            seen[digest] = path
            videos.add(video)
            train.append(row)

    labels = event_targets(train, annotations)
    y = targets(train)
    torch.testing.assert_close(labels.amax(1), y)
    primary = assign(y)
    balanced_orders(primary, 18, 42)
    rows = [dict(path=r["path"], labels=r["labels"], overlap=r["overlap"], primary=CLASSES[i])
            for r, i in zip(train, primary.tolist())]
    if MANIFEST.exists():
        with MANIFEST.open() as f:
            if list(csv.DictReader(f)) != rows:
                raise ValueError("Expanded training manifest changed. Check the source files.")
    else:
        with MANIFEST.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Verified", len(train), "training clips. Sampling pools", primary.bincount().tolist(), flush=True)
    tmp = CACHE.with_suffix(".tmp")
    torch.save(dict(x=features(train, "both"), events=labels, vx=features(val, "both"),
                    vy=targets(val), primary=primary, manifest=sha256(MANIFEST.read_bytes()).hexdigest()), tmp)
    tmp.replace(CACHE)


def train(name):
    cache = torch.load(CACHE, mmap=True, weights_only=True)
    if cache["manifest"] != sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Run prepare to refresh the training cache")
    previous = torch.load(WIDE / "best.pt", weights_only=True)
    if tuple(previous["names"]) != MEMBERS or tuple(previous["classes"]) != CLASSES:
        raise ValueError("Expected the five-CNN reference ensemble")
    config = previous["members"][MEMBERS.index(name)]["config"]
    mode = config["mode"]
    view = {"both": slice(None), "log": slice(0, 1), "pcen": slice(1, 2)}[mode]
    # The two dual-input width-16 CNNs now see the same dataset.
    seed = 43 if name == "full" else 42
    if name == "slow":
        lr, weight, epochs, batch = 0.0015, 3., 18, 16
    else:
        _, _, lr, _, weight = TRIALS["both" if name == "full" else name]
        epochs, batch = 26, 32
    orders = balanced_orders(cache["primary"], epochs, seed)
    torch.manual_seed(seed)
    fit_features(name, config, cache["x"][:, view], cache["events"], cache["vx"][:, view], cache["vy"],
                 lr=lr, weight=weight, out=OUT, batch=batch, epochs=epochs, orders=orders,
                 crop=crop if name == "slow" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", *MEMBERS])
    action = parser.parse_args().action
    torch.set_num_threads(1)
    if action == "prepare":
        prepare()
    else:
        train(action)
