"""Train a causal student on the fixed AudioSet pool. Selection uses validation only."""

import argparse
import csv
from hashlib import sha256

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from edge_features import DATA, FRONTS, OUT, training_rows
from edge_net import Student, pool, select_view
from prepare import CLASSES, candidates
from scale import CACHE, MANIFEST
from train import targets


def aligned(rows, events):
    y = torch.zeros(len(rows), 31, len(CLASSES))
    for i, row in enumerate(rows):
        for start, end, label in events[row["path"]]:
            a = min(30, round(start * 1000) // 320)
            b = max(a + 1, (round(end * 1000) + 319) // 320)
            y[i, a:b, CLASSES.index(label)] = 1
    return y


def labels():
    rows = training_rows()
    y = aligned(rows, candidates("train"))
    torch.testing.assert_close(y.amax(1), targets(rows))
    old = torch.load(CACHE, mmap=True, weights_only=True)
    assert old["manifest"] == sha256(MANIFEST.read_bytes()).hexdigest()
    torch.save((y, old["primary"], old["vy"], old["manifest"]), DATA / "edge_labels.pt")


def orders(primary, epochs, count, seed):
    rng = torch.Generator().manual_seed(seed)
    buckets = []
    for c in range(len(CLASSES)):
        ids = torch.where(primary == c)[0]
        ids = ids[torch.randperm(len(ids), generator=rng)]
        buckets.append(ids[torch.arange(count * epochs).reshape(epochs, count) % len(ids)])
    return [row[torch.randperm(len(row), generator=rng)] for row in torch.cat(buckets, 1)]


def shift_targets(y, tf, slim):
    # Permit the causal model to fire on the event or the following tick.
    def extend(t):
        return torch.maximum(t, F.pad(t[:, :-1], (0, 0, 1, 0)))

    y, tf = extend(y), extend(tf)
    if slim:
        # The causal version of the centered teacher is delayed about two ticks.
        y, tf = [F.pad(v[:, :-1], (0, 0, 1, 0)) for v in (y, tf)]
    return y, tf


def distill(logits, y, tc, tf, weight, temp):
    bce = F.binary_cross_entropy_with_logits
    cl = torch.logit(pool(logits), eps=1e-6)
    hard = bce(cl, y.amax(1)) + 3 * bce(logits, y)
    if not weight:
        return hard

    def soft(logit, teacher):
        target = (torch.logit(teacher, eps=1e-6) / temp).sigmoid()
        return bce(logit / temp, target) * temp**2

    return (1 - weight) * hard + weight * (soft(cl, tc) + 3 * soft(logits, tf))


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat(
        [pool(net(t.float().contiguous(memory_format=torch.channels_last))) for t in x.split(32)]
    )


@torch.no_grad()
def trim(net):
    # Rank filters by BN gain times the magnitude of their outgoing connections.
    import tuned_model
    from scale import OUT as reference

    ck = torch.load(reference / "full.pt", weights_only=True)
    src = tuned_model.EventCNN(**ck["config"])
    src.load_state_dict(ck["state"])
    indices = torch.arange(2)
    for (conv, bn, _), j, k in zip(net.layers, [0, 4, 8, 12, 15], [4, 8, 12, 15, 19], strict=True):
        old = src.net[j + 1]
        importance = old.weight.abs() * src.net[k].weight.abs().sum((0, 2, 3))
        keep = importance.topk(conv.out_channels).indices.sort().values
        conv.weight.copy_(src.net[j].weight[keep][:, indices])
        for key in ("running_mean", "running_var", "weight", "bias"):
            getattr(bn, key).copy_(getattr(old, key)[keep])
        indices = keep
    net.head.weight.copy_(src.net[19].weight[:, indices])
    net.head.bias.copy_(src.net[19].bias)


def fit(
    name,
    width=1,
    mode="log",
    front="base",
    temporal=2,
    dense=False,
    lr=0.005,
    weight=0.5,
    temp=1.0,
    seed=42,
    epochs=20,
    count=300,
    hybrid=False,
    compact=False,
    slim=False,
    channels=12,
    dscnn=False,
):
    if dscnn and (front not in ("base", "64") or mode != "both"):
        raise ValueError("Streaming DS-CNN requires both channels and 32 or 64 bands")
    if (compact or slim) and front != "64":
        raise ValueError("Compact and Slim require 64 mel bands")
    if slim and (mode != "both" or not 1 <= channels <= 16):
        raise ValueError("Slim needs both channels and a base width of 1 to 16")
    if hybrid and front != "base":
        raise ValueError("Hybrid requires the 32-band base frontend")
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    config = dict(
        width=width,
        mode=mode,
        temporal=temporal,
        dense=dense,
        hybrid=hybrid,
        compact=compact,
        slim=slim,
        channels=channels,
        dscnn=front if dscnn else None,
    )
    net = Student(**config).to(memory_format=torch.channels_last)
    if slim:
        trim(net)
    x, stats = torch.load(DATA / f"edge_{front}.pt", weights_only=True, mmap=True)
    x = select_view(x, mode)
    y, primary, vy, manifest = torch.load(DATA / "edge_labels.pt", weights_only=True)
    teacher = torch.load(DATA / "edge_teacher.pt", weights_only=True)
    assert manifest == teacher["manifest"] and len(x) == len(y) + len(vy)
    vx = x[len(y) :]
    y, tf = shift_targets(y, teacher["frame"], slim)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best = -1
    options = dict(lr=lr, weight=weight, temp=temp, seed=seed, epochs=epochs, count=count)
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "loss", "val_map"])
        for epoch, indices in enumerate(orders(primary, epochs, count, seed), 1):
            net.train()
            total = 0.0
            for ids in indices.split(32):
                inputs = x[ids].float()
                shift = int(torch.randint(31, ()))
                inputs = inputs.roll(shift * 16, 2)
                bands = torch.arange(x.size(-1)) - torch.randint(x.size(-1) - 2, (len(ids), 1))
                mask = (bands >= 0) & (bands < torch.randint(4, (len(ids), 1)))
                inputs.masked_fill_(mask[:, None, None, :], 0.0)
                inputs = inputs.contiguous(memory_format=torch.channels_last)
                opt.zero_grad()
                loss = distill(
                    net(inputs),
                    y[ids].roll(shift, 1),
                    teacher["clip"][ids],
                    tf[ids].roll(shift, 1),
                    weight,
                    temp,
                )
                loss.backward()
                opt.step()
                total += loss.item() * len(ids)
            schedule.step()
            scores = predict(net, vx)
            ap = float(average_precision_score(vy, scores))
            writer.writerow([epoch, total / len(indices), ap])
            f.flush()
            print(name, epoch, round(total / len(indices), 4), round(ap, 4), flush=True)
            if ap > best:
                best = ap
                torch.save(
                    dict(
                        state=net.state_dict(),
                        config=config,
                        stats=stats,
                        front=front,
                        epoch=epoch,
                        validation=scores,
                        val_map=ap,
                        options=options,
                        classes=CLASSES,
                    ),
                    OUT / f"{name}.pt",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--mode", choices=("log", "pcen", "both"), default="log")
    parser.add_argument("--front", choices=FRONTS, default="base")
    parser.add_argument("--dense", action="store_true")
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--dscnn", action="store_true")
    architecture.add_argument("--slim", action="store_true")
    architecture.add_argument("--compact", action="store_true")
    architecture.add_argument("--hybrid", action="store_true")
    for key, default in dict(
        width=1,
        channels=12,
        temporal=2,
        lr=0.005,
        weight=0.5,
        temp=1.0,
        seed=42,
        epochs=20,
        count=300,
    ).items():
        parser.add_argument("--" + key, type=type(default), default=default)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.name == "labels":
        labels()
    else:
        fit(**vars(args))
