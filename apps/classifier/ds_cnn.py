"""One-second DS-CNN-S on ten AudioSet labels, with the original 320 ms decision clock."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from scipy.special import expit
from sklearn.metrics import average_precision_score
from torch import nn

from edge_features import DATA, training_rows
from edge_net import pool, same
from edge_train import orders
from prepare import CLASSES, candidates, read_audio
from train import RUNS
from wide import splits

OUT = RUNS / "dscnn"
CACHE = DATA / "edge_mfcc.pt"


def mfcc(audio):
    # A 40 ms frame ending every 20 ms, including one half-padded initial frame.
    frames = F.pad(audio, (320, 0)).unfold(1, 640, 320)
    magnitude = torch.fft.rfft(frames * torch.hann_window(640), n=1024).abs()
    mel = magnitude @ AF.melscale_fbanks(513, 20, 4000, 40, 16000)
    return mel.clamp_min(1e-5).log() @ AF.create_dct(10, 40, "ortho")


def features(rows):
    for i in range(0, len(rows), 24):
        audio = np.stack([read_audio(DATA / r["path"]) for r in rows[i : i + 24]])
        yield mfcc(torch.from_numpy(audio))[:, :496]


def prepare():
    train = training_rows()
    rows = train + splits()[1]
    x = torch.cat(list(features(rows)))
    std, mean = torch.std_mean(x[: len(train)], dim=(0, 1))
    x.sub_(mean).div_(std).clamp_(-5, 5)
    assert x.shape == (len(rows), 496, 10) and x.isfinite().all()
    torch.save((x.half(), mean, std), CACHE)


def windows(x):
    # Each one-second input ends at a decision tick. Left-pad the three startup windows.
    return F.pad(x, (0, 0, 33, 0)).unfold(1, 49, 16).transpose(2, 3).unsqueeze(2)


def labels(rows):
    annotations = candidates("train")
    ends = torch.arange(1, 32, dtype=torch.float64) * 0.32
    y = torch.zeros(len(rows), 31, 10)
    for i, r in enumerate(rows):
        for start, end, c in annotations[r["path"]]:
            y[i, (ends > start) & (ends - 1 < end), CLASSES.index(c)] = 1
    return y


class WindowNet(nn.Module):
    """Table 7 DS-CNN-S, or a width-reduced M with its original strides."""

    window_shape = (49, 10)
    pool_layers = ()

    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList()

        def add(cin, kernel, stride, groups=1):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(cin, width, kernel, stride, bias=False, groups=groups),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                )
            )

        add(1, (10, 4), (2, 2 if width == 64 else 1))
        for i in range(4):
            add(width, 3, 2 if i == 0 and width != 64 else 1, groups=width)
            add(width, 1, 1)
        self.head = nn.Conv2d(width, len(CLASSES), 1)

    def forward(self, x):
        for layer in self.layers:
            x = layer(same(x, layer[0]))
        return self.head(x.mean((2, 3), keepdim=True)).flatten(1)


@torch.no_grad()
def predict(net, batch):
    net.eval()
    x = batch.flatten(0, 1)
    return torch.cat(
        [net(t.float().contiguous(memory_format=torch.channels_last)) for t in x.split(128)]
    ).reshape(len(batch), 31, 10)


def training_data():
    x, mean, std = torch.load(CACHE, weights_only=True)
    _, primary, vy, manifest = torch.load(DATA / "edge_labels.pt", weights_only=True)
    teacher = torch.load(DATA / "edge_teacher.pt", weights_only=True)
    assert teacher["manifest"] == manifest and len(x) == len(primary) + len(vy)
    soft = F.max_pool1d(F.pad(teacher["frame"].transpose(1, 2), (2, 0)), 3, 1).transpose(1, 2)
    y = labels(training_rows())
    return windows(x), mean, std, primary, vy, y, soft


def fit(width, qat=False):
    torch.manual_seed(42)
    name = f"ds{width}"
    x, mean, std, primary, vy, y, soft = training_data()
    n = len(primary)
    net = WindowNet(width)
    if qat:
        net = quantized(width, net, x, primary)
        name += "_qat"
    net.to(memory_format=torch.channels_last)
    epochs = 4 if qat else 20
    lr = 0.0001 if qat else 0.005
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=min(lr, 0.0002))
    active = y.amax(2)
    best = -1
    with (OUT / f"{name}.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "loss", "val_map"])
        for epoch, idx in enumerate(
            orders(primary, epochs, 150 if qat else 240, 71 if qat else 42), 1
        ):
            net.train()
            # One event-centered and two uniformly sampled windows per recording.
            times = torch.randint(31, (len(idx), 3))
            times[:, 0] = torch.multinomial(active[idx] + 1e-8, 1).squeeze(1)
            samples = torch.stack((idx[:, None].expand_as(times), times), -1).reshape(-1, 2)
            total = 0.0
            for pair in samples[torch.randperm(len(samples))].split(96):
                ids, t = pair.T
                inputs = x[ids, t].float().contiguous(memory_format=torch.channels_last)
                target = (y[ids, t] + soft[ids, t]) * 0.5
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(net(inputs), target)
                loss.backward()
                opt.step()
                total += loss.item() * len(pair)
            schedule.step()
            pred = pool(predict(net, x[n:]))
            ap = float(average_precision_score(vy, pred))
            writer.writerow([epoch, total / len(samples), ap])
            f.flush()
            print(name, epoch, round(total / len(samples), 4), round(ap, 4), flush=True)
            if ap > best:
                best = ap
                torch.save(
                    dict(
                        state=net.state_dict(),
                        width=width,
                        epoch=epoch,
                        steps=getattr(net, "steps", None),
                        classes=CLASSES,
                        mean=mean,
                        std=std,
                        val_map=ap,
                        validation=pred,
                    ),
                    OUT / f"{name}.pt",
                )


def quantized(width, net, x, primary):
    from edge_quant import Folded

    state = torch.load(OUT / f"ds{width}.pt", weights_only=True)
    net.load_state_dict(state["state"])
    q = Folded(net.eval())
    ids = orders(primary, 1, 32, 137)[0]
    with torch.no_grad():
        for i in ids.split(8):
            q(
                x[i].flatten(0, 1).float().contiguous(memory_format=torch.channels_last),
                calibrate=True,
            )
    return q


def run_windows(vm, batch):
    flat = batch.flatten(0, 1).permute(0, 2, 3, 1).contiguous().numpy()
    return expit(vm.run(flat)).reshape(len(batch), -1, 10)


def qat_model(net, width):
    from edge_quant import Folded

    q = Folded(net.eval())
    state = torch.load(OUT / f"ds{width}_qat.pt", weights_only=True)
    q.load_state_dict(state["state"])
    q.steps = state["steps"]
    return q


@torch.no_grad()
def evaluate(width):
    from edge_eval import calibrate, events, save
    from edge_export import Stream, build

    _, val, main, check = splits()
    name = f"ds{width}"
    ck = torch.load(OUT / (name + ".pt"), weights_only=True)
    net = WindowNet(width)
    net.load_state_dict(ck["state"])
    mean, std = ck["mean"], ck["std"]
    x, _, _ = torch.load(CACHE, weights_only=True)
    _, primary, _, _ = torch.load(DATA / "edge_labels.pt", weights_only=True)
    vx = windows(x[-len(val) :].float())
    val_events = events(val, candidates("train"))
    reference = candidates("eval")
    inputs = [
        windows(((torch.cat(list(features(rows))) - mean) / std).clamp(-5, 5))
        for rows in (main, check)
    ]
    for kind in ("fp32", "ptq", "qat"):
        folder = OUT / f"{name}_{kind}"
        folder.mkdir(exist_ok=True)
        if kind == "fp32":

            def forward(a):
                return predict(net, a).sigmoid().numpy()
        else:
            if kind == "ptq":
                q = quantized(width, net, windows(x), primary)
            else:
                q = qat_model(net, width)
            blob, macs = build(ck, q)
            if len(blob) > 100 * 1024:
                raise ValueError(f"{len(blob)} bytes exceeds 100 KiB")
            path = folder.with_suffix(".tflite")
            path.write_bytes(blob)
            vm = Stream(path)
            print(path.name, len(blob), macs, flush=True)

            def forward(a, vm=vm):
                return run_windows(vm, a)

        start = perf_counter()
        probs = forward(vx)
        rule, live = calibrate(folder, val, val_events, probs, perf_counter() - start)
        for out, rows, a in zip((folder, folder / "check"), (main, check), inputs, strict=True):
            probs = forward(a)
            save(out, rows, probs, rule, live["threshold"], events(rows, reference))
            if kind == "qat":
                np.save(out / "frames.npy", probs.astype("float32"))
        if kind != "fp32":
            meta = dict(
                model=path.stem,
                classes=CLASSES,
                parameters=sum(p.numel() for p in net.parameters()),
                bytes=len(blob),
                macs=macs,
                mean=mean.tolist(),
                std=std.tolist(),
                minimum=rule["minimum"],
                relative=rule["relative"],
                live=live["threshold"],
                input_shape=[1, 49, 10, 1],
                sample_rate=16000,
                window_samples=640,
                hop_samples=320,
                decision_samples=5120,
            )
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def verify(width):
    from edge_header import header
    from edge_verify import verify_model

    stem = f"ds{width}_qat"
    ck = torch.load(OUT / f"ds{width}.pt", weights_only=True)
    meta = json.loads((OUT / (stem + ".json")).read_text())
    folder = OUT / (stem + "_c")
    folder.mkdir(exist_ok=True)
    q = qat_model(WindowNet(width), width)
    (folder / "model.h").write_text(header(ck, q, meta["minimum"], meta["relative"], meta["live"]))
    (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    verify_model(ck, meta, folder, OUT)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "qat", "evaluate", "verify"))
    parser.add_argument("--width", type=int, choices=(64, 112), default=64)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "verify":
        verify(args.width)
    elif args.action == "evaluate":
        evaluate(args.width)
    else:
        fit(args.width, args.action == "qat")
