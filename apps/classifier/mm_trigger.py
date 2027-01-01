"""Train and check a small, band-shared DS-CNN against the MM recorder's 100x rule."""

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_export import build
from mm_detect import HERE, Detector, features, wav_blocks

OUT = HERE / "runs/mm"
AUDIO = HERE.parents[1] / "mm"


def labels(power, limit=9):
    # Training labels only. The inference module never sorts history.
    p = np.asarray(power)
    y = np.zeros_like(p, dtype=bool)
    for n in range(2, limit + 1):
        if len(p) <= n:
            break
        end = len(p) if n == limit else n + 1
        windows = np.lib.stride_tricks.sliding_window_view(p[: end - 1], n, axis=0)
        ref = np.sort(windows, axis=-1)[..., n // 4]
        y[n:end] = (
            np.divide(p[n:end], ref, out=np.where(p[n:end] > 0, np.inf, 0.0), where=ref > 0) > 100
        )
    return y


def load():
    with (OUT / "reference.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    for r in records:
        r["power"] = np.asarray(r["power"])
        r["y"] = labels(r["power"])
        np.testing.assert_array_equal(r["y"].any(1), r["hit"])
    return records


def training_set(rows):
    x, y = [], []
    for r in rows:
        # Simulate fresh starts inside training recordings for every history length.
        for n in range(2, 10):
            a = features(r["power"], n).transpose(0, 2, 1, 3)
            x.append(a[9:].reshape(-1, 9, 2))
            y.append(labels(r["power"], n)[9:].reshape(-1))
    return torch.from_numpy(np.concatenate(x)).float() / 40, torch.from_numpy(
        np.concatenate(y)
    ).float()


class Trigger(nn.Module):
    """1x1 projection, 9x1 depthwise filter, 1x1 logit. Weights shared across bands."""

    window_shape = (9, 7)
    pool_layers = ()

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Conv2d(2, 2, 1),
                nn.Conv2d(2, 2, (9, 1), stride=(9, 1), groups=2),
                nn.Conv2d(2, 1, 1),
            ]
        )

    def forward(self, x):
        a, b, c = self.layers
        return c(b(a(x.permute(0, 3, 1, 2)).clamp(0, 1)).relu())[:, 0, 0, :]


def train(rows):
    torch.manual_seed(42)
    x, y = training_set(rows)
    groups = [torch.where(y == value)[0] for value in (0, 1)]
    center = nn.Parameter(torch.tensor(0.5))
    depth = nn.Parameter(torch.tensor([0.1, 0.1]))
    mix = nn.Parameter(torch.tensor([1.0, -1.0]))
    bias = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([center, depth, mix, bias], lr=0.015)
    # The order of prior measurements is immaterial. Tie each temporal kernel's
    # nine taps. A sum times one gain is the exact depthwise convolution here.
    for step in range(2500):
        idx = torch.cat([g[torch.randint(len(g), (512,))] for g in groups])
        batch = x[idx]
        slope = 1.5 * (80 / 1.5) ** min(1, step / 1800)
        scale = 1 + 4 * min(step / 2200, 1) ** 2
        opt.param_groups[0]["lr"] = 0.015 * (1 - step / 2500) ** 1.5
        rises = ((batch[..., 0] - center) * slope + 0.5).clamp(0, 1)
        totals = torch.stack([rises.sum(-1), batch[..., 1].sum(-1)], -1)
        logits = scale * ((totals * depth * mix).sum(-1) + bias)
        loss = F.binary_cross_entropy_with_logits(logits, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Materialize tied coefficients as ordinary convolutions for LiteRT.
    model = Trigger().eval()
    a, b, c = model.layers
    with torch.no_grad():
        assert (depth > 0).all()
        a.weight.zero_()
        a.weight[0, 0] = slope
        a.weight[1, 1] = 1
        a.bias.zero_()
        a.bias[0] = 0.5 - center * slope
        b.weight.copy_(depth[:, None, None, None])
        b.bias.zero_()
        c.weight.copy_((mix * scale)[None, :, None, None])
        c.bias.fill_(bias * scale)
        model.steps = (1 / 40, 1 / 255, float(depth.max()) * 9 / 255, 1 / 8)
        trial = x[:700].reshape(-1, 7, 9, 2).transpose(1, 2)
        u = ((trial[..., 0] - center) * slope + 0.5).clamp(0, 1)
        counts = torch.stack([u.sum(1), trial[..., 1].sum(1)], -1)
        ref = scale * ((counts * depth * mix).sum(-1) + bias)
        torch.testing.assert_close(model(trial), ref, atol=1e-4, rtol=1e-5)
    print(
        "center",
        round(float(center.detach()), 5),
        "training band windows",
        len(x),
        flush=True,
    )
    return model


def export(model, rows, path):
    blob, macs = build({}, model, spatial_head=True)
    assert len(blob) <= 100 * 1024
    path.write_bytes(blob)
    torch.save(
        {"state": model.state_dict(), "steps": model.steps, "train": [r["name"] for r in rows]},
        path.with_suffix(".pt"),
    )
    print(path, len(blob), "bytes", macs, "MACs", flush=True)


def measure(r, detector, model, name, writer):
    times, power = zip(*wav_blocks(AUDIO / r["name"]), strict=True)
    np.testing.assert_allclose(power, r["power"], rtol=1e-10, atol=1e-24)
    detector.reset()
    decisions, keep = zip(*(detector.push(p) for p in power), strict=True)
    decisions = np.asarray(decisions)
    with torch.no_grad():
        logits = model(torch.from_numpy(features(power)).float() / 40).numpy()
    raw = logits > 0
    raw[:2] = False
    hit = decisions.any(1)
    target = np.asarray(r["hit"])
    for t, h, k, b, y, z in zip(times, target, r["keep"], decisions, r["y"], keep, strict=True):
        writer.writerow(
            [
                name,
                r["name"],
                f"{t:.3f}",
                int(h),
                int(b.any()),
                int(k),
                int(z),
                int(y @ (1 << np.arange(7))),
                int(b @ (1 << np.arange(7))),
            ]
        )
    return {
        "model": name,
        "file": r["name"],
        "blocks": len(power),
        "teacher_hits": int(target.sum()),
        "predicted_hits": int(hit.sum()),
        "missed": int((target & ~hit).sum()),
        "extra": int((~target & hit).sum()),
        "band_errors": int((decisions != r["y"]).sum()),
        "fp32_int8_errors": int((decisions != raw).sum()),
        "teacher_saved": sum(r["keep"]),
        "predicted_saved": sum(keep),
        "save_errors": int((np.array(keep) != r["keep"]).sum()),
    }


def run(rows):
    # Hold out all bb recordings. The development split also excludes aa/144000
    # because it was used to compare architectures. Rotate directories for an audit.
    experiments = [
        ("holdout", "bb"),
        ("leave_root", "."),
        ("leave_aa", "aa"),
        ("mm100", None),
    ]
    report = []
    for name, group in experiments:
        test = [r for r in rows if group is None or str(Path(r["name"]).parent) == group]
        fit = [r for r in rows if group is None or str(Path(r["name"]).parent) != group]
        if name == "holdout":
            fit = [r for r in fit if not r["name"].startswith("aa/144000.")]
        if group is not None:
            assert {r["name"] for r in fit}.isdisjoint(r["name"] for r in test)
        model = train(fit)
        path = OUT / (name + ".tflite")
        export(model, fit, path)
        detector = Detector(path)
        with path.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "model",
                    "file",
                    "start_s",
                    "teacher_hit",
                    "model_hit",
                    "teacher_save",
                    "model_save",
                    "teacher_band_mask",
                    "model_band_mask",
                ]
            )
            for r in test:
                row = measure(r, detector, model, name, writer)
                report.append(row)
                print(row, flush=True)
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "reference.jsonl").open("w") as f:
        subprocess.run(["node", str(HERE / "mm_bands.mjs")], stdout=f, check=True)
    run(load())
