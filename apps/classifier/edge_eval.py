"""Measure validation ablations and frozen streaming classifiers."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from edge_export import build, export
from edge_features import DATA, FRONTS, OUT
from edge_net import select_view
from edge_quant import folded, load_student
from edge_runtime import normalized
from evaluate import metrics, save_results
from evaluate_tuned import tune_thresholds
from prepare import CLASSES, candidates, read_audio
from train import targets
from wide import splits


def aggregate(p):
    return (p**2).sum(1) / p.sum(1).clip(1e-8)


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def alerts(probs, threshold):
    active = probs >= threshold
    return active & ~np.pad(active[:, :-1], ((0, 0), (1, 0), (0, 0)))


def events(rows, annotations):
    return [
        [(start, end, CLASSES.index(c)) for start, end, c in sorted(annotations[r["path"]])]
        for r in rows
    ]


def event_metrics(truth, probs, threshold):
    # Match each rising edge to at most one same-class annotation in the recording.
    hits = alerts(probs, threshold)
    delays = []
    count = sum(map(len, truth))
    fired = int(hits.sum())
    for annotations, hit in zip(truth, hits, strict=True):
        for start, end, c in annotations:
            for t in np.flatnonzero(hit[:, c]):
                when = (t + 1) * 0.32
                if start <= when <= min(end + 0.64, start + 3):
                    delays.append(when - start)
                    hit[t, c] = False
                    break
    tp = len(delays)
    return dict(
        threshold=threshold,
        events=count,
        detected=tp,
        missed=count - tp,
        extra=fired - tp,
        recall=tp / max(count, 1),
        precision=tp / max(fired, 1),
        event_f1=2 * tp / max(fired + count, 1),
        median_seconds=float(np.median(delays)) if tp else None,
        p95_seconds=float(np.quantile(delays, 0.95)) if tp else None,
    )


def report(rows, scores, rule):
    y = targets(rows).numpy()
    overlap = np.array([r["overlap"] == "1" for r in rows])
    return metrics(y, scores, np.full(10, rule["minimum"]), overlap, rule["relative"])


def save(path, rows, probs, rule, live, truth):
    path.mkdir(exist_ok=True, parents=True)
    scores = aggregate(probs)
    result = report(rows, scores, rule)
    result.update(validation=rule, live=event_metrics(truth, probs, live))
    save_results(path, result, rows, scores, np.full(10, rule["minimum"]), rule["relative"])


def calibrate(folder, val, truth, probs, elapsed):
    scores = aggregate(probs)
    rule = tune_thresholds(targets(val).numpy(), scores)
    live = max(
        (event_metrics(truth, probs, i / 100) for i in range(5, 81, 5)), key=lambda r: r["event_f1"]
    )
    validation = report(val, scores, rule)
    validation.update(rule=rule, live=live, host_s_200=elapsed)
    (folder / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(folder.name, rule, live, flush=True)
    return rule, live


def val_features(ck):
    x, _ = torch.load(DATA / f"edge_{ck['front']}.pt", weights_only=True, mmap=True)
    return select_view(x[-200:], ck["config"]["mode"]).float()


def resource(ck, n):
    buf, macs = build(ck, n)
    # Peak input, output and history storage with the portable two-buffer layout.
    t, w = 16, FRONTS[ck["front"]][-1]
    workspace = prefix = state = 0
    from edge_net import pad_left, pad_right

    for i, c in enumerate(n.layers):
        st, sf = c.stride
        kt, kf = c.kernel_size
        size = (kt - st) * w * c.in_channels
        prefix = max(prefix, size)
        state += size
        workspace = max(workspace, t * w * c.in_channels)
        w = (w + pad_left(c, w) + pad_right(c) - kf) // sf + 1
        t //= st
        workspace = max(workspace, t * w * c.out_channels)
        if i in n.pool_layers:
            w //= 2
            t //= 2
    return dict(
        int8_bytes=len(buf),
        macs_step=macs,
        macs_s=macs / 0.32,
        history_bytes=state,
        cnn_ram_bytes=state + 2 * (workspace + prefix),
    )


def survey():
    val = splits()[1]
    y = targets(val).numpy()
    table = []
    for f in sorted(OUT.glob("*.pt")):
        if f.stem.endswith("_qat"):
            continue
        ck, m = load_student(f.stem)
        net = folded(f.stem)[1]
        rule = tune_thresholds(y, ck["validation"].numpy())
        result = report(val, ck["validation"].numpy(), rule)
        table.append(
            dict(
                name=f.stem,
                front=ck["front"],
                mode=ck["config"]["mode"],
                seed=ck["options"]["seed"],
                draws_per_group=ck["options"]["count"],
                epoch=ck["epoch"],
                epochs=ck["options"]["epochs"],
                lr=ck["options"]["lr"],
                weight=ck["options"]["weight"],
                temperature=ck["options"]["temp"],
                parameters=sum(p.numel() for p in m.parameters()),
                **resource(ck, net),
                **rule,
                micro_f1=result["micro_f1"],
                val_map=ck["val_map"],
            )
        )
    write_csv("validation.csv", table)


def compare():
    from scale import OUT as reference

    paths = [file.parent for file in sorted(OUT.glob("*/metrics.json"))]
    write_csv("comparison.csv", compare_metrics(reference, paths))


def compare_metrics(reference, paths):
    from impact_stats import paired, resamples

    rows = splits()[2]
    truth = targets(rows).numpy().astype(bool)

    def tags(path):
        with (path / "predictions.csv").open() as f:
            data = list(csv.DictReader(f))
        assert [(r["path"], r["labels"]) for r in data] == [(r["path"], r["labels"]) for r in rows]
        return np.array([[c in r["predicted"].split("|") for c in CLASSES] for r in data])

    groups = np.array([f"{i // 300}-{r['primary']}" for i, r in enumerate(rows)])
    boot, swap = resamples(groups, draws=10000)
    baseline_tags = tags(reference)
    table = []
    for path in [reference, *paths]:
        m = json.loads((path / "metrics.json").read_text())
        check = json.loads((path / "check/metrics.json").read_text())
        effect, lo, hi, p = paired(truth, tags(path), baseline_tags, boot, swap)
        assert abs(m["macro_f1"] - effect - table[0]["macro_f1"]) < 1e-6 if table else effect == 0
        table.append(
            dict(
                name=path.name,
                macro_f1=m["macro_f1"],
                micro_f1=m["micro_f1"],
                exact=m["exact_match"],
                map=m["mean_ap"],
                overlap_micro=m["overlap_micro_f1"],
                check_macro=check["macro_f1"],
                delta=effect,
                delta_low=lo,
                delta_high=hi,
                paired_p=p,
                event_recall=m.get("live", {}).get("recall"),
            )
        )
    return table


def baseline():
    from scale import OUT as reference
    from train import predict
    from tune import features
    from tuned_model import EventCNN

    _, val, test, check = splits()
    ck = torch.load(reference / "full.pt", weights_only=True)
    model = EventCNN(**ck["config"])
    model.load_state_dict(ck["state"])
    val_rule = tune_thresholds(targets(val).numpy(), ck["validation"].numpy())
    for path, rows in [(OUT / "single", test), (OUT / "single" / "check", check)]:
        path.mkdir(exist_ok=True, parents=True)
        s = predict(model, features(rows, "both")).numpy()
        result = report(rows, s, val_rule)
        result["validation"] = val_rule
        save_results(path, result, rows, s, np.full(10, val_rule["minimum"]), val_rule["relative"])


@torch.inference_mode()
def measure(name, variants, test=False):
    _, val, main, check = splits()
    truth = events(val, candidates("train"))
    ck, raw = load_student(name)
    vx = val_features(ck)
    if test:
        reference = candidates("eval")
    for kind in variants:
        folder = OUT / f"{name}_{kind}"
        folder.mkdir(exist_ok=True)
        if kind == "fp32":

            def forward(x):
                return torch.cat([raw(t).sigmoid() for t in x.split(16)]).numpy()
        else:
            _, _, vm = export(name, kind == "qat")

            def forward(x, vm=vm):
                a = x.permute(0, 2, 3, 1).contiguous().numpy()
                return expit(np.stack([vm.run(clip) for clip in a]))

        begin = perf_counter()
        probs = forward(vx)
        elapsed = perf_counter() - begin
        rule, live = calibrate(folder, val, truth, probs, elapsed)
        if not test:
            continue
        for path, rows in [(folder, main), (folder / "check", check)]:
            parts = []
            for i in range(0, len(rows), 16):
                a = np.stack([read_audio(DATA / r["path"]) for r in rows[i : i + 16]])
                parts.append(forward(normalized(a, ck)))
            pred = np.concatenate(parts)
            save(path, rows, pred, rule, live["threshold"], events(rows, reference))
            np.save(path / "frames.npy", pred.astype("float32"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action")
    parser.add_argument("--test", action="store_true")
    parser.add_argument(
        "--variants", nargs="+", choices=["fp32", "ptq", "qat"], default=["fp32", "ptq", "qat"]
    )
    torch.set_num_threads(1)
    args = parser.parse_args()
    if args.action == "baseline":
        baseline()
    elif args.action == "compare":
        compare()
    elif args.action == "survey":
        survey()
    else:
        measure(args.action, args.variants, args.test)
