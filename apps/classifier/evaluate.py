"""Lock the best validation checkpoint and score its whole-file predictions."""
import csv
import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_fscore_support)

from infer import decide, load_model
from prepare import CLASSES, load_manifest
from train import RUNS, SEEDS, examples, predict


def metrics(y, scores, thresholds, overlap, relative=0.):
    tags = decide(scores, thresholds, relative)
    precision, recall, f1, support = precision_recall_fscore_support(y, tags, zero_division=0)
    ap = average_precision_score(y, scores, average=None)
    per_class = {}
    for i, name in enumerate(CLASSES):
        per_class[name] = dict(support=int(support[i]), precision=float(precision[i]),
                               recall=float(recall[i]), f1=float(f1[i]), ap=float(ap[i]),
                               threshold=float(thresholds[i]))
    return dict(files=len(y), macro_f1=float(f1.mean()), mean_ap=float(ap.mean()),
                micro_f1=float(f1_score(y, tags, average="micro")),
                exact_match=float(accuracy_score(y, tags)),
                exact_count=int(np.all(y == tags, axis=1).sum()),
                overlap_files=int(overlap.sum()),
                overlap_micro_f1=float(f1_score(y[overlap], tags[overlap], average="micro")),
                overlap_exact_match=float(accuracy_score(y[overlap], tags[overlap])),
                per_class=per_class)


def plot_curves(out=RUNS, trials=SEEDS):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for seed in trials:
        history = np.loadtxt(out / f"{seed}.csv", delimiter=",", skiprows=1, ndmin=2)
        name = f"Seed {seed}" if isinstance(seed, int) else seed
        for i, title in enumerate(["Training loss", "Validation loss", "Validation mAP"]):
            axes[i].plot(history[:, 0], history[:, i + 1], label=name)
            axes[i].set(title=title, xlabel="Epoch")
            axes[i].grid(alpha=0.2)
    axes[2].legend()
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)


def evaluate():
    checkpoints = [torch.load(RUNS / f"{s}.pt", weights_only=True) for s in SEEDS]
    best = max(checkpoints, key=lambda x: x["val_map"])
    shutil.copyfile(RUNS / f"{best['seed']}.pt", RUNS / "best.pt")
    model = load_model(best)
    cutoffs = best["thresholds"].numpy()
    rows = [r for r in load_manifest() if r["split"] == "test"]
    x, y = examples(rows)
    scores = predict(model, x).numpy()
    overlap = np.array([r["overlap"] == "1" for r in rows])
    result = metrics(y.numpy(), scores, cutoffs, overlap)
    result["selected_seed"] = best["seed"]
    result["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result["validation"] = [{k: c[k] for k in ("seed", "epoch", "val_map")} for c in checkpoints]
    save_results(RUNS, result, rows, scores, cutoffs)
    plot_curves()


def save_results(out, result, rows, scores, cutoffs, relative=0.):
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path", "labels", "overlap", "predicted", *CLASSES])
        for r, p, mask in zip(rows, scores, decide(scores, cutoffs, relative)):
            tags = "|".join(t for t, hit in zip(CLASSES, mask) if hit)
            writer.writerow([r["path"], r["labels"], r["overlap"], tags, *p.tolist()])
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate()
