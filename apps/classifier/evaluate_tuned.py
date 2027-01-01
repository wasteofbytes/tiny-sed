"""Choose an ensemble size and two shared thresholds before loading test audio."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from evaluate import metrics, plot_curves, save_results
from infer import decide, load_model
from prepare import CLASSES, DATA, load_manifest, read_audio
from train import targets
from tune import OUT, TRIALS


def tune_thresholds(y, scores):
    # Limit calibration to two shared values because validation has only 20 primary clips per class.
    best = (-1., -1.)
    for minimum in range(10, 61, 5):
        for ratio in (0., 0.3, 0.5, 0.65, 0.8):
            tags = decide(scores, minimum / 100, ratio)
            quality = (float(f1_score(y, tags, average="macro")), float(accuracy_score(y, tags)))
            if quality > best:
                best = quality
                threshold, relative = minimum / 100, ratio
    return dict(minimum=threshold, relative=relative, macro_f1=best[0], exact_match=best[1])


def select(checkpoints, y, reference=()):
    ranked = sorted((n for n in checkpoints if n not in reference),
                    key=lambda n: checkpoints[n]["val_map"], reverse=True)
    groups = [ranked[:count] for count in range(1, len(ranked) + 1)]
    if reference:
        groups += [list(reference) + ranked[:count] for count in range(len(ranked) + 1)]
    trials = []
    for names in groups:
        scores = torch.stack([checkpoints[n]["validation"] for n in names]).mean(0).numpy()
        trials.append(dict(names=names, val_map=float(average_precision_score(y, scores)),
                           **tune_thresholds(y, scores)))
    winner = max(trials, key=lambda t: t["val_map"])
    members = [{k: checkpoints[n][k] for k in ("config", "state")} for n in winner["names"]]
    model = dict(members=members, classes=CLASSES, names=winner["names"],
                 thresholds=torch.full((len(CLASSES),), winner["minimum"]), relative=winner["relative"])
    return model, trials


@torch.inference_mode()
def score_audio(model, rows):
    scores = []
    for i in range(0, len(rows), 16):
        batch = np.stack([read_audio(DATA / r["path"]) for r in rows[i:i + 16]])
        scores.append(model(torch.from_numpy(batch)))
    return torch.cat(scores)


def evaluate():
    rows = load_manifest(True)
    val = [r for r in rows if r["split"] == "validation"]
    checkpoints = {n: torch.load(OUT / f"{n}.pt", weights_only=True) for n in TRIALS}
    pack, trials = select(checkpoints, targets(val).numpy())
    torch.save(pack, OUT / "best.pt")
    model = load_model(pack)
    expected = torch.stack([checkpoints[n]["validation"] for n in pack["names"]]).mean(0)
    torch.testing.assert_close(score_audio(model, val), expected, atol=1e-5, rtol=1e-4)
    test = [r for r in rows if r["split"] == "test"]
    scores = score_audio(model, test).numpy()
    overlap = np.array([r["overlap"] == "1" for r in test])
    cuts, ratio = pack["thresholds"].numpy(), pack["relative"]
    result = metrics(targets(test).numpy(), scores, cuts, overlap, ratio)
    result.update(parameters=sum(p.numel() for p in model.parameters()), selected=pack["names"],
                  relative=ratio, validation=trials,
                  checkpoints={n: dict(epoch=c["epoch"], val_map=c["val_map"]) for n, c in checkpoints.items()})
    save_results(OUT, result, test, scores, cuts, ratio)
    plot_curves(OUT, TRIALS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
