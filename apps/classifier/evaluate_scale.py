"""Calibrate the fixed five-member ensemble on validation, then assess promotion."""
import csv
import shutil

import torch
from sklearn.metrics import average_precision_score

from evaluate import plot_curves, save_results
from evaluate_tuned import score_audio, tune_thresholds
from evaluate_wide import benchmark
from infer import load_model
from prepare import CLASSES
from scale import MANIFEST, MEMBERS, OUT, WIDE, assign, balanced_orders
from train import targets
from wide import splits


def calibrate(val, previous):
    if tuple(previous["names"]) != MEMBERS or tuple(previous["classes"]) != CLASSES:
        raise ValueError("Reference checkpoint has changed")
    with MANIFEST.open() as f:
        train = list(csv.DictReader(f))
    primary = assign(targets(train))
    checkpoints, members, scores = {}, [], []
    for name, old in zip(MEMBERS, previous["members"], strict=True):
        c = torch.load(OUT / f"{name}.pt", weights_only=True)
        if c["config"] != old["config"] or tuple(c["classes"]) != CLASSES:
            raise ValueError(f"Unexpected member configuration for {name}")
        members.append(dict(config=c["config"], state=c["state"]))
        scores.append(c["validation"])
        seed = 43 if name == "full" else 42
        epochs = 18 if name == "slow" else 26
        orders = balanced_orders(primary, epochs, seed)
        checkpoints[name] = dict(seed=seed, epoch=c["epoch"], val_map=c["val_map"],
                                 clips_at_checkpoint=len(orders[:c["epoch"]].unique()),
                                 clips_seen=len(orders.unique()), draws_per_epoch=orders.size(1))
    mean = torch.stack(scores).mean(0)
    y = targets(val).numpy()
    rule = tune_thresholds(y, mean.numpy())
    rule["val_map"] = float(average_precision_score(y, mean.numpy()))
    pack = dict(names=list(MEMBERS), members=members, classes=CLASSES,
                thresholds=torch.full((len(CLASSES),), rule["minimum"]), relative=rule["relative"])
    torch.testing.assert_close(score_audio(load_model(pack), val), mean, atol=1e-5, rtol=1e-4)
    return pack, rule, checkpoints


def qualifies(main, check):
    return (main["macro_f1"] > main["previous"]["macro_f1"]
            and main["exact_match"] >= main["previous"]["exact_match"]
            and check["macro_f1"] >= check["previous"]["macro_f1"])


def evaluate():
    _, val, test, check = splits()
    previous = torch.load(WIDE / "best.pt", weights_only=True)
    pack, rule, checkpoints = calibrate(val, previous)
    torch.save(pack, OUT / "candidate.pt")
    print("Validation", rule, flush=True)
    main, scores = benchmark(test, pack, previous)
    secondary, check_scores = benchmark(check, pack, previous)
    if main["parameters"] != main["previous"]["parameters"]:
        raise ValueError("Model size changed")
    promoted = qualifies(main, secondary)
    main.update(validation=rule, checkpoints=checkpoints, promoted=promoted)
    (OUT / "check").mkdir(exist_ok=True)
    save_results(OUT, main, test, scores, pack["thresholds"].numpy(), pack["relative"])
    save_results(OUT / "check", secondary, check, check_scores, pack["thresholds"].numpy(), pack["relative"])
    plot_curves(OUT, MEMBERS)
    if promoted:
        shutil.copyfile(OUT / "candidate.pt", OUT / "promoted.pt")
    else:
        (OUT / "promoted.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
