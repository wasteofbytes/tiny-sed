"""Score frozen comparisons on the original test set plus a disjoint replication."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ablate import CHANGES, OUT
from evaluate_tuned import tune_thresholds
from infer import decide, load_model
from prepare import (CLASSES, ROOT, candidates, fetch, load_manifest, overlaps,
                     validate, verify_audio)
from train import RUNS, examples, predict, targets, thresholds
from tune import OUT as TUNED, features
from tuned_model import EventCNN


def audit_rows(base):
    with (ROOT / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    validate([r for r in base if r["split"] != "test"] + audit, expanded=True)
    videos = [Path(r["path"]).stem[:11] for r in base + audit]
    if len(set(videos)) != len(videos):
        raise ValueError("Audit recordings must come from distinct videos")
    return audit


def prepare_audit():
    rows = load_manifest(True)
    audit = audit_rows(rows)
    available = candidates("eval")
    for r in audit:
        events = available[r["path"]]
        if {e[2] for e in events} != set(r["labels"].split("|")) or int(r["overlap"]) != overlaps(events):
            raise ValueError(r["path"])
    with ThreadPoolExecutor(5) as pool:
        for error in pool.map(fetch, audit):
            if error:
                raise RuntimeError(error)
    verify_audio(rows + audit)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score():
    base = load_manifest(True)
    val = [r for r in base if r["split"] == "validation"]
    test = [r for r in base if r["split"] == "test"] + audit_rows(base)
    verify_audio(base + test[300:])
    vy = targets(val)
    result = {"truth": targets(test).numpy()}
    calibration = []

    def store(name, scores, cutoffs, ratio=0.):
        result[name] = scores.numpy()
        result[name + "_tags"] = decide(scores.numpy(), cutoffs, ratio)
        calibration.append(dict(name=name, relative=ratio,
                                **{c: float(t) for c, t in zip(CLASSES, np.broadcast_to(cutoffs, (10,)))}))

    original = torch.load(RUNS / "best.pt", weights_only=True)
    original_scores = predict(load_model(original), examples(test)[0])
    store("baseline", original_scores, original["thresholds"].numpy())

    pack = torch.load(TUNED / "best.pt", weights_only=True)
    outputs, validation = {}, {}
    x = features(test, "both")
    for name in [*pack["names"], *CHANGES]:
        path = (OUT if name in CHANGES else TUNED) / f"{name}.pt"
        state = torch.load(path, weights_only=True)
        if name in CHANGES or name == "both":
            assert state["epoch"] == 18
        options = CHANGES.get(name, {})
        data = features(test, "both", 40) if options.get("bands") == 40 else x
        if "mute" in options:
            data = data.clone()
            data[:, options["mute"]] = 0
        config = state["config"]
        model = EventCNN(**config).to(memory_format=torch.channels_last)
        model.load_state_dict(state["state"])
        view = {"log": data[:, :1], "pcen": data[:, 1:], "both": data}[config["mode"]]
        outputs[name] = predict(model, view)
        validation[name] = state["validation"]
        cut = tune_thresholds(vy.numpy(), validation[name].numpy())
        store(name, outputs[name], cut["minimum"], cut["relative"])
        print(name, "scored", flush=True)

    def average(values, names):
        return torch.stack([values[n] for n in names]).mean(0)

    scores = average(outputs, pack["names"])
    vs = average(validation, pack["names"])
    cuts, ratio = pack["thresholds"].numpy(), pack["relative"]
    store("tuned", scores, cuts, ratio)
    store("single_fixed", outputs["both"], cuts, ratio)
    store("per_class", scores, thresholds(vy, vs).numpy())
    store("default", scores, .5)
    store("absolute", scores, cuts)
    for name in pack["names"]:
        store("omit_" + name, average(outputs, [n for n in pack["names"] if n != name]), cuts, ratio)

    # Reconstruct the two original reports before comparing any new outcomes.
    for name, folder in [("baseline", RUNS), ("tuned", TUNED)]:
        with (folder / "predictions.csv").open() as f:
            saved = list(csv.DictReader(f))
        assert [r["path"] for r in saved] == [r["path"] for r in test[:300]]
        recorded = [[float(r[c]) for c in CLASSES] for r in saved]
        np.testing.assert_allclose(result[name][:300], recorded, atol=1e-5, rtol=1e-4)
        np.testing.assert_array_equal(result[name + "_tags"][:300],
                                      [[c in r["predicted"].split("|") for c in CLASSES] for r in saved])
    write_csv("cutoffs.csv", calibration)
    np.savez_compressed(OUT / "scores.npz", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "score"))
    torch.set_num_threads(1)
    if parser.parse_args().step == "prepare":
        prepare_audit()
    else:
        score()
