"""Select by validation mAP, then compare the frozen ensembles on paired clips."""
import numpy as np
import torch

from evaluate import metrics, plot_curves, save_results
from evaluate_tuned import score_audio, select, tune_thresholds
from impact_stats import bootstrap_map, paired, resamples
from infer import decide, load_model
from train import targets
from tune import OUT as TUNED
from wide import OUT, TRIALS, splits


def choose(val, previous):
    y = targets(val).numpy()
    checkpoints = {n: torch.load(OUT / f"{n}.pt", weights_only=True) for n in TRIALS}
    individual = {n: dict(epoch=c["epoch"], val_map=c["val_map"],
                          **tune_thresholds(y, c["validation"].numpy())) for n, c in checkpoints.items()}
    for n in previous["names"]:
        checkpoints[n] = torch.load(TUNED / f"{n}.pt", weights_only=True)
    pack, trials = select(checkpoints, y, previous["names"])
    expected = torch.stack([checkpoints[n]["validation"] for n in pack["names"]]).mean(0)
    torch.testing.assert_close(score_audio(load_model(pack), val), expected, atol=1e-5, rtol=1e-4)
    return pack, trials, individual


def compare(test, y, scores, tags, old_scores, old_tags):
    groups = np.array([f"{i // 300}-{r['primary']}" for i, r in enumerate(test)])
    boot, swap = resamples(groups)
    delta, low, high, p = paired(y, tags, old_tags, boot, swap)
    correct = (y == tags).all(1)
    before = (y == old_tags).all(1)
    exact = boot @ (correct.astype(np.float32) - before) / len(y)
    ap = bootstrap_map(y, scores, boot[:5000]) - bootstrap_map(y, old_scores, boot[:5000])
    return dict(macro_f1_change=delta, macro_f1_ci=[low, high], paired_p=p,
                exact_ci=np.quantile(exact, [.025, .975]).tolist(),
                mean_ap_ci=np.quantile(ap, [.025, .975]).tolist(),
                corrected=int((correct & ~before).sum()), regressed=int((before & ~correct).sum()))


def benchmark(test, pack, previous):
    y = targets(test).numpy().astype(bool)
    overlap = np.array([r["overlap"] == "1" for r in test])

    def score(checkpoint):
        model = load_model(checkpoint)
        scores = score_audio(model, test).numpy()
        cuts, ratio = checkpoint["thresholds"].numpy(), checkpoint["relative"]

        def summarize(idx):
            return metrics(y[idx], scores[idx], cuts, overlap[idx], ratio)

        report = summarize(slice(None))
        report.update(selected=checkpoint["names"], relative=ratio,
                      parameters=sum(p.numel() for p in model.parameters()))
        if len(test) == 600:
            report.update(original=summarize(slice(300)), audit=summarize(slice(300, None)))
        return report, scores, decide(scores, cuts, ratio)

    result, scores, tags = score(pack)
    old, old_scores, old_tags = score(previous)
    result.update(previous=old, comparison=compare(test, y, scores, tags, old_scores, old_tags))
    return result, scores


def evaluate():
    _, val, test, check = splits()
    previous = torch.load(TUNED / "best.pt", weights_only=True)
    pack, trials, individual = choose(val, previous)
    torch.save(pack, OUT / "best.pt")
    print("Selected", pack["names"], flush=True)
    for folder, rows in [(OUT, test), (OUT / "check", check)]:
        folder.mkdir(exist_ok=True)
        result, scores = benchmark(rows, pack, previous)
        if folder == OUT:
            result.update(validation=trials, checkpoints=individual)
        save_results(folder, result, rows, scores, pack["thresholds"].numpy(), pack["relative"])
    plot_curves(OUT, TRIALS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
