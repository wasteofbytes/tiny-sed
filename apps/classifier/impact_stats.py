"""Paired recording-level uncertainty for the frozen model comparisons."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from ablate import CHANGES, OUT
from contribution import audit_rows, write_csv
from infer import decide
from prepare import CLASSES, load_manifest

PAIRS = {
    "overall": ("tuned", "baseline"),
    **{name: ("both", name) for name in CHANGES},
    "ensemble": ("tuned", "single_fixed"),
    "cutoff_rule": ("tuned", "per_class"),
    "versus_half": ("tuned", "default"),
    "relative_floor": ("tuned", "absolute"),
    **{f"member_{n}": ("tuned", f"omit_{n}") for n in ("both", "log_fast", "pcen")},
}


def resamples(groups, draws=20000):
    rng = np.random.default_rng(2026)
    boot = np.empty((draws, len(groups)), dtype=np.float32)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        boot[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    swap = rng.integers(2, size=boot.shape, dtype=np.int8).astype(np.float32)
    return boot, swap


def f1(counts):
    # Counts are sufficient to recompute macro-F1 for each paired resample.
    twice_tp, support_plus_predicted = np.split(counts, 2, axis=-1)
    return (twice_tp / np.maximum(support_plus_predicted, 1)).mean(-1, dtype=np.float64)


def paired(y, a, b, boot, swap):
    def counts(pred):
        return np.concatenate([2 * (y & pred), y.astype(int) + pred], axis=1).astype(np.float32)
    ca, cb = counts(a), counts(b)
    sa, sb = ca.sum(0), cb.sum(0)
    effect = f1(sa) - f1(sb)
    lower, upper = np.quantile(f1(boot @ ca) - f1(boot @ cb), [.025, .975])
    # Each exchange moves the entire predicted tag set between the two systems.
    transfer = swap @ (ca - cb)
    null = f1(sa - transfer) - f1(sb + transfer)
    p = (1 + (np.abs(null) >= abs(effect) - 1e-12).sum()) / (1 + len(null))
    return effect, lower, upper, p


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.array(p_values)[order] * np.arange(len(order), 0, -1)))
    return adjusted


def bootstrap_map(y, scores, weights):
    """Weighted AP at positive thresholds, retaining all score ties."""
    ap = np.zeros(len(weights))
    for truth, score in zip(y.T, scores.T):
        order = np.argsort(-score)
        ranks = np.flatnonzero(truth[order])
        end = np.searchsorted(-score[order], -score[order[ranks]], side="right") - 1
        relevant = weights[:, order[ranks]]
        tp = relevant.cumsum(1)[:, np.searchsorted(ranks, end, side="right") - 1]
        selected = weights[:, order].cumsum(1)[:, end]
        ap += (relevant * tp / np.maximum(selected, 1)).sum(1) / np.maximum(relevant.sum(1), 1)
    return ap / y.shape[1]


def analyze():
    base = load_manifest(True)
    rows = [r for r in base if r["split"] == "test"] + audit_rows(base)
    groups = np.array([f"{i // 300}-{r['primary']}" for i, r in enumerate(rows)])
    data = dict(np.load(OUT / "scores.npz"))
    y = data["truth"].astype(bool)
    boot, swap = resamples(groups)
    summaries = []
    aps = {}
    exacts = {}
    for name in sorted(k[:-5] for k in data if k.endswith("_tags")):
        scores, tags = data[name], data[name + "_tags"]
        aps[name] = bootstrap_map(y, scores, boot[:5000])
        exacts[name] = boot @ (y == tags).all(1).astype(np.float32) / len(y)
        for cohort, idx in [("pooled", slice(None)), ("original", slice(300)), ("fresh", slice(300, None))]:
            summaries.append(dict(name=name, cohort=cohort, n=len(y[idx]),
                                  macro=f1_score(y[idx], tags[idx], average="macro"),
                                  exact=(y[idx] == tags[idx]).all(1).mean(),
                                  mAP=average_precision_score(y[idx], scores[idx]),
                                  tp=int((tags[idx] & y[idx]).sum()),
                                  fp=int((tags[idx] & ~y[idx]).sum()),
                                  fn=int((~tags[idx] & y[idx]).sum()),
                                  fixed_exact=((scores[idx] >= .25) == y[idx]).all(1).mean(),
                                  fixed_f1=f1_score(y[idx], decide(scores[idx], .25), average="macro")))
    write_csv("performance.csv", summaries)
    summary = {(r["name"], r["cohort"]): r for r in summaries}
    contrasts = []
    by_class = []
    for change, (a, b) in PAIRS.items():
        def delta(metric, cohort="pooled"):
            return summary[a, cohort][metric] - summary[b, cohort][metric]
        effect, low, high, p = paired(y, data[a + "_tags"], data[b + "_tags"], boot, swap)
        np.testing.assert_allclose(effect, delta("macro"), atol=1e-7)
        class_delta = (f1_score(y, data[a + "_tags"], average=None)
                       - f1_score(y, data[b + "_tags"], average=None))
        np.testing.assert_allclose(class_delta.mean(), delta("macro"), atol=1e-7)
        by_class.append(dict(change=change, **dict(zip(CLASSES, class_delta))))
        ap_lo, ap_hi = np.quantile(aps[a] - aps[b], [.025, .975])
        ex_lo, ex_hi = np.quantile(exacts[a] - exacts[b], [.025, .975])
        contrasts.append(dict(change=change, reference=a, comparison=b, macro=delta("macro"),
                              lo=low, hi=high, p=p, exact=delta("exact"), mAP=delta("mAP"),
                              ap_lo=ap_lo, ap_hi=ap_hi, exact_lo=ex_lo, exact_hi=ex_hi,
                              original=delta("macro", "original"), fresh=delta("macro", "fresh"),
                              fixed_f1=delta("fixed_f1"), fixed_exact=delta("fixed_exact")))
    for row, p in zip(contrasts, holm([r["p"] for r in contrasts])):
        row["holm_p"] = p
    write_csv("effects.csv", contrasts)
    write_csv("class_effects.csv", by_class)


if __name__ == "__main__":
    analyze()
