"""Ranking, threshold classification, and paired event-cluster intervals."""

import hashlib
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from study_data import EVENT


def hash_key(ids, salt):
    return np.array([int.from_bytes(hashlib.blake2b(f"{salt}:{i}".encode(), digest_size=8).digest(), "big")
                     for i in ids], dtype=np.uint64)


def rank_summary(y, scores):
    return {"ap": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores)}


def budget(n):
    return math.floor(n / 10)


def validation_threshold(scores):
    """With a strict comparison, a cutoff tie cannot overspend the validation budget."""
    return float(np.sort(scores)[-(budget(len(scores)) + 1)])


def rank_flags(scores, ids):
    ties = hash_key(ids, "ranking-tie-v1")
    selected = np.lexsort((ties, -scores))[:budget(len(scores))]
    flags = np.zeros(len(scores), dtype=bool)
    flags[selected] = True
    return flags


def measure(y, scores, ids, threshold):
    y = np.asarray(y, dtype=bool)
    flags = scores > threshold
    top = rank_flags(scores, ids)
    tp, fp = int((y & flags).sum()), int((~y & flags).sum())
    tn, fn = int((~y & ~flags).sum()), int((y & ~flags).sum())
    n, positives = len(y), int(y.sum())
    top_tp, k = int((y & top).sum()), int(top.sum())
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives
    return ({
        "n": n, "positives": positives, "prevalence": positives / n,
        **rank_summary(y, scores), "threshold": threshold, "flags": tp + fp,
        "accuracy": (tp + tn) / n, "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall, "f1": 2 * tp / (2 * tp + fp + fn),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "top_k": k, "top_tp": top_tp, "top_precision": top_tp / k,
        "top_recall": top_tp / positives, "top_lift": (top_tp / k) / (positives / n),
    }, flags, top)


def bootstrap_intervals(predictions, keys, reference, repeats=1500):
    """Use identical event draws for every model, with exact score-tie handling."""
    event_codes, groups = pd.factorize(predictions[EVENT], sort=True)
    y = predictions.recovered.to_numpy()
    layouts = {}
    draws = {name: [] for name in keys}
    for name in keys:
        scores = predictions[f"{name}_score"].to_numpy()
        order = np.argsort(-scores, kind="stable")
        ends = np.r_[np.flatnonzero(scores[order][1:] != scores[order][:-1]), len(scores) - 1]
        layouts[name] = event_codes[order], y[order], ends
    rng = np.random.default_rng(20261211)
    for size in [50] * (repeats // 50) + ([repeats % 50] if repeats % 50 else []):
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=size)
        for name, (codes, sorted_y, ends) in layouts.items():
            w = weights[:, codes]
            tp = np.cumsum(w * sorted_y, axis=1)[:, ends]
            fp = np.cumsum(w * (1 - sorted_y), axis=1)[:, ends]
            p, n = tp[:, -1], fp[:, -1]
            dtp = np.diff(tp, axis=1, prepend=0)
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ap = (dtp * precision).sum(axis=1) / p
                auc = (dtp * (n[:, None] - fp + np.diff(fp, axis=1, prepend=0) * 0.5)).sum(axis=1) / (p * n)
            draws[name].append(np.column_stack((ap, auc)))

    samples = {key: np.vstack(value) for key, value in draws.items()}
    rows = []
    for key, values in samples.items():
        for j, metric in enumerate(("ap", "roc_auc")):
            rather_than_reference = values[:, j] - samples[reference][:, j]
            lo, hi = np.nanquantile(values[:, j], [.025, .975])
            dlo, dhi = np.nanquantile(rather_than_reference, [.025, .975])
            rows.append({"model": key, "metric": metric, "reference": reference,
                         "ci_low": lo, "ci_high": hi, "difference_ci_low": dlo,
                         "difference_ci_high": dhi, "valid_draws": int(np.isfinite(values[:, j]).sum())})
    return pd.DataFrame(rows)
