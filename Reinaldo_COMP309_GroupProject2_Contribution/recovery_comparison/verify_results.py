"""Recompute saved metrics from per-row scores and verify the frozen event protocol."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from model_specs import specs
from study_data import CAT, EVENT, FOLDS, HERE, NUM, SPLIT_SHA256, attach_assignments, load_snapshot, make_assignments

CSV = HERE.parent / "data" / "Bicycle_Thefts_Open_Data.csv"


def close(expected, observed):
    np.testing.assert_allclose(expected, observed, atol=1e-12, rtol=0)


def tie_key(object_id):
    return hashlib.blake2b(f"ranking-tie-v1:{object_id}".encode(), digest_size=8).digest()


def data_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def check_scores(frame, metrics, selections, partition):
    observed = frame.recovered.to_numpy()
    ids = frame.OBJECTID.to_numpy()
    positives, k = int(observed.sum()), len(frame) // 10
    tie_keys = list(map(tie_key, ids))
    for key, reported in metrics.items():
        s = frame[f"{key}_score"].to_numpy()
        assert np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all()
        threshold = selections[key]["threshold"]
        labels = s > threshold
        np.testing.assert_array_equal(frame[f"{key}_flag"], labels)
        ordered = sorted(range(len(frame)), key=lambda i: (-s[i], tie_keys[i]))
        exact = np.zeros(len(frame), dtype=bool)
        exact[ordered[:k]] = True
        np.testing.assert_array_equal(frame[f"{key}_top"], exact)
        tn, fp, fn, tp = confusion_matrix(observed, labels, labels=[0, 1]).ravel()
        top_tp = int(observed[exact].sum())
        assert tn + fp + fn + tp == len(frame)
        assert tp + fn == positives
        if partition == "validation":
            assert labels.sum() <= k
            assert threshold == s[ordered[k]]
        checks = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "flags": labels.sum(),
                  "ap": average_precision_score(observed, s), "roc_auc": roc_auc_score(observed, s),
                  "accuracy": accuracy_score(observed, labels),
                  "balanced_accuracy": balanced_accuracy_score(observed, labels),
                  "precision": precision_score(observed, labels, zero_division=0),
                  "recall": recall_score(observed, labels, zero_division=0),
                  "f1": f1_score(observed, labels, zero_division=0),
                  "top_k": k, "top_tp": top_tp, "top_precision": top_tp / k, "top_recall": top_tp / positives,
                  "top_lift": top_tp / k / (positives / len(observed)), "threshold": threshold,
                  "n": len(observed), "positives": positives, "prevalence": positives / len(observed)}
        for name, calculated in checks.items():
            close(calculated, reported[name])


def verify(dataset, result):
    _, full, expected_exclusions = load_snapshot(dataset)
    assignments = make_assignments(full).to_csv(index=False, lineterminator="\n").encode()
    assert hashlib.sha256(assignments).hexdigest() == SPLIT_SHA256
    full = attach_assignments(full)
    assert full.groupby(EVENT).partition.nunique().max() == 1
    assert full.loc[full.partition.eq("train")].groupby(EVENT).train_cv_fold.nunique().max() == 1
    assert {"STATUS", "PRIMARY_OFFENCE", "OBJECTID", EVENT}.isdisjoint(CAT + NUM)
    pd.testing.assert_frame_equal(data_csv(result / "cohort_exclusions.csv"), expected_exclusions,
                                  check_dtype=False)

    chosen = data_csv(result / "cv_selected.csv").set_index("model")
    folds = data_csv(result / "cv_folds.csv")
    expected = {m.key: len(m.options) for m in specs()} | {"majority": 1, "random": 1}
    assert len(folds) == FOLDS * sum(expected.values())
    for key, candidates in folds.groupby("model"):
        assert candidates.candidate.nunique() == expected[key]
        for _, tried in candidates.groupby("candidate"):
            assert sorted(tried.fold) == list(range(1, FOLDS + 1))
        best = candidates.groupby("candidate").agg(ap=("ap", "mean"), auc=("roc_auc", "mean"))
        winner = best.sort_values(["ap", "auc"], ascending=False, kind="stable").index[0]
        assert chosen.loc[key, "candidate"] == winner

    all_metrics = data_csv(result / "test_metrics.csv")
    all_splits = data_csv(result / "split_summary.csv")
    frozen = json.loads((result / "selection_frozen.json").read_text(encoding="utf-8"))
    ci = data_csv(result / "paired_event_bootstrap.csv")
    primary = full.loc[full.theft_proxy]
    for cohort, data in (("primary", primary), ("full", full), ("no_delay", primary)):
        metrics = all_metrics.loc[all_metrics.cohort.eq(cohort)].set_index("model")
        config, selection = frozen[cohort]["models"], frozen[cohort]["validation_winner"]
        assert set(metrics.index) == set(config) == set(expected)
        ranked = [key for key in sorted(config) if key not in {"majority", "random"}]
        assert selection == min(ranked, key=lambda key: (-config[key]["ap"], -config[key]["roc_auc"], key))
        assert metrics.index[metrics.selected_on_validation].tolist() == [selection]
        local_ci = ci.loc[ci.cohort.eq(cohort)]
        assert set(local_ci.reference) == {selection}
        assert len(local_ci) == 2 * len(expected) and local_ci.valid_draws.eq(1500).all()
        for key in expected:
            assert config[key]["candidate"] == chosen.loc[key, "candidate"]
            close(metrics.loc[key, "validation_ap"], config[key]["ap"])
        for subset in ("train", "validation", "test"):
            sample = data.loc[data.partition.eq(subset)]
            split = all_splits.loc[all_splits.cohort.eq(cohort) & all_splits.partition.eq(subset)].iloc[0]
            assert (split.rows, split.events, split.positives) == (len(sample), sample[EVENT].nunique(),
                                                                 sample.recovered.sum())
            if subset == "train":
                continue
            predictions = data_csv(result / f"{subset}_predictions_{cohort}.csv.gz")
            pd.testing.assert_frame_equal(predictions[["OBJECTID", EVENT, "recovered"]],
                                          sample[["OBJECTID", EVENT, "recovered"]].reset_index(drop=True),
                                          check_dtype=False)
            check_scores(predictions, config if subset == "validation" else metrics.to_dict("index"),
                         config, subset)
    expected_figures = {
        "confusion_matrices", "data_quality", "dataset_cleaning", "model_comparison",
        "paired_ap", "precision_recall", "roc", "validation_importance",
    }
    assert expected_figures <= {path.stem for path in (result / "figures").glob("*.png")}
    print(f"Verified {len(all_metrics)} holdout rows, all validation predictions, CV folds, and event split IDs.")


def compare(first, second):
    # The published results also carry a record from the separate original-script runs.
    native_record = Path("native_runs.csv")
    one = {p.relative_to(first) for p in first.rglob("*") if p.is_file()} - {native_record}
    two = {p.relative_to(second) for p in second.rglob("*") if p.is_file()} - {native_record}
    assert one == two, f"Output inventory differs: {one ^ two}"
    for name in sorted(one):
        if name.suffix == ".gz":
            left, right = gzip.decompress((first / name).read_bytes()), gzip.decompress((second / name).read_bytes())
        else:
            left, right = (first / name).read_bytes(), (second / name).read_bytes()
        assert left == right, f"Re-run differs: {name}"
    print(f"Verified {len(one)} identical artifacts across the two runs (CSV payloads for gzip files).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--dataset", type=Path, default=CSV)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    verify(args.dataset, args.results)
    if args.compare:
        verify(args.dataset, args.compare)
        compare(args.results, args.compare)


if __name__ == "__main__":
    main()
