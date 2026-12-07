"""Reproduce the fair comparison from Spyder or a terminal."""

import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from evaluation import bootstrap_intervals, hash_key, measure, rank_summary, validation_threshold
from model_specs import specs
from study_data import CAT, EVENT, FOLDS, HERE, NUM, SPLIT_SHA256, attach_assignments, features, load_snapshot, sha256

BASELINES = {"majority": "Majority baseline", "random": "Random ranking baseline"}
DEFAULT_CSV = HERE.parent / "data" / "Bicycle_Thefts_Open_Data.csv"


def transform(train, evaluation, numeric):
    preprocessor = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="MISSING"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=.01,
                                            sparse_output=False)), CAT),
    ])
    x = preprocessor.fit_transform(train)
    return preprocessor, x, preprocessor.transform(evaluation)


def training_arrays(x, y, n_numeric):
    """Share the deterministic, fold-local resample across Anthony's model fits."""
    balanced_x, balanced_y = SMOTE(random_state=42).fit_resample(x, y)
    balanced_x[len(x):, n_numeric:] = np.rint(balanced_x[len(x):, n_numeric:])
    return {"none": (x, y), "smote_round": (balanced_x, balanced_y)}


def model_scores(estimator, x):
    # Fix the numerical precision used for every ranking to make near-ties reproducible.
    return estimator.predict_proba(x)[:, 1].round(12)


def baselines(ids):
    return {"majority": np.zeros(len(ids)),
            "random": (hash_key(ids, "random-baseline-v1") >> 11).astype(float) / 2**53}


def grouped_cv(train, models):
    numeric = NUM
    x = features(train)
    y, fold_ids = train.recovered.to_numpy(), train.train_cv_fold.to_numpy()
    all_rows = []
    for hold in range(1, FOLDS + 1):
        a, b = fold_ids != hold, fold_ids == hold
        _, fit, val = transform(x.loc[a], x.loc[b], numeric)
        arrays = training_arrays(fit, y[a], len(numeric))
        for model in models:
            print(f"CV fold {hold}/{FOLDS}  {model.author} {model.name}", flush=True)
            for i, params in enumerate(model.options):
                est = clone(model.estimator).set_params(**params).fit(*arrays[model.balance])
                all_rows.append({"model": model.key, "candidate": i, "fold": hold,
                                 "params": json.dumps(params, sort_keys=True),
                                 **rank_summary(y[b], model_scores(est, val))})
        for key, scores in baselines(train.loc[b, "OBJECTID"]).items():
            all_rows.append({"model": key, "candidate": 0, "fold": hold,
                             "params": "{}", **rank_summary(y[b], scores)})
    results = pd.DataFrame(all_rows)
    means = results.groupby(["model", "candidate", "params"], as_index=False).agg(
        cv_ap=("ap", "mean"), cv_ap_sd=("ap", "std"), cv_roc_auc=("roc_auc", "mean"),
        cv_roc_auc_sd=("roc_auc", "std"))
    chosen = (means.sort_values(["cv_ap", "cv_roc_auc", "candidate"], ascending=[False, False, True])
              .drop_duplicates("model").set_index("model"))
    return results, means, chosen


def fit_and_freeze(name, cohort, numeric, models, chosen):
    train = cohort.loc[cohort.partition.eq("train")]
    val = cohort.loc[cohort.partition.eq("validation")]
    y_train, y_val = train.recovered.to_numpy(), val.recovered.to_numpy()
    prep, x_train, x_val = transform(features(train), features(val), numeric)
    arrays = training_arrays(x_train, y_train, len(numeric))
    scores = baselines(val.OBJECTID)
    fitted = {}
    for model in models:
        print(f"Training {name}  {model.author} {model.name}", flush=True)
        params = json.loads(chosen.loc[model.key, "params"])
        est = clone(model.estimator).set_params(**params).fit(*arrays[model.balance])
        fitted[model.key] = est
        scores[model.key] = model_scores(est, x_val)
    results = {}
    val_predictions = val[["OBJECTID", EVENT, "recovered"]].copy()
    for key, values in scores.items():
        threshold = validation_threshold(values)
        metrics, flags, top = measure(y_val, values, val.OBJECTID, threshold)
        results[key] = {"candidate": int(chosen.loc[key, "candidate"]), **metrics}
        val_predictions[f"{key}_score"] = values
        val_predictions[f"{key}_flag"] = flags.astype("int8")
        val_predictions[f"{key}_top"] = top.astype("int8")
    selection = min(fitted, key=lambda k: (-results[k]["ap"], -results[k]["roc_auc"], k))
    return prep, fitted, results, selection, val_predictions


def save_csv(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None)


def save_json(value, path):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_holdout(name, cohort, prepared, labels, out):
    prep, fitted, validation, selection, val_predictions = prepared
    test = cohort.loc[cohort.partition.eq("test")]
    x_test = prep.transform(features(test))
    y = test.recovered.to_numpy()
    scores = baselines(test.OBJECTID)
    scores.update({key: model_scores(est, x_test) for key, est in fitted.items()})
    predictions = test[["OBJECTID", EVENT, "recovered"]].copy()
    results = []
    for key, s in scores.items():
        metrics, flags, top = measure(y, s, test.OBJECTID, validation[key]["threshold"])
        author, label = labels[key]
        results.append({"cohort": name, "model": key, "author": author, "estimator": label,
                        "validation_ap": validation[key]["ap"], "selected_on_validation": key == selection,
                        **metrics})
        predictions[f"{key}_score"] = s
        predictions[f"{key}_flag"] = flags.astype("int8")
        predictions[f"{key}_top"] = top.astype("int8")
    save_csv(val_predictions, out / f"validation_predictions_{name}.csv.gz")
    save_csv(predictions, out / f"test_predictions_{name}.csv.gz")
    return pd.DataFrame(results), predictions


def validation_importance(primary, prepared):
    """Measure source-field permutation drops on validation after freezing selection."""
    prep, fitted, validation, _, _ = prepared
    hold = primary.loc[primary.partition.eq("validation")]
    val = features(hold)
    y = hold.recovered.to_numpy()
    rng = np.random.default_rng(42)
    permuted = {}
    for column in NUM + CAT:
        permuted[column] = []
        for _ in range(2):
            changed = val.assign(**{column: rng.permutation(val[column].to_numpy())})
            permuted[column].append(prep.transform(changed))
    rows, coefficients = [], []
    for key, estimator in fitted.items():
        print(f"Validation importance  {key}", flush=True)
        for col, matrices in permuted.items():
            change = [validation[key]["ap"] - rank_summary(y, model_scores(estimator, x))["ap"]
                      for x in matrices]
            rows.append({"model": key, "feature": col, "mean_ap_drop": np.mean(change),
                         "repeat_1_ap_drop": change[0], "repeat_2_ap_drop": change[1]})
        if hasattr(estimator, "coef_"):
            coefficients.extend({"model": key, "transformed_feature": name, "coefficient": weight}
                                for name, weight in zip(prep.get_feature_names_out(), estimator.coef_[0]))
    return pd.DataFrame(rows), pd.DataFrame(coefficients)


def run(dataset, out):
    raw, full, exclusions = load_snapshot(dataset)
    full = attach_assignments(full)
    primary = full.loc[full.theft_proxy]
    cohorts = {"primary": (primary, NUM), "full": (full, NUM),
               "no_delay": (primary, [column for column in NUM if column != "LOG_REPORT_DELAY"])}
    out.mkdir(parents=True, exist_ok=True)
    models = specs()
    labels = {m.key: (m.author, m.name) for m in models}
    labels.update({key: ("Baseline", name) for key, name in BASELINES.items()})
    folds, candidates, chosen = grouped_cv(primary.loc[primary.partition.eq("train")], models)
    save_csv(folds, out / "cv_folds.csv")
    save_csv(candidates, out / "cv_candidates.csv")
    save_csv(chosen.reset_index(), out / "cv_selected.csv")
    prepared = {key: fit_and_freeze(key, df, num, models, chosen) for key, (df, num) in cohorts.items()}
    frozen = {key: {"validation_winner": values[3], "models": values[2]}
              for key, values in prepared.items()}
    save_json(frozen, out / "selection_frozen.json")
    print("Configuration, validation choices and thresholds frozen. Evaluating holdouts.", flush=True)

    results, splits, intervals = [], [], []
    for key, (df, _) in cohorts.items():
        scores, predictions = evaluate_holdout(key, df, prepared[key], labels, out)
        results.append(scores)
        interval = bootstrap_intervals(predictions, labels, prepared[key][3])
        interval.insert(0, "cohort", key)
        intervals.append(interval)
        for partition, group in df.groupby("partition"):
            splits.append({"cohort": key, "partition": partition, "rows": len(group),
                           "events": group[EVENT].nunique(), "positives": int(group.recovered.sum()),
                           "prevalence": group.recovered.mean()})
    metrics = pd.concat(results, ignore_index=True)
    ci = pd.concat(intervals, ignore_index=True)
    save_csv(metrics, out / "test_metrics.csv")
    save_csv(ci, out / "paired_event_bootstrap.csv")
    save_csv(pd.DataFrame(splits), out / "split_summary.csv")

    importance, coefficients = validation_importance(primary, prepared["primary"])
    save_csv(importance, out / "feature_importance.csv")
    save_csv(coefficients, out / "logistic_coefficients.csv")
    from figures import build_figures
    build_figures(raw, full, primary, exclusions, metrics, ci, importance, out, save_csv)

    packages = ("pandas", "numpy", "scikit-learn", "scipy", "imbalanced-learn", "sklearn-compat",
                "matplotlib", "threadpoolctl")
    save_json({"dataset_sha256": sha256(dataset), "event_manifest_sha256": SPLIT_SHA256,
               "python": platform.python_version(), "packages": {p: importlib.metadata.version(p) for p in packages},
               "candidate_count": len(candidates) - len(BASELINES), "test_used_for_selection": False,
               "bootstrap_draws": 1500}, out / "run_metadata.json")
    print(metrics.loc[metrics.cohort.eq("primary"),
                      ["author", "estimator", "validation_ap", "ap", "roc_auc", "top_tp", "top_k"]].to_string(index=False))
    print(f"Finished. Results saved to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "latest")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.dataset.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
