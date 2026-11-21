"""COMP309 Group Project 2: Reinaldo's reproducible bicycle recovery analysis.

Run this file in Spyder (comp309) or use the command in README.md.
All outputs stay beside this script. The source CSV and existing files are read only.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without blocking Spyder or a terminal.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 42
OUTPUT = Path(__file__).resolve().parent
NUMERIC = ["OCC_YEAR", "OCC_HOUR", "BIKE_COST", "BIKE_SPEED"]
CATEGORICAL = [
    "OCC_MONTH", "OCC_DOW", "BIKE_TYPE", "BIKE_COLOUR", "LOCATION_TYPE",
    "PREMISES_TYPE", "NEIGHBOURHOOD_158",
]
FEATURES = NUMERIC + CATEGORICAL
FAMILIES = ["Majority Baseline", "Logistic Regression", "Decision Tree", "Random Forest"]
COLORS = ["#777777", "#0072B2", "#D55E00", "#009E73"]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(project):
    """Hash bundled input data and source code; generated outputs are replaceable."""
    paths = list((project / "data").glob("*.csv")) + list(project.glob("*.py"))
    paths += list(project.glob("requirements*.txt"))
    return {str(path.relative_to(project)): sha256(path) for path in sorted(paths)}


def save_figure(fig, name):
    fig.savefig(OUTPUT / "figures" / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def explore(raw):
    """Save full descriptive tables; no exploration values fit the models."""
    dest = OUTPUT / "exploration"
    summary = pd.DataFrame({
        "column": raw.columns,
        "dtype": [str(raw[c].dtype) for c in raw],
        "missing_count": raw.isna().sum().values,
        "missing_percent": (100 * raw.isna().mean()).values,
        "unique_non_missing": raw.nunique().values,
    })
    summary.to_csv(dest / "column_summary.csv", index=False)
    raw.describe().T.to_csv(dest / "numerical_statistics.csv")
    frequencies = []
    for col in raw.select_dtypes(exclude="number"):
        if col not in {"EVENT_UNIQUE_ID", "OCC_DATE", "REPORT_DATE"}:
            counts = raw[col].fillna("<MISSING>").value_counts(dropna=False)
            for value, count in counts.items():
                frequencies.append({"column": col, "value": value, "count": count,
                                    "percent": 100 * count / len(raw)})
    pd.DataFrame(frequencies).to_csv(dest / "categorical_distributions.csv", index=False)
    status = raw["STATUS"].astype(str).str.strip().str.upper()
    status.value_counts(dropna=False).rename_axis("STATUS").to_csv(dest / "status_distribution.csv")
    events = raw.groupby("EVENT_UNIQUE_ID").agg(
        rows=("STATUS", "size"), different_statuses=("STATUS", "nunique"))
    events[events.rows > 1].to_csv(dest / "duplicate_event_ids.csv")
    pd.crosstab(raw["PRIMARY_OFFENCE"], status).to_csv(dest / "offence_leakage_audit.csv")
    pd.crosstab(raw["OCC_YEAR"], status).to_csv(dest / "status_by_occurrence_year.csv")

    rows = []
    for col in raw:
        if col in FEATURES:
            reason = "Use: occurrence details or bicycle/location description assumed known at first theft report."
        elif col in {"STATUS", "PRIMARY_OFFENCE"}:
            reason = "Exclude: target or possible post-outcome classification (FOUND/RECOVERED)."
        elif col in {"OBJECTID", "EVENT_UNIQUE_ID"}:
            reason = "Exclude: identifier; EVENT_UNIQUE_ID is used only for partitioning/auditing."
        elif col.startswith("REPORT_"):
            reason = "Exclude conservatively: reporting timestamps may reflect later record updates."
        elif col in {"BIKE_MAKE", "BIKE_MODEL"}:
            reason = "Exclude: many spelling variants/high cardinality; model has substantial missingness."
        else:
            reason = "Exclude: redundant date/geographic representation or unnecessary complexity."
        rows.append({"column": col, "used": col in FEATURES, "reason": reason})
    pd.DataFrame(rows).to_csv(dest / "feature_decisions.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    counts = status.value_counts().reindex(["STOLEN", "RECOVERED", "UNKNOWN"], fill_value=0)
    bars = ax.bar(["Not recovered", "Recovered", "Unknown (excluded)"], counts,
                  color=[COLORS[1], COLORS[3], COLORS[0]])
    ax.bar_label(bars, labels=[f"{v:,}\n({v / len(raw):.2%})" for v in counts], padding=4)
    ax.set(title="Bicycle theft status in the original dataset", ylabel="Number of bicycle records")
    ax.set_ylim(0, counts.max() * 1.18)
    save_figure(fig, "class_distribution.png")
    missing = summary[summary.missing_count > 0].sort_values("missing_percent")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(missing.column, missing.missing_percent, color=COLORS[1])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(title="Missing values before preprocessing", xlabel="Percentage of all records (%)")
    ax.set_xlim(0, max(missing.missing_percent) * 1.2)
    save_figure(fig, "missing_values.png")
    return summary


def prepare_features(data):
    """Apply fixed data-quality rules; no statistics are learned here."""
    X = data[FEATURES].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Cost cannot be negative. Speeds mean gears; >40 is treated as implausible.
    # Zero gears is kept (single-speed/unknown coding is not documented).
    X.loc[X.BIKE_COST < 0, "BIKE_COST"] = np.nan
    X.loc[(X.BIKE_SPEED < 0) | (X.BIKE_SPEED > 40), "BIKE_SPEED"] = np.nan
    for col in CATEGORICAL:
        values = X[col].astype("string").str.strip().replace("", pd.NA)
        # Object + np.nan works with both pandas 3 and SimpleImputer.
        X[col] = values.astype(object).where(values.notna(), np.nan)
    return X


def split_events(data, y):
    """Stratify groups by any recovered record, keeping individual row labels."""
    if data.EVENT_UNIQUE_ID.isna().any():
        raise ValueError("Missing event IDs need a grouping policy before splitting.")
    event_table = pd.DataFrame({"event": data.EVENT_UNIQUE_ID, "target": y}).groupby("event").agg(
        any_recovered=("target", "max"), rows=("target", "size"),
        distinct_targets=("target", "nunique"))
    train_val, test_ids = train_test_split(
        event_table.index, test_size=0.20, random_state=SEED,
        stratify=event_table.any_recovered)
    train_ids, val_ids = train_test_split(
        train_val, test_size=0.25, random_state=SEED,
        stratify=event_table.loc[train_val, "any_recovered"])
    parts = {"train": train_ids, "validation": val_ids, "test": test_ids}
    assert not set(train_ids) & set(val_ids)
    assert not set(train_ids) & set(test_ids)
    assert not set(val_ids) & set(test_ids)
    indices = {name: np.flatnonzero(data.EVENT_UNIQUE_ID.isin(ids)) for name, ids in parts.items()}
    assignments = pd.DataFrame({"source_row_0_based": data.index,
                                "EVENT_UNIQUE_ID": data.EVENT_UNIQUE_ID,
                                "target": y, "partition": ""})
    stats = []
    for name, idx in indices.items():
        assert set(y.iloc[idx].unique()) == {0, 1}, f"Missing class in {name}"
        assignments.iloc[idx, assignments.columns.get_loc("partition")] = name
        stats.append({"partition": name, "rows": len(idx), "events": len(parts[name]),
                      "not_recovered": int((y.iloc[idx] == 0).sum()),
                      "recovered": int(y.iloc[idx].sum()), "prevalence": float(y.iloc[idx].mean())})
    assert sum(len(i) for i in indices.values()) == len(data)
    assert assignments.groupby("EVENT_UNIQUE_ID").partition.nunique().max() == 1
    assignments.to_csv(OUTPUT / "split_assignments.csv", index=False)
    pd.DataFrame(stats).to_csv(OUTPUT / "split_summary.csv", index=False)
    return indices, stats, event_table


def pipeline(classifier):
    """All learned transformations are fitted on the training partition only."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def candidate_models():
    """Twelve small experiments, plus the majority baseline."""
    yield "Majority Baseline", {"strategy": "most_frequent"}, DummyClassifier(strategy="most_frequent")
    for weight in [None, "balanced"]:
        for c in [0.1, 1.0]:
            params = {"C": c, "class_weight": weight}
            yield "Logistic Regression", params, LogisticRegression(
                **params, solver="liblinear", max_iter=3000, random_state=SEED)
        for depth in [4, 8]:
            params = {"criterion": "entropy", "max_depth": depth,
                      "min_samples_leaf": 30, "class_weight": weight}
            yield "Decision Tree", params, DecisionTreeClassifier(**params, random_state=SEED)
        for depth, leaf in [(8, 10), (None, 5)]:
            params = {"n_estimators": 150, "max_depth": depth,
                      "min_samples_leaf": leaf, "class_weight": weight}
            yield "Random Forest", params, RandomForestClassifier(
                **params, max_features="sqrt", n_jobs=2, random_state=SEED)


def metrics(y, probability, threshold):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, prediction),
        "Precision": precision_score(y, prediction, zero_division=0),
        "Recall": recall_score(y, prediction, zero_division=0),
        "F1": f1_score(y, prediction, zero_division=0),
        "ROC_AUC": roc_auc_score(y, probability),
        "Average_Precision": average_precision_score(y, probability),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def select_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    # For ties choose the highest threshold, reducing the number of alerts.
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])


def slug(name):
    return name.lower().replace(" ", "_")


def evaluate_figures(y, scores, result):
    for _, row in result.iterrows():
        name = row.Model
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        predictions = (scores[name] >= row.Threshold).astype(int)
        for ax, normal in zip(axes, [None, "true"]):
            ConfusionMatrixDisplay.from_predictions(
                y, predictions, labels=[0, 1], display_labels=["Not recovered", "Recovered"],
                normalize=normal, values_format="d" if normal is None else ".3f",
                cmap="Blues", colorbar=False, ax=ax)
            ax.set_title("Record counts" if normal is None else "Fraction of each true class")
        fig.suptitle(f"{name}: final test confusion matrix (threshold {row.Threshold:.4f})")
        fig.tight_layout()
        save_figure(fig, f"confusion_matrix_{slug(name)}.png")

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, color in zip(FAMILIES, COLORS):
        fpr, tpr, _ = roc_curve(y, scores[name])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y, scores[name]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random ranking")
    ax.set(title="ROC curves on the untouched test partition", xlabel="False positive rate",
           ylabel="True positive rate (recovered recall)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=9)
    save_figure(fig, "roc_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for ax in axes:
        for name, color in zip(FAMILIES, COLORS):
            p, r, _ = precision_recall_curve(y, scores[name])
            ax.step(r, p, where="post", color=color, lw=1.7,
                    label=f"{name} (AP {average_precision_score(y, scores[name]):.4f})")
        ax.axhline(y.mean(), color="black", ls="--", label=f"Test prevalence {y.mean():.3%}")
        ax.set(xlabel="Recall for recovered bicycles", ylabel="Precision for recovered bicycles",
               xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_title("Full precision-recall range")
    axes[1].set(title="Low-precision detail (0 to 10%)", ylim=(0, .10))
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Precision-recall curves: final test partition")
    fig.tight_layout()
    save_figure(fig, "precision_recall_curves.png")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    for ax, metric in zip(axes.flat, ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]):
        values = result.set_index("Model").loc[FAMILIES, metric]
        bars = ax.bar(range(4), values, color=COLORS)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
        ax.set_xticks(range(4), ["Baseline", "Logistic", "Tree", "Forest"])
        ax.set_title(metric.replace("_", " "))
        ax.set_ylim(0, min(1.12, max(values.max() * 1.3, .02)))
        if metric == "Average_Precision":
            ax.axhline(y.mean(), color="black", ls="--", lw=1)
    fig.suptitle("Final test model comparison (thresholds selected on validation data)")
    fig.tight_layout()
    save_figure(fig, "model_comparison.png")


def feature_importance(model, name):
    transformer = model.named_steps["preprocessor"]
    names = transformer.get_feature_names_out()
    values = model.named_steps["classifier"].feature_importances_
    importance = pd.DataFrame({"encoded_feature": names, "importance": values})
    importance.sort_values("importance", ascending=False).to_csv(
        OUTPUT / f"feature_importance_{slug(name)}.csv", index=False)
    # Sum one-hot feature importances back to the input columns.
    grouped = []
    for feature in FEATURES:
        prefix = ("numeric__" if feature in NUMERIC else "categorical__") + feature
        mask = [n == prefix or n.startswith(prefix + "_") for n in names]
        grouped.append({"feature": feature, "importance": float(values[mask].sum())})
    grouped = pd.DataFrame(grouped).sort_values("importance")
    grouped.to_csv(OUTPUT / f"feature_importance_grouped_{slug(name)}.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(grouped.feature, grouped.importance, color=COLORS[2 if name == "Decision Tree" else 3])
    ax.set(title=f"{name}: training impurity importance by input feature",
           xlabel="Sum of encoded-feature importance (not causal evidence)")
    save_figure(fig, f"feature_importance_{slug(name)}.png")


def markdown_table(frame, columns):
    header = "| " + " | ".join(columns) + " |\n"
    header += "| " + " | ".join(["---"] * len(columns)) + " |\n"
    lines = []
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(f"{row[c]:.4f}" if isinstance(row[c], (float, np.floating))
                                      else str(row[c]) for c in columns) + " |")
    return header + "\n".join(lines)


def write_report(raw, data, splits, events, results, defaults, selected, recommended, quality):
    best = results.set_index("Model").loc[recommended]
    val = selected[recommended]
    test = next(p for p in splits if p["partition"] == "test")
    split_table = markdown_table(pd.DataFrame(splits), ["partition", "rows", "events", "recovered", "prevalence"])
    comparison = markdown_table(results, ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"])
    fixed = markdown_table(defaults, ["Model", "Precision", "Recall", "F1", "FP", "TP"])
    parameters = "\n".join(f"- **{name}:** `{json.dumps(selected[name]['parameters'])}`; validation AP {selected[name]['validation_ap']:.5f}." for name in FAMILIES)
    report = f"""# Bicycle Theft Recovery Prediction — Reinaldo

## Objective and actual conclusion
Predict whether a stolen bicycle is recorded as RECOVERED (1) or STOLEN / not recovered (0), using information assumed available at the initial theft report. This is a retrospective college experiment. **The models are not established as suitable for deployment.**

The model selected before testing was **{recommended}**, based on validation average precision (AP = {val['validation_ap']:.5f}). Its final test AP is **{best.Average_Precision:.5f}**, compared with test recovery prevalence **{test['prevalence']:.5f}** ({best.AP_Lift:.2f} times prevalence). Its precision is {best.Precision:.2%} and recall is {best.Recall:.2%}. These figures, the false alarms, and the small recovered sample must be considered together. A ranking gain does not mean reliable individual predictions.

## Dataset and exploration
- Original file: `{quality['dataset_name']}`; **{len(raw):,} records and {raw.shape[1]} columns**.
- Original status counts: {int((raw.STATUS == 'STOLEN').sum()):,} STOLEN, {int((raw.STATUS == 'RECOVERED').sum()):,} RECOVERED and {int((raw.STATUS == 'UNKNOWN').sum()):,} UNKNOWN. All {len(raw) - len(data):,} records outside the two binary labels are excluded, leaving **{len(data):,} records** and **{data.target.mean():.3%} recovered**.
- {raw.EVENT_UNIQUE_ID.nunique():,} unique events in the original CSV; {raw.EVENT_UNIQUE_ID.duplicated().sum():,} rows repeat a previous event ID. Binary data contains {len(events):,} events, including {int((events.distinct_targets > 1).sum())} events with both target labels. Repeated event IDs can represent different bicycles; they are retained with their original labels, never split across partitions.
- BIKE_MODEL is {raw.BIKE_MODEL.isna().mean():.2%} missing, BIKE_COLOUR {raw.BIKE_COLOUR.isna().mean():.2%}, BIKE_COST {raw.BIKE_COST.isna().mean():.2%}, and BIKE_SPEED {raw.BIKE_SPEED.isna().mean():.2%}. Full missing values, dtypes, numeric statistics and categorical frequencies are in `exploration/`.
- Fixed cleaning rules turn {quality['negative_cost_count']} negative costs and {quality['invalid_speed_count']} speeds outside 0–40 into missing values. The 40-gear limit is an explicit practical assumption, not verified metadata. Zero speeds and high nonnegative costs are retained. Occurrence years range from {raw.OCC_YEAR.min()} to {raw.OCC_YEAR.max()}; unusual old dates and changing annual recovery rates require caution.
- `PRIMARY_OFFENCE` contains PROPERTY - FOUND and PROPERTY - RECOVERED. It is excluded as potential outcome leakage. `Reinaldo_Exploration.py` was not present; the existing `Reinaldo_LogisticRegression.py` supplied a useful starting pattern for pipelines and event-aware evaluation. Original files are preserved.

## Preprocessing and leakage control
Numeric inputs: {', '.join(NUMERIC)}. Categorical inputs: {', '.join(CATEGORICAL)}. Numeric missing values use the training median and standard scaling. Categorical missing values use a Missing category; one-hot encoding groups levels appearing fewer than 20 times in training. Previously unseen categories are ignored. Every candidate has its own scikit-learn Pipeline fitted only on training data. The deterministic cleaning rules use no fitted statistics.

STATUS, OBJECTID and EVENT_UNIQUE_ID are not inputs. Event ID is used only to group records. PRIMARY_OFFENCE and all REPORT_* fields are conservatively excluded because their timing is not established. Raw dates, redundant geographic codes/coordinates and high-cardinality bike make/model text are omitted. The `exploration/feature_decisions.csv` file explains all 35 columns. Location descriptions and neighbourhood are assumed to describe the theft at initial reporting; public snapshot data cannot prove that they were never revised.

## Shared partitions and selection
Seed {SEED} assigns approximately 60% / 20% / 20% of **events** to training, validation and testing. Event stratification uses whether an event contains any recovered bicycle; each bicycle keeps its own target. Row percentages can therefore differ slightly. Each part contains both classes, and assertions verify zero event overlap.

{split_table}

Thirteen experiments (one baseline and twelve candidates) compare two small settings per algorithm with and without class weighting. Hyperparameters and the overall recommended family are selected by **validation AP**, with validation ROC-AUC as a tie-breaker. Each selected learned model's threshold maximizes **validation F1** (higher threshold breaks ties); the majority baseline stays at 0.5. All choices are written to `selection_frozen.json` before any test predictions. Models remain fitted on the original training partition so that the validated score scales and thresholds do not change. The final test is evaluated once per selected family; no test data are used to tune or refit.

## Class imbalance and algorithms
The majority baseline predicts not recovered for everyone. Logistic Regression models a linear decision score, the entropy Decision Tree uses information gain, and Random Forest averages 150 trees. Weighted candidates use `class_weight=\"balanced\"`, calculated from training labels only. Unweighted candidates are retained as controls; validation AP decides which strategy survives. Class weighting raises the training penalty for missed recoveries without duplicating records. Random oversampling and SMOTE are not needed for this comparison. Synthetic interpolation of one-hot categories would also need extra care. **Training, validation and test records are never resampled.**

Selected settings:
{parameters}

## Final untouched-test results
All metrics below are measured by the executable analysis. Precision, recall and F1 refer to RECOVERED. AP is scikit-learn's non-interpolated average precision, not trapezoidal PR area. ROC-AUC and AP use continuous scores and are independent of the classification threshold.

{comparison}

At the standard threshold 0.5:

{fixed}

Accuracy is misleading: always predicting not recovered obtains **{1 - test['prevalence']:.2%} accuracy** while finding zero recovered bicycles. A no-skill constant score has ROC-AUC 0.5 and AP equal to the test recovery prevalence ({test['prevalence']:.3%}). Models should be assessed using AP, precision, recall, F1 and the confusion matrices, alongside the cost of false alarms.

For the validation-selected {recommended}, the final confusion matrix has **TN={int(best.TN):,}, FP={int(best.FP):,}, FN={int(best.FN):,}, TP={int(best.TP):,}**. This means {int(best.TP)} of {test['recovered']} recorded recoveries were found, with {int(best.FP):,} false recovered predictions. Threshold tuning is exploratory and can overfit a small validation sample.

## Recommendation, limitations and future work
Use **{recommended} as the candidate for further research**, because it had the best validation AP among the tested families. Do not choose a different model after inspecting test results. If another model has a better test metric, that is a held-out observation, not a new selection step. The previous supplied Logistic Regression score used different partitions/features, so this is not a controlled improvement claim over that run.

Only {test['recovered']} recovered bicycles are in the test set, and bicycles within events are correlated. There is one fixed split, no uncertainty interval or repeated group cross-validation, and a small search; results may vary on another split. STOLEN is a snapshot label, not proof a bicycle will never be recovered. Different follow-up durations, recent cases with incomplete follow-up, UNKNOWN exclusions, reporting practices, historical drift, and possible feature revisions limit validity. The dataset does not measure causal effects or prove fair performance across locations. Impurity importances favor features with many possible splits and are descriptive, not causal evidence.

Next steps are time-ordered testing with event separation and a fixed recovery follow-up window, repeated group-aware validation, external validation, better quality-controlled initial-report features, calibration on separate data, and thresholds chosen against a stated operational cost/capacity. Current evidence does not establish an acceptable precision/recall trade-off or real-world reliability. No deployment model is serialized; the code, frozen settings and predictions allow reproduction without presenting this experiment as production ready.

## Figures and audit files
`figures/` contains class distribution, missing values, one count/normalized confusion-matrix figure per family, combined ROC and precision-recall curves, six-metric comparison bars, and grouped tree/forest importance plots. Full classification reports are in `classification_reports/`. `model_comparison.csv`, `default_threshold_comparison.csv`, `validation_candidates.csv`, `split_assignments.csv`, `test_predictions.csv` and `run_metadata.json` preserve the results and decisions. Original source-file hashes are verified after execution.

## Short presentation script
“My contribution was an independent, reproducible comparison of bicycle recovery models. I inspected {len(raw):,} records and excluded {len(raw) - len(data):,} unknown outcomes. Only about one percent of bicycles were recorded as recovered, so accuracy alone was misleading. I kept each police event in one partition and fitted preprocessing on training data only. I compared a majority baseline, Logistic Regression, an entropy Decision Tree and Random Forest, including unweighted and class-weighted settings. I selected settings using validation average precision and thresholds using validation F1. The chosen {recommended} achieved test AP {best.Average_Precision:.4f}, precision {best.Precision:.2%}, and recall {best.Recall:.2%}. I will show the precision-recall curve and confusion matrix to explain the false alarms and missed recoveries. These results support further investigation, not deployment.”
"""
    (OUTPUT / "Reinaldo_Model_Report.md").write_text(report, encoding="utf-8")


def main(dataset=None):
    start = time.perf_counter()
    for name in ["figures", "exploration", "classification_reports"]:
        (OUTPUT / name).mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    project = OUTPUT
    original_hashes = source_manifest(project)
    if dataset is None:
        files = sorted((project / "data").glob("Bicycle_Thefts_Open_Data*.csv"))
        if len(files) != 1:
            raise FileNotFoundError("Expected exactly one source CSV; use --dataset with its path.")
        dataset = files[0]
    dataset = Path(dataset).resolve()
    print("Python version:", platform.python_version(), flush=True)
    print("Dataset:", dataset.name, flush=True)
    raw = pd.read_csv(dataset, low_memory=False)
    required = set(FEATURES + ["STATUS", "EVENT_UNIQUE_ID", "PRIMARY_OFFENCE", "BIKE_MODEL"])
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(raw.columns))}")
    explore(raw)
    status = raw.STATUS.astype(str).str.strip().str.upper()
    data = raw.loc[status.isin(["STOLEN", "RECOVERED"])].copy()
    data["target"] = (status.loc[data.index] == "RECOVERED").astype(int)
    X, y = prepare_features(data), data.target
    indices, split_stats, events = split_events(data, y)
    train, val_idx, test_idx = (indices[n] for n in ["train", "validation", "test"])
    print("Shared partitions:", json.dumps(split_stats), flush=True)
    candidates, selected = [], {}
    for number, (name, params, estimator) in enumerate(candidate_models(), 1):
        print(f"Candidate {number:02d}: {name} {params}", flush=True)
        fit_start = time.perf_counter()
        model = pipeline(estimator)
        model.fit(X.iloc[train], y.iloc[train])
        probabilities = model.predict_proba(X.iloc[val_idx])[:, 1]
        measured = metrics(y.iloc[val_idx], probabilities, 0.5)
        candidates.append({"Candidate": number, "Model": name, "Parameters": json.dumps(params),
                           "Fit_Seconds": time.perf_counter() - fit_start, **measured})
        rank = (measured["Average_Precision"], measured["ROC_AUC"])
        if name not in selected or rank > selected[name]["rank"]:
            threshold = 0.5 if name == "Majority Baseline" else select_threshold(y.iloc[val_idx], probabilities)
            selected[name] = {"model": model, "rank": rank, "candidate": number,
                              "parameters": params, "threshold": threshold,
                              "validation_ap": measured["Average_Precision"],
                              "validation_metrics_tuned": metrics(y.iloc[val_idx], probabilities, threshold)}
    pd.DataFrame(candidates).to_csv(OUTPUT / "validation_candidates.csv", index=False)
    recommended = max(FAMILIES, key=lambda name: selected[name]["rank"])
    frozen = {name: {k: v for k, v in record.items() if k not in {"model", "rank"}}
              for name, record in selected.items()}
    save_json(OUTPUT / "selection_frozen.json", {"recommended": recommended, "models": frozen,
              "selection": "validation AP then ROC-AUC; threshold by validation F1", "seed": SEED})
    # All test predictions happen below this line, after settings are frozen.
    print("Selection frozen. Recommended research candidate:", recommended, flush=True)
    scores, rows, default_rows = {}, [], []
    predictions = pd.DataFrame({"source_row_0_based": data.index[test_idx],
                                "EVENT_UNIQUE_ID": data.EVENT_UNIQUE_ID.iloc[test_idx].values,
                                "actual": y.iloc[test_idx].values})
    for name in FAMILIES:
        record = selected[name]
        scores[name] = record["model"].predict_proba(X.iloc[test_idx])[:, 1]
        measured = metrics(y.iloc[test_idx], scores[name], record["threshold"])
        rows.append({"Model": name, "Threshold": record["threshold"], **measured,
                     "Test_Prevalence": y.iloc[test_idx].mean(),
                     "AP_Lift": measured["Average_Precision"] / y.iloc[test_idx].mean(),
                     "Validation_AP": record["validation_ap"], "Parameters": json.dumps(record["parameters"]),
                     "Selected_on_validation": name == recommended})
        default_rows.append({"Model": name, "Threshold": 0.5, **metrics(y.iloc[test_idx], scores[name], 0.5)})
        labels = (scores[name] >= record["threshold"]).astype(int)
        predictions[slug(name) + "_score"] = scores[name]
        predictions[slug(name) + "_prediction"] = labels
        report = classification_report(y.iloc[test_idx], labels, labels=[0, 1],
                                       target_names=["Not Recovered", "Recovered"], zero_division=0)
        (OUTPUT / "classification_reports" / f"{slug(name)}.txt").write_text(report, encoding="utf-8")
        save_json(OUTPUT / "classification_reports" / f"{slug(name)}.json",
                  classification_report(y.iloc[test_idx], labels, labels=[0, 1],
                                        target_names=["Not Recovered", "Recovered"],
                                        output_dict=True, zero_division=0))
        if name in {"Decision Tree", "Random Forest"}:
            feature_importance(record["model"], name)
    results, defaults = pd.DataFrame(rows), pd.DataFrame(default_rows)
    results.to_csv(OUTPUT / "model_comparison.csv", index=False)
    defaults.to_csv(OUTPUT / "default_threshold_comparison.csv", index=False)
    predictions.to_csv(OUTPUT / "test_predictions.csv", index=False)
    evaluate_figures(y.iloc[test_idx], scores, results)
    quality = {"dataset_name": dataset.name,
               "negative_cost_count": int((raw.BIKE_COST < 0).sum()),
               "invalid_speed_count": int(((raw.BIKE_SPEED < 0) | (raw.BIKE_SPEED > 40)).sum())}
    write_report(raw, data, split_stats, events, results, defaults, frozen, recommended, quality)
    final_hashes = source_manifest(project)
    assert original_hashes == final_hashes, "An original project file changed during this run."
    save_json(OUTPUT / "source_integrity.json", {"original_files_unchanged": True,
              "before": original_hashes, "after": final_hashes, "dataset_sha256": sha256(dataset)})
    save_json(OUTPUT / "run_metadata.json", {
        "completed_at_local": datetime.now().astimezone().isoformat(),
        "python_version": platform.python_version(),
        "versions": {"pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "dataset": "data/" + dataset.name, "dataset_sha256": sha256(dataset),
        "source_shape": list(raw.shape), "excluded_rows": len(raw) - len(data),
        "candidate_count": len(candidates), "seed": SEED, "features": FEATURES,
        "recommended": recommended, "quality": quality,
        "elapsed_seconds": time.perf_counter() - start,
        "event_overlap": 0, "resampled_rows": 0, "test_used_for_selection": False,
        "deployment_ready": False, "serialized_model": None,
    })
    print(results.drop(columns="Parameters").to_string(index=False), flush=True)
    print(f"Completed in {time.perf_counter() - start:.1f} seconds. All outputs are beside this script.", flush=True)
    print("Source integrity verified: bundled input data and source code unchanged.", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Optional path to the original bicycle CSV")
    arguments = parser.parse_args()
    # Keep a readable log when running from either Spyder or a terminal.
    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for stream in self.streams:
                stream.write(text)
                stream.flush()
            return len(text)

        def flush(self):
            for stream in self.streams:
                stream.flush()

    with (OUTPUT / "execution_log.txt").open("w", encoding="utf-8") as log:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log)
        try:
            main(arguments.dataset)
        finally:
            sys.stdout = original_stdout
