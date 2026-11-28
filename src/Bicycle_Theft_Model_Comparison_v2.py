# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
FINAL MODEL COMPARISON (step 4 of the version-2 analysis)

Data: the version-2 cleaning (victim theft reports only, brands and colours merged, no
"cost missing" flag). Same grouped train / test split as version 1, minus the 65
police-initiated test records that the stricter cleaning removed.

Method (same as version 1, so the comparison is fair):
    * tuning: grid search with grouped 5-fold cross-validation on the TRAINING bikes,
      scored by average precision (focuses on the rare recovered class)
    * decision threshold: best F1 on out-of-fold predictions (training bikes only)
    * the TEST bikes are used once, at the end
Extra checks:
    * 95% bootstrap confidence interval for every test ROC-AUC, and a paired bootstrap
      test of the difference between the two best models
    * UNKNOWN sensitivity: retrain the best model with the unknown-outcome thefts counted
      as "not recovered"
    * cost-missing leakage proof: add the blank-cost flag back and see how the score moves

Outputs: figures/v2/v2_14, v2_15; data/model_comparison_v2.csv; data/model_comparison_v2.json;
         backend/model/model_v2.pkl (CANDIDATE model - the web app keeps backend/model/model.pkl until approved).
"""
import datetime
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore", category=UserWarning)
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
sys.path.insert(0, os.path.join(FOLDER, "src"))
import bike_features as bf          # noqa: E402
import bike_cleaning_v2 as cv2      # noqa: E402

DATA_DIR = os.path.join(FOLDER, "data")
FIG_DIR = os.path.join(FOLDER, "figures", "v2")
API_DIR = os.path.join(FOLDER, "backend", "model")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
RANDOM_STATE = 42
RNG = np.random.default_rng(RANDOM_STATE)
out = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


# %% 1. Data: rebuild the version-2 rows from the raw file (needed for the two sensitivity checks)
csv = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv") and "bicycle" in f.lower()][0]
raw = pd.read_csv(os.path.join(FOLDER, "data", csv), low_memory=False)
raw.columns = raw.columns.str.strip().str.upper()
raw = raw[raw["OCC_YEAR"] >= 2014].copy()
raw["STATUS"] = raw["STATUS"].astype(str).str.strip().str.upper()
victim = raw["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")
test_ids = set(pd.read_csv(os.path.join(DATA_DIR, "test_event_ids.csv"))["EVENT_UNIQUE_ID"])
make_map = cv2.load_make_map(os.path.join(DATA_DIR, "v2_make_map.csv"))

rows = raw[victim & (raw["STATUS"] != "UNKNOWN")].copy()
unknown_rows = raw[victim & (raw["STATUS"] == "UNKNOWN") & ~raw["EVENT_UNIQUE_ID"].isin(test_ids)].copy()
X_all = cv2.clean_features_v2(rows, make_map)
y_all = (rows["STATUS"] == "RECOVERED").astype(int).to_numpy()
is_test = rows["EVENT_UNIQUE_ID"].isin(test_ids).to_numpy()
cost_blank = pd.to_numeric(rows["BIKE_COST"], errors="coerce").isna().astype(int).to_numpy()
groups_all = rows["EVENT_UNIQUE_ID"].to_numpy()
assert len(rows) == len(pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), usecols=["RECOVERED"])), \
    "rows differ from data/clean_v2.csv"

CAT = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "OCC_MONTH", "OCC_DOW"]
NUM = ["LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH", "OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_YEAR",
       "LOG_REPORT_DELAY", "MULTI_COLOUR", "HOUR_IS_DEFAULT"]
SEL_CAT, SEL_NUM = ["BIKE_MAKE", "OCC_MONTH"], ["LOG_BIKE_COST", "OCC_YEAR", "LOG_REPORT_DELAY"]  # backward selection
X_train, X_test = X_all[~is_test], X_all[is_test]
y_train, y_test = y_all[~is_test], y_all[is_test]
g_train = groups_all[~is_test]
print(f"Train {len(y_train):,} ({y_train.sum()} recovered) | Test {len(y_test):,} ({y_test.sum()} recovered)")
out["data"] = {"train": int(len(y_train)), "train_recovered": int(y_train.sum()),
               "test": int(len(y_test)), "test_recovered": int(y_test.sum()), "features": CAT + NUM}

cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train, g_train))


def make_pipe(model, cat=CAT, num=NUM):
    return ImbPipeline([("prep", bf.build_preprocessor(cat, num)), ("resample", "passthrough"), ("model", model)])


UNDER = RandomUnderSampler(random_state=RANDOM_STATE)
searches = {
    "Logistic Regression": (make_pipe(LogisticRegression(max_iter=4000)),
                            {"resample": ["passthrough", UNDER], "model__class_weight": [None, "balanced"],
                             "model__C": [0.01, 0.1, 1.0]}),
    "Logistic Regression (selected)": (make_pipe(LogisticRegression(max_iter=4000), SEL_CAT, SEL_NUM),
                                       {"resample": ["passthrough", UNDER], "model__class_weight": [None, "balanced"],
                                        "model__C": [0.01, 0.1, 1.0]}),
    "Decision Tree": (make_pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
                      {"resample": ["passthrough", UNDER], "model__class_weight": [None, "balanced"],
                       "model__criterion": ["gini", "entropy"], "model__max_depth": [3, 5, 8],
                       "model__min_samples_leaf": [20, 50]}),
    "Random Forest": (make_pipe(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
                      {"resample": ["passthrough", UNDER], "model__class_weight": [None, "balanced_subsample"],
                       "model__max_depth": [None, 12], "model__min_samples_leaf": [5, 20, 50]}),
}


# %% 2. Tune every model with grouped cross-validation (training bikes only)
best, cv_rows = {}, []
for name, (pipe, grid) in searches.items():
    print(f"\nTuning {name} ...")
    gs = GridSearchCV(pipe, grid, cv=cv, scoring={"ap": "average_precision", "roc_auc": "roc_auc"}, refit="ap",
                      n_jobs=1 if name == "Random Forest" else -1)
    gs.fit(X_train, y_train)
    best[name] = gs.best_estimator_
    i = gs.best_index_
    settings = {k.replace("model__", ""): (type(v).__name__ if not isinstance(v, (str, int, float, type(None))) else v)
                for k, v in gs.best_params_.items()}
    cv_rows.append({"model": name, "cv_ap": float(gs.cv_results_["mean_test_ap"][i]),
                    "cv_roc_auc": float(gs.cv_results_["mean_test_roc_auc"][i]),
                    "cv_roc_auc_std": float(gs.cv_results_["std_test_roc_auc"][i]), "settings": settings})
    print(f"  CV AP {cv_rows[-1]['cv_ap']:.4f}  CV ROC-AUC {cv_rows[-1]['cv_roc_auc']:.4f}  {settings}")
out["cv"] = cv_rows


# %% 3. Thresholds from out-of-fold predictions (best F1), still training bikes only
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    k = int(np.nanargmax(f1[:-1]))
    return float(th[k])


thresholds = {}
for name, model in best.items():
    oof = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds[name] = best_f1_threshold(y_train, oof)
best["Baseline (always 'not recovered')"] = DummyClassifier(strategy="prior").fit(X_train, y_train)
thresholds["Baseline (always 'not recovered')"] = 0.5


# %% 4. Evaluate once on the test bikes
def boot_auc(y, p, n=2000):
    idx = RNG.integers(0, len(y), size=(n, len(y)))
    vals = [roc_auc_score(y[i], p[i]) for i in idx if y[i].sum() > 0]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


probas, rows_out = {}, []
for name, model in best.items():
    p = model.predict_proba(X_test)[:, 1]
    probas[name] = p
    pred = (p >= thresholds[name]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    order = np.argsort(-p)
    top10 = int(y_test[order[: int(round(len(y_test) * 0.10))]].sum())
    lo, hi = boot_auc(y_test, p) if name.startswith(("Logistic", "Decision", "Random")) else (0.5, 0.5)
    rows_out.append({"model": name, "threshold": thresholds[name], "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred, zero_division=0), "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred, zero_division=0), "roc_auc": roc_auc_score(y_test, p),
                     "roc_lo": lo, "roc_hi": hi, "average_precision": average_precision_score(y_test, p),
                     "top10_found": top10, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
res = pd.DataFrame(rows_out)
display(res.drop(columns=["TN", "FP", "FN", "TP"]).round(4))
res.to_csv(os.path.join(DATA_DIR, "model_comparison_v2.csv"), index=False)
out["test"] = res.to_dict("records")

# The final model is chosen by CROSS-VALIDATION (average precision), not by the test score,
# so the test set never influences the choice.
BEST = max(cv_rows, key=lambda r: r["cv_ap"])["model"]
print(f"\nChosen by cross-validated average precision: {BEST}")
ranked = res[res["model"] != "Baseline (always 'not recovered')"].sort_values("roc_auc", ascending=False)["model"].tolist()
a, b = ranked[0], ranked[1]
idx = RNG.integers(0, len(y_test), size=(2000, len(y_test)))
diffs = [roc_auc_score(y_test[i], probas[a][i]) - roc_auc_score(y_test[i], probas[b][i]) for i in idx if y_test[i].sum() > 0]
diff_lo, diff_hi = np.percentile(diffs, [2.5, 97.5])
out["best"] = BEST
out["paired"] = {"a": a, "b": b, "diff": float(np.mean(diffs)), "lo": float(diff_lo), "hi": float(diff_hi),
                 "significant": bool(diff_lo > 0 or diff_hi < 0)}
print(f"Test ROC-AUC difference {a} - {b}: {np.mean(diffs):+.3f} (95% CI {diff_lo:+.3f} to {diff_hi:+.3f}) "
      f"-> {'a real difference' if out['paired']['significant'] else 'could be chance'}")


# %% 5. Sensitivity 1: UNKNOWN outcome counted as "not recovered"
X_unk = cv2.clean_features_v2(unknown_rows, make_map)
m_unk = clone(best[BEST]).fit(pd.concat([X_train, X_unk]), np.r_[y_train, np.zeros(len(X_unk), dtype=int)])
p_unk = m_unk.predict_proba(X_test)[:, 1]
out["unknown_sensitivity"] = {"added_rows": int(len(X_unk)), "roc_auc": float(roc_auc_score(y_test, p_unk)),
                              "ap": float(average_precision_score(y_test, p_unk)),
                              "baseline_roc_auc": float(res.set_index("model").loc[BEST, "roc_auc"])}
print(f"\nUNKNOWN as 'not recovered' (+{len(X_unk)} training rows): test ROC-AUC "
      f"{out['unknown_sensitivity']['roc_auc']:.3f} vs {out['unknown_sensitivity']['baseline_roc_auc']:.3f}")


# %% 6. Sensitivity 2: put the blank-cost flag back (leakage proof)
Xf_train = X_train.assign(COST_BLANK=cost_blank[~is_test])
Xf_test = X_test.assign(COST_BLANK=cost_blank[is_test])
flag_pipe = clone(best[BEST])
flag_pipe.steps[0] = ("prep", bf.build_preprocessor(CAT if BEST != "Logistic Regression (selected)" else SEL_CAT,
                                                   (NUM if BEST != "Logistic Regression (selected)" else SEL_NUM) + ["COST_BLANK"]))
flag_pipe.fit(Xf_train, y_train)
p_flag = flag_pipe.predict_proba(Xf_test)[:, 1]
out["cost_flag"] = {"roc_auc_with_flag": float(roc_auc_score(y_test, p_flag)),
                    "ap_with_flag": float(average_precision_score(y_test, p_flag)),
                    "roc_auc_without": float(res.set_index("model").loc[BEST, "roc_auc"]),
                    "test_blank_recovery_pct": float(y_test[cost_blank[is_test] == 1].mean() * 100),
                    "test_given_recovery_pct": float(y_test[cost_blank[is_test] == 0].mean() * 100)}
print(f"With the blank-cost flag: test ROC-AUC {out['cost_flag']['roc_auc_with_flag']:.3f} "
      f"(without {out['cost_flag']['roc_auc_without']:.3f}) - the jump is what the flag would 'cheat' in")


# %% 7. Figures
fig, ax = plt.subplots(figsize=(7.5, 6.5))
for name, colour in zip(ranked, ["#27ae60", "#2c6fbb", "#e67e22", "#8e44ad"]):
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    ax.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, probas[name]):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="random guessing")
ax.set_xlabel("false alarm rate")
ax.set_ylabel("recovered bikes found")
ax.set_title(f"ROC curves on the {len(y_test):,} test bikes (version-2 data)")
ax.legend(loc="lower right", fontsize=9)
save("v2_14_roc_curves")

r = res[res["model"] != "Baseline (always 'not recovered')"].set_index("model").loc[ranked]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(r.index[::-1], r["roc_auc"][::-1], xerr=[(r["roc_auc"] - r["roc_lo"])[::-1], (r["roc_hi"] - r["roc_auc"])[::-1]],
        color="#2c6fbb", capsize=4)
ax.axvline(0.5, color="red", ls="--")
ax.set_xlim(0.4, 0.8)
ax.set_xlabel("test ROC-AUC with 95% bootstrap interval")
ax.set_title("Model comparison on the test bikes")
save("v2_15_model_comparison")


# %% 8. Save the CANDIDATE model (the web app keeps using backend/model/model.pkl until this is approved)
bundle = {"model_name": BEST, "pipeline": best[BEST], "threshold": thresholds[BEST],
          "features": (SEL_CAT + SEL_NUM) if BEST == "Logistic Regression (selected)" else CAT + NUM,
          "categorical": SEL_CAT if BEST == "Logistic Regression (selected)" else CAT,
          "numeric": SEL_NUM if BEST == "Logistic Regression (selected)" else NUM,
          "cleaning": "v2", "make_map": make_map.to_dict("list"),
          "test_scores": {k: float(res.set_index("model").loc[BEST, k]) for k in
                          ["precision", "recall", "f1", "roc_auc", "average_precision"]},
          "trained_on": datetime.date.today().isoformat(), "sklearn_version": sklearn.__version__}
with open(os.path.join(API_DIR, "model_v2.pkl"), "wb") as f:
    pickle.dump(bundle, f)
with open(os.path.join(DATA_DIR, "model_comparison_v2.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"\nSaved the candidate model ({BEST}) to backend/model/model_v2.pkl, results to data/model_comparison_v2.*")
