# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
CHECKPOINT 2: FEATURE SELECTION AND BALANCING TESTS (whole group)

HOW TO RUN: run Bicycle_Theft_Data_Prep.py first, then press F5 here (takes about 3-5 minutes).

WHY THIS FILE EXISTS
    The data prep CHOSE 14 features and SMOTE. This file PROVES those choices with experiments:
      Test 1 - Feature combinations: does the model get better or worse when we remove a group
               of features (report delay, location, bike details, time)? (report: "results of
               different combinations")
      Test 2 - Balancing methods: no balancing vs class weights vs random under-sampling vs
               random over-sampling vs SMOTE. Which one finds recovered bikes best?

WHAT WE FOUND (see the printed results and charts m03 / m04)
    * Every feature group helps the Random Forest; bike details matter most. Keeping all 14 is best,
      and keeping only the top 7 mutual-information features is worse.
    * Without balancing the models find 0% of recovered bikes, so balancing is essential.
    * SMOTE, class weights and random over-sampling score almost the same; under-sampling is worst.
      We keep SMOTE because it actually balances the dataset, as the project requires.

HOW WE TEST FAIRLY
    * Only the TRAINING set is used, with 3-fold cross-validation. The test set stays hidden
      for the final model scores, so choosing features here doesn't "peek" at it.
    * Two models: Logistic Regression (required, fast) and Random Forest (our best model).
    * Balancing is done INSIDE each fold, so the checking fold only has real rows.
    * Main score: ROC-AUC (0.5 = random guess, 1.0 = perfect). We also show recall
      (how many recovered bikes are found) and precision (how many alarms are right).
"""

# %% 0. Setup
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score
from sklearn.feature_selection import mutual_info_classif
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn import FunctionSampler

from model_utils import (load_prepared, make_preprocessor, smote_balance_after, display,
                         FIG_DIR, RESULT_DIR, RANDOM_STATE)

P = load_prepared()
X_train, y_train = P["X_train"], P["y_train"]
NUMERIC, SKEWED, CATEGORICAL = P["NUMERIC"], P["SKEWED"], P["CATEGORICAL"]
CV = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)
# zero_division=0: if a model never predicts "recovered", precision counts as 0 (instead of a warning)
SCORING = {"roc_auc": "roc_auc", "recall": "recall", "precision": make_scorer(precision_score, zero_division=0)}

# The two test models, with the best settings found in the student files
MODELS = {
    "Logistic Regression": lambda **kw: LogisticRegression(C=0.01, max_iter=2000, **kw),
    "Random Forest": lambda **kw: RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=20,
                                                         random_state=RANDOM_STATE, n_jobs=-1, **kw),
}


def run_cv(features, model, sampler="smote"):
    """Cross-validate one combination of features + balancing method + model on the training set."""
    num = [f for f in NUMERIC if f in features]
    skew = [f for f in SKEWED if f in features]
    cat = [f for f in CATEGORICAL if f in features]
    steps = [("prep", make_preprocessor(num, skew, cat))]
    if sampler == "smote":
        steps.append(("balance", FunctionSampler(func=smote_balance_after, validate=False,
                                                 kw_args={"n_numeric": len(num) + len(skew)})))
    elif sampler == "under":
        steps.append(("balance", RandomUnderSampler(random_state=RANDOM_STATE)))
    elif sampler == "over":
        steps.append(("balance", RandomOverSampler(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    cv = cross_validate(ImbPipeline(steps), X_train[features], y_train, cv=CV, scoring=SCORING, n_jobs=1)
    out = {k: cv[f"test_{k}"].mean() for k in SCORING}
    out["roc_auc_std"] = cv["test_roc_auc"].std()     # how much the score moves between folds
    return out


# %% 1. TEST 1 - Feature combinations
# =============================================================================
# TEST 1 - FEATURE COMBINATIONS
# QUESTION: Do all 14 features help, or would fewer features work as well?
# We remove one GROUP of features at a time. If the score DROPS, that group is useful.
# We also try only the top 7 features from the mutual information ranking.
# =============================================================================
ALL = NUMERIC + SKEWED + CATEGORICAL

# Top 7 features by mutual information (same method as the data prep, on the training set)
mi_X = X_train.copy()
for c in NUMERIC + SKEWED:
    mi_X[c] = mi_X[c].fillna(mi_X[c].median())
for c in CATEGORICAL:
    mi_X[c] = mi_X[c].fillna("MISSING").astype("category").cat.codes
mi = pd.Series(mutual_info_classif(mi_X[ALL], y_train, discrete_features=[c in CATEGORICAL for c in ALL],
                                   random_state=RANDOM_STATE), index=ALL).sort_values(ascending=False)
TOP7 = list(mi.index[:7])

feature_sets = {
    "All 14 features (our choice)": ALL,
    "Without report delay": [f for f in ALL if f != "REPORT_DELAY_DAYS"],
    "Without location (lat/long, division)": [f for f in ALL if f not in ("LAT_WGS84", "LONG_WGS84", "DIVISION")],
    "Without bike details (make, colour, type, cost, speed)":
        [f for f in ALL if f not in ("BIKE_MAKE", "BIKE_COLOUR", "BIKE_TYPE", "BIKE_COST", "BIKE_SPEED")],
    "Without time (year, month, weekday, hour)":
        [f for f in ALL if f not in ("OCC_YEAR", "OCC_MONTH", "OCC_DOW", "OCC_HOUR")],
    "Without premises type": [f for f in ALL if f != "PREMISES_TYPE"],
    f"Only top 7 by mutual information": TOP7,
}
print("Top 7 by mutual information:", TOP7)

rows = []
t = time.time()
for set_name, feats in feature_sets.items():
    for model_name, make in MODELS.items():
        r = run_cv(feats, make(), "smote")
        rows.append({"feature set": set_name, "n_features": len(feats), "model": model_name, **r})
        print(f"  {set_name:55s} {model_name:20s} ROC-AUC {r['roc_auc']:.4f}")
print(f"Test 1 done in {time.time() - t:.0f}s")

fs = pd.DataFrame(rows)
fs_auc = fs.pivot(index="feature set", columns="model", values="roc_auc").reindex(feature_sets.keys())
fs_auc["n_features"] = [len(v) for v in feature_sets.values()]
baseline = fs_auc.loc["All 14 features (our choice)", list(MODELS)]
for m in MODELS:
    fs_auc[f"change vs all ({m})"] = fs_auc[m] - baseline[m]
display(fs_auc.round(4))

fig, ax = plt.subplots(figsize=(11, 5.5))
y = np.arange(len(fs_auc))
for i, (m, colour) in enumerate(zip(MODELS, ["#2980b9", "#27ae60"])):
    ax.barh(y + (i - 0.5) * 0.38, fs_auc[m], height=0.36, color=colour, label=m)
    for yy, v in zip(y, fs_auc[m]):
        ax.text(v + 0.002, yy + (i - 0.5) * 0.38, f"{v:.3f}", va="center", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(fs_auc.index); ax.invert_yaxis()
lo = fs_auc[list(MODELS)].min().min()
ax.set_xlim(max(0.5, lo - 0.05), fs_auc[list(MODELS)].max().max() + 0.03)
ax.set_xlabel("Cross-validation ROC-AUC (training set, 3 folds)")
ax.set_title("Test 1 - Feature combinations: which groups of features matter?", fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m03_feature_combinations.png"), bbox_inches="tight"); plt.show()

biggest = fs_auc.drop(index="All 14 features (our choice)")[f"change vs all (Random Forest)"].idxmin()
print(f"Removing '{biggest}' hurts the Random Forest the most "
      f"({fs_auc.loc[biggest, 'change vs all (Random Forest)']:+.4f} ROC-AUC).")


# %% 2. TEST 2 - Balancing methods
# =============================================================================
# TEST 2 - BALANCING METHODS
# QUESTION: Which way of handling the 1% recovered rate works best?
#   No balancing          - train on the real 1% data
#   Class weights         - no new rows; the model counts each recovered bike ~99x more
#   Random under-sampling - throw away stolen bikes until both classes are equal (~640 rows left)
#   Random over-sampling  - copy recovered bikes until both classes are equal
#   SMOTE (ours)          - create new blended recovered bikes (category columns rounded to 0/1)
# =============================================================================
methods = {"No balancing": (None, False), "Class weights": (None, True),
           "Random under-sampling": ("under", False), "Random over-sampling": ("over", False),
           "SMOTE (our choice)": ("smote", False)}
rows = []
t = time.time()
for method, (sampler, weighted) in methods.items():
    for model_name, make in MODELS.items():
        model = make(class_weight="balanced") if weighted else make()
        r = run_cv(ALL, model, sampler)
        rows.append({"method": method, "model": model_name, **r})
        print(f"  {method:25s} {model_name:20s} ROC-AUC {r['roc_auc']:.4f}  recall {r['recall']:.3f}")
print(f"Test 2 done in {time.time() - t:.0f}s")

bal = pd.DataFrame(rows)
display(bal.pivot(index="method", columns="model", values=["roc_auc", "roc_auc_std", "recall", "precision"])
        .reindex(methods.keys()).round(4))

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, metric, title in zip(axes, ["roc_auc", "recall"],
                             ["ROC-AUC (ranking quality)", "Recall (share of recovered bikes found)"]):
    piv = bal.pivot(index="method", columns="model", values=metric).reindex(methods.keys())
    y = np.arange(len(piv))
    for i, (m, colour) in enumerate(zip(MODELS, ["#2980b9", "#27ae60"])):
        ax.barh(y + (i - 0.5) * 0.38, piv[m], height=0.36, color=colour, label=m)
        for yy, v in zip(y, piv[m]):
            ax.text(v + 0.005, yy + (i - 0.5) * 0.38, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(piv.index)
    ax.set_title(title, fontweight="bold"); ax.set_xlim(0, 1)
axes[0].invert_yaxis()          # only once: the two charts share the same y axis
axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.08), ncol=2, frameon=False)
plt.suptitle("Test 2 - Balancing methods (cross-validation on the training set)", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m04_balancing_methods.png"), bbox_inches="tight"); plt.show()

nb = bal[(bal["method"] == "No balancing")].set_index("model")["recall"]
print("Without balancing, recall is " + ", ".join(f"{m} {v:.1%}" for m, v in nb.items())
      + " -> the models almost never predict 'recovered'. Balancing is required.")

# What did we learn? (calculated from the numbers above)
rf = bal[bal["model"] == "Random Forest"].set_index("method")
best_method = rf["roc_auc"].idxmax()
gap = rf.loc[best_method, "roc_auc"] - rf.loc["SMOTE (our choice)", "roc_auc"]
spread = rf.loc["SMOTE (our choice)", "roc_auc_std"]
print(f"\nRandom Forest: best ROC-AUC is '{best_method}' ({rf.loc[best_method, 'roc_auc']:.4f}).")
if best_method != "SMOTE (our choice)":
    print(f"It beats SMOTE by {gap:.4f}, while SMOTE's score moves by about +/-{spread:.4f} between folds,")
    print("so the two are practically tied. We keep SMOTE because the project asks us to BALANCE THE DATASET")
    print("before building the model - class weights don't balance the data, they only change the training maths.")
print("Random under-sampling is clearly the worst: it throws away ~98% of the stolen bikes.")

# %% 3. Save the results for the report
fs.round(4).to_csv(os.path.join(RESULT_DIR, "test1_feature_combinations.csv"), index=False)
bal.round(4).to_csv(os.path.join(RESULT_DIR, "test2_balancing_methods.csv"), index=False)
print("Saved results/test1_feature_combinations.csv and results/test2_balancing_methods.csv")
