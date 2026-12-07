# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
DATA MODELLING CHECKS: FEATURE COMBINATIONS AND BALANCING METHODS

The model-building script CHOOSES 14 features and SMOTE. This file TESTS those choices:
    Test 1 - Feature combinations: remove one group of features at a time (report delay, location,
             bike details, time, premises). If the score drops, that group is useful.
    Test 2 - Balancing methods: no balancing vs class weights vs random under-sampling vs random
             over-sampling vs SMOTE (ours).
How: 5-fold cross-validation on train + validation, keeping theft events together (same folds idea
as the model-building script). The TEST set is never used here, so these choices don't peek at it.
Models: Logistic Regression (required, fast) and Random Forest (our best model).

HOW TO RUN:  uv run src/Bicycle_Theft_Feature_and_Balancing_Tests.py   (2-4 minutes)
Writes outputs/figures/14_feature_combinations.png, 15_balancing_methods.png and
outputs/modelling_tests.json (shown in the web app's Models tab).
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib

SHOW_PLOTS = False
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, recall_score
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()
sys.path.insert(0, os.path.join(FOLDER, "src"))
import team_modelling as tm

FIG_DIR = os.path.join(FOLDER, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
RS = tm.RANDOM_STATE

# %% 0. Same data and split as the model-building script (test set left out)
raw, df = tm.load_binary(tm.find_csv(FOLDER))
df["PART"] = tm.event_split(df)
train, _ = tm.clean_training_rows(df[df["PART"] == "train"], raw.columns)
dev = pd.concat([train, df[df["PART"] == "validation"]])
y, groups = dev["RECOVERED"].values, dev["EVENT_UNIQUE_ID"].values
FOLDS = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS).split(dev, y, groups))
print(f"Cross-validating on {len(dev):,} rows ({int(y.sum())} recovered), 5 folds, theft events kept together")

MODELS = {
    "Logistic Regression": lambda **kw: LogisticRegression(C=0.1, max_iter=3000, **kw),
    "Random Forest": lambda **kw: RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=20,
                                                         random_state=RS, n_jobs=-1, **kw),
}


def run_cv(features, make_model, balance="smote", weighted=False):
    """Mean ROC AUC and recall over the 5 folds for one feature set + balancing method + model."""
    num = [f for f in tm.NUMERIC if f in features]
    skew = [f for f in tm.SKEWED if f in features]
    cat = [f for f in tm.CATEGORICAL if f in features]
    aucs, recalls = [], []
    for tr, te in FOLDS:
        prep = tm.make_preprocessor(num, skew, cat)
        Xtr = prep.fit_transform(tm.clean_inputs(dev.iloc[tr][features]))
        Xte = prep.transform(tm.clean_inputs(dev.iloc[te][features]))
        ytr = y[tr]
        if balance == "smote":
            Xtr, ytr = tm.smote_balance(Xtr, ytr, len(num) + len(skew))
        elif balance == "under":
            Xtr, ytr = RandomUnderSampler(random_state=RS).fit_resample(Xtr, ytr)
        elif balance == "over":
            Xtr, ytr = RandomOverSampler(random_state=RS).fit_resample(Xtr, ytr)
        model = make_model(class_weight="balanced") if weighted else make_model()
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(y[te], p))
        recalls.append(recall_score(y[te], (p >= 0.5).astype(int), zero_division=0))
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(recalls))


def bar_chart(table, metric, title, xlabel, filename, xlim=None):
    fig, ax = plt.subplots(figsize=(11, 0.75 * len(table) + 1.6))
    yy = np.arange(len(table))
    for i, (m, colour) in enumerate(zip(MODELS, ["#2a78d6", "#1e9e57"])):
        vals = table[(m, metric)]
        ax.barh(yy + (i - 0.5) * 0.38, vals, height=0.36, color=colour, label=m)
        for y0, v in zip(yy, vals):
            ax.text(v + 0.003, y0 + (i - 0.5) * 0.38, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels(table.index); ax.invert_yaxis()
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel); ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, filename), bbox_inches="tight")
    print("Saved chart: outputs/figures/" + filename)
    plt.show() if SHOW_PLOTS else plt.close()


# %% 1. TEST 1 - Feature combinations
ALL = tm.FEATURES
SETS = {
    "All 14 features (our choice)": ALL,
    "Without report delay": [f for f in ALL if f != "REPORT_DELAY_DAYS"],
    "Without location (lat/long, division)": [f for f in ALL if f not in ("LAT_WGS84", "LONG_WGS84", "DIVISION")],
    "Without bike details (make, colour, type, cost, speed)":
        [f for f in ALL if f not in ("BIKE_MAKE", "BIKE_COLOUR", "BIKE_TYPE", "BIKE_COST", "BIKE_SPEED")],
    "Without time (year, month, weekday, hour)":
        [f for f in ALL if f not in ("OCC_YEAR", "OCC_MONTH", "OCC_DOW", "OCC_HOUR")],
    "Without premises type": [f for f in ALL if f != "PREMISES_TYPE"],
}
t = time.time()
rows = []
for set_name, feats in SETS.items():
    for m, make in MODELS.items():
        auc, sd, rec = run_cv(feats, make)
        rows.append({"test": set_name, "model": m, "roc_auc": auc, "std": sd, "recall": rec})
        print(f"  {set_name:55s} {m:20s} ROC AUC {auc:.3f} +/- {sd:.3f}")
fs = pd.DataFrame(rows)
fs_table = fs.pivot(index="test", columns="model", values=["roc_auc"]).swaplevel(axis=1).reindex(SETS.keys())
print(f"Test 1 done in {time.time() - t:.0f}s")
bar_chart(fs_table, "roc_auc", "Test 1 - Feature combinations: which groups of features matter?",
          "Cross-validated ROC AUC (train + validation, 5 folds)", "14_feature_combinations.png",
          xlim=(max(0.5, fs.roc_auc.min() - 0.05), fs.roc_auc.max() + 0.04))

# %% 2. TEST 2 - Balancing methods
METHODS = {"No balancing": (None, False), "Class weights": (None, True), "Random under-sampling": ("under", False),
           "Random over-sampling": ("over", False), "SMOTE (our choice)": ("smote", False)}
t = time.time()
rows = []
for method, (balance, weighted) in METHODS.items():
    for m, make in MODELS.items():
        auc, sd, rec = run_cv(ALL, make, balance, weighted)
        rows.append({"test": method, "model": m, "roc_auc": auc, "std": sd, "recall": rec})
        print(f"  {method:25s} {m:20s} ROC AUC {auc:.3f} +/- {sd:.3f}  recall {rec:.3f}")
bal = pd.DataFrame(rows)
print(f"Test 2 done in {time.time() - t:.0f}s")
bal_table = bal.pivot(index="test", columns="model", values=["roc_auc", "recall"]).swaplevel(axis=1).reindex(METHODS.keys())
fig_rows = bal_table.copy()
bar_chart(fig_rows, "recall", "Test 2 - Balancing: share of recovered bikes found (recall at the 0.5 cut-off)",
          "Recall (cross-validated)", "15_balancing_methods.png", xlim=(0, 1))

nb = bal[bal["test"] == "No balancing"].set_index("model")["recall"]
print("\nWithout balancing, recall is " + ", ".join(f"{m} {v:.0%}" for m, v in nb.items())
      + " -> the models almost never predict 'recovered'. Balancing is required.")

# %% 3. Save for the web app
out = {"folds": 5, "rows": int(len(dev)), "recovered": int(y.sum()),
       "feature_tests": fs.round(4).to_dict(orient="records"),
       "balancing_tests": bal.round(4).to_dict(orient="records")}
with open(os.path.join(FOLDER, "outputs", "modelling_tests.json"), "w", encoding="utf-8") as f:
    json.dump(out, f)
print("Saved outputs/modelling_tests.json")
