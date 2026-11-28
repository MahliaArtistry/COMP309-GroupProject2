# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
EVALUATION ON ALL BIKES (out-of-fold), to get a larger, more reliable test sample

The held-out test set has only 48 recovered bikes, so its ROC-AUC has a wide interval.
Out-of-fold evaluation uses EVERY bike as a test bike exactly once per repeat:
    split all 40,270 victim reports into 5 groups (police reports kept together),
    train on 4 groups, predict the 5th, rotate -> every bike is predicted by a model
    that never saw it. Repeated 5 times with different random splits.
Result: 294 recovered bikes in the evaluation instead of 48.

The models use FIXED settings chosen earlier (step 5 selection), so nothing here is tuned
on the bikes it is evaluated on. Results are reported next to the held-out test result.

Outputs: data/full_evaluation_v2.json, figures/v2/v2_20_full_evaluation.png
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
sys.path.insert(0, os.path.join(FOLDER, "src"))
import bike_cleaning_v2 as cv2   # noqa: E402
import bike_model_v2 as bm       # noqa: E402

DATA_DIR = os.path.join(FOLDER, "data")
FIG_DIR = os.path.join(FOLDER, "figures", "v2")
sns.set_theme(style="whitegrid")
SEED = 42
RNG = np.random.default_rng(SEED)

step5 = json.load(open(os.path.join(DATA_DIR, "improvement_v2.json"), encoding="utf-8"))
FINAL = tuple(step5["selection"]["final"])

# --- the same rows, features, variants and model settings as step 5 (copied exactly) ---------
csv = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv") and "bicycle" in f.lower()][0]
raw = pd.read_csv(os.path.join(FOLDER, "data", csv), low_memory=False)
raw.columns = raw.columns.str.strip().str.upper()
raw = raw[raw["OCC_YEAR"] >= 2014].copy()
raw["STATUS"] = raw["STATUS"].astype(str).str.strip().str.upper()
victim = raw["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")
rows = raw[victim & (raw["STATUS"] != "UNKNOWN")].copy()
make_map = cv2.load_make_map(os.path.join(DATA_DIR, "v2_make_map.csv"))
X = bm.add_derived(cv2.clean_features_v2(rows, make_map))
y = (rows["STATUS"] == "RECOVERED").astype(int).to_numpy()
groups = rows["EVENT_UNIQUE_ID"].to_numpy()
print(f"All victim reports: {len(y):,}, recovered: {y.sum()}")

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier   # noqa: E402
from sklearn.linear_model import LogisticRegression                                   # noqa: E402
from sklearn.pipeline import Pipeline                                                 # noqa: E402

CAT = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "OCC_MONTH", "OCC_DOW"]
NUM = ["LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH", "OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_YEAR",
       "LOG_REPORT_DELAY", "MULTI_COLOUR", "HOUR_IS_DEFAULT"]
NO_MAKE = [c for c in CAT if c != "BIKE_MAKE"]
VARIANTS = {
    "Base": dict(onehot=CAT, numeric=NUM),
    "Delay bands": dict(onehot=CAT + ["DELAY_BAND"], numeric=NUM + ["SAME_DAY"]),
    "Brand encoding": dict(onehot=NO_MAKE, numeric=NUM, target_enc=["BIKE_MAKE"]),
    "Neighbourhood": dict(onehot=CAT, numeric=NUM, frequency=["NEIGHBOURHOOD_158"]),
    "All": dict(onehot=NO_MAKE + ["DELAY_BAND"], numeric=NUM + ["SAME_DAY"], target_enc=["BIKE_MAKE"],
                frequency=["NEIGHBOURHOOD_158"]),
}
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(C=0.1, max_iter=4000),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=50,
                                                    n_jobs=-1, random_state=SEED),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                                min_samples_leaf=50, l2_regularization=1.0,
                                                                early_stopping=False, random_state=SEED),
}


def make_pipe(model, variant):
    return Pipeline([("prep", bm.build_preprocessor_v2(**VARIANTS[variant])), ("model", MODELS[model]())])


def top_share(yv, p, share):
    k = int(round(len(yv) * share))
    return yv[np.argsort(-p)[:k]].sum() / yv.sum()


CANDIDATES = list(dict.fromkeys([FINAL, ("Random Forest", "Base"), ("Logistic Regression", "Base"),
                                 ("Gradient Boosting", "Base")]))
REPEATS = 5
results, oof_store = [], {}
for key in CANDIDATES:
    aucs, aps, t10 = [], [], []
    for r in range(REPEATS):
        oof = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r).split(X, y, groups):
            oof[b] = make_pipe(*key).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
        aucs.append(roc_auc_score(y, oof)); aps.append(average_precision_score(y, oof)); t10.append(top_share(y, oof, 0.10))
        if r == 0:
            oof_store[key] = oof
    # interval: bootstrap over bikes on the first repeat's out-of-fold predictions
    p0 = oof_store[key]
    boots = [roc_auc_score(y[i], p0[i]) for i in RNG.integers(0, len(y), size=(1000, len(y)))]
    results.append({"model": key[0], "variant": key[1], "roc_auc": float(np.mean(aucs)), "roc_auc_repeat_sd": float(np.std(aucs, ddof=1)),
                    "roc_lo": float(np.percentile(boots, 2.5)), "roc_hi": float(np.percentile(boots, 97.5)),
                    "ap": float(np.mean(aps)), "top10": float(np.mean(t10)),
                    "top5": float(top_share(y, p0, 0.05)), "top20": float(top_share(y, p0, 0.20))})
    print(f"{key[0]:20} {key[1]:15} ROC-AUC {np.mean(aucs):.4f} (95% CI {results[-1]['roc_lo']:.3f}-{results[-1]['roc_hi']:.3f})  "
          f"AP {np.mean(aps):.4f}  top-10% {np.mean(t10) * 100:.1f}%")

# paired difference: final vs step-4 model on the same out-of-fold predictions
ref = ("Random Forest", "Base")
paired = None
if FINAL != ref:
    idx = RNG.integers(0, len(y), size=(1000, len(y)))
    d = [roc_auc_score(y[i], oof_store[FINAL][i]) - roc_auc_score(y[i], oof_store[ref][i]) for i in idx]
    paired = {"diff": float(np.mean(d)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    print(f"Final - step-4 model: {paired['diff']:+.4f} (95% CI {paired['lo']:+.4f} to {paired['hi']:+.4f})")

held = step5["final_test"]
out = {"bikes": int(len(y)), "recovered": int(y.sum()), "repeats": REPEATS, "results": results, "paired": paired,
       "held_out": {"bikes": 8024, "recovered": int(round(held.get("actual_rate", 0) * 8024)), "roc_auc": held["roc_auc"],
                    "roc_lo": held["roc_lo"], "roc_hi": held["roc_hi"]}, "final": list(FINAL)}
with open(os.path.join(DATA_DIR, "full_evaluation_v2.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, allow_nan=False)

res = pd.DataFrame(results)
res["label"] = res["model"] + " · " + res["variant"]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.errorbar(res["roc_auc"], res["label"], xerr=[res["roc_auc"] - res["roc_lo"], res["roc_hi"] - res["roc_auc"]],
            fmt="o", color="#2c6fbb", capsize=5, label=f"out-of-fold, all {len(y):,} bikes ({y.sum()} recovered)")
ax.errorbar([held["roc_auc"]], [f"{FINAL[0]} · {FINAL[1]}"], xerr=[[held["roc_auc"] - held["roc_lo"]], [held["roc_hi"] - held["roc_auc"]]],
            fmt="s", color="#e67e22", capsize=5, label="held-out test set only (48 recovered)")
ax.axvline(0.5, color="red", ls="--")
ax.set_xlabel("ROC-AUC with 95% interval")
ax.set_title("A larger test sample: every bike predicted by a model that never saw it")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "v2_20_full_evaluation.png"), bbox_inches="tight", dpi=130)
plt.close()
print("Saved data/full_evaluation_v2.json and figures/v2/v2_20_full_evaluation.png")
