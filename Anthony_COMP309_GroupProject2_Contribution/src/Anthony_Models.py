# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
ANTHONY'S MODELS: Random Forest, Gradient Boosting, KNN

GOAL
    Predict whether a stolen bike is RECOVERED (1) or NOT recovered (0).

WHAT THIS FILE DOES
    1. Data modelling  - load, clean, split by theft event (60/20/20), transform, balance with SMOTE
                         (the shared steps are in team_modelling.py)
    2. Model building  - my three models; each one's settings tuned on the validation set
    3. Cross-validation - 5 folds on train + validation, theft events kept together
    4. Scoring         - ROC AUC, PR AUC, top-10% found, precision, recall, F1, confusion matrices,
                         ROC curves, all on the TEST set (8,123 thefts, 75 recovered)
    Uses the same data, split and steps as the team's combined version, so the numbers can be
    compared directly with everyone else's models.

HOW TO RUN:  uv run src/Anthony_Models.py   (about 2 minutes)
Writes outputs/anthony_scores.csv, outputs/anthony_results.json and outputs/figures/anthony_*.png
"""

# %% 0. Setup
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib

SHOW_PLOTS = False                    # True = also open each chart on screen (e.g. in Spyder)
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay)

try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()
sys.path.insert(0, os.path.join(FOLDER, "src"))
import team_modelling as tm

OUT_DIR = os.path.join(FOLDER, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
RS = tm.RANDOM_STATE
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    print("Saved chart: outputs/figures/" + name + ".png")
    plt.show() if SHOW_PLOTS else plt.close()


# %% 1. Data modelling (shared team steps)
raw, df = tm.load_binary(tm.find_csv(FOLDER))
df["PART"] = tm.event_split(df)
train, removed = tm.clean_training_rows(df[df["PART"] == "train"], raw.columns)
val, test = df[df["PART"] == "validation"], df[df["PART"] == "test"]
print(f"Train {len(train):,} ({int(train.RECOVERED.sum())} recovered) | validation {len(val):,} "
      f"({int(val.RECOVERED.sum())}) | test {len(test):,} ({int(test.RECOVERED.sum())})")

prep = tm.make_preprocessor()
X_train = prep.fit_transform(tm.clean_inputs(train[tm.FEATURES]))
X_val = prep.transform(tm.clean_inputs(val[tm.FEATURES]))
X_test = prep.transform(tm.clean_inputs(test[tm.FEATURES]))
y_train, y_val, y_test = train.RECOVERED.values, val.RECOVERED.values, test.RECOVERED.values
N_NUMERIC = len(tm.NUMERIC) + len(tm.SKEWED)
X_bal, y_bal = tm.smote_balance(X_train, y_train, N_NUMERIC)
print(f"SMOTE: {int(y_train.sum())} recovered -> {int(y_bal.sum()):,} (training data only)")


# %% 2. My models - settings tuned on the validation set
MODELS = {
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=RS, n_jobs=-1),
                      {"max_depth": [10, 20], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(max_iter=200, random_state=RS),
                          {"learning_rate": [0.05, 0.1], "max_depth": [3, 6]}),
    "KNN": (KNeighborsClassifier(n_jobs=-1), {"n_neighbors": [15, 51, 101]}),
}
fitted, info = {}, {}
for name, (est, grid) in MODELS.items():
    t = time.time()
    best = (-1, None, None)
    for params in ParameterGrid(grid):
        m = clone(est).set_params(**params).fit(X_bal, y_bal)
        auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
        if auc > best[0]:
            best = (auc, params, m)
    fitted[name] = best[2]
    info[name] = {"settings": best[1], "val_auc": best[0],
                  "threshold": tm.top_share_threshold(best[2].predict_proba(X_val)[:, 1])}
    print(f"{name:18s} best settings {best[1]}  validation ROC AUC {best[0]:.3f}  [{time.time() - t:.0f}s]")


# %% 3. 5-fold cross-validation on train + validation (theft events kept together)
dev = pd.concat([train, val])
X_dev, y_dev = dev[tm.FEATURES], dev.RECOVERED.values
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
             .split(X_dev, y_dev, dev.EVENT_UNIQUE_ID.values))
for name, (est, _) in MODELS.items():
    aucs = []
    for tr, te in folds:
        p = tm.make_preprocessor()
        Xtr = p.fit_transform(tm.clean_inputs(X_dev.iloc[tr]))
        Xte = p.transform(tm.clean_inputs(X_dev.iloc[te]))
        Xb, yb = tm.smote_balance(Xtr, y_dev[tr], N_NUMERIC)
        m = clone(est).set_params(**info[name]["settings"]).fit(Xb, yb)
        aucs.append(roc_auc_score(y_dev[te], m.predict_proba(Xte)[:, 1]))
    info[name]["cv_auc"], info[name]["cv_std"] = float(np.mean(aucs)), float(np.std(aucs))
    print(f"{name:18s} 5-fold ROC AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")


# %% 4. Scores on the TEST set
rows, probs, preds = [], {}, {}
for name, m in fitted.items():
    probs[name] = m.predict_proba(X_test)[:, 1]
    preds[name] = (probs[name] >= info[name]["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
    info[name]["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    rows.append({"Model": name, "ROC AUC": roc_auc_score(y_test, probs[name]),
                 "PR AUC": average_precision_score(y_test, probs[name]),
                 "Top-10% found": tm.top10_capture(y_test, probs[name]),
                 "Precision": precision_score(y_test, preds[name], zero_division=0),
                 "Recall": recall_score(y_test, preds[name]), "F1": f1_score(y_test, preds[name]),
                 "Accuracy": accuracy_score(y_test, preds[name]),
                 "CV ROC AUC": info[name]["cv_auc"], "CV std": info[name]["cv_std"],
                 "Found": f"{tp} of {tp + fn}", "False alarms": int(fp)})
scores = pd.DataFrame(rows).set_index("Model")
print(f"\n=== TEST-SET SCORES ({len(y_test):,} thefts, {int(y_test.sum())} recovered) ===")
print(scores.round(3))
scores.round(4).to_csv(os.path.join(OUT_DIR, "anthony_scores.csv"))
with open(os.path.join(OUT_DIR, "anthony_results.json"), "w") as f:
    json.dump({n: {**info[n], "scores": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                         for k, v in scores.loc[n].items()}} for n in fitted}, f, indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))


# %% 5. Charts: ROC curves and confusion matrices
COL = {"Random Forest": "#1e9e57", "Gradient Boosting": "#2a78d6", "KNN": "#eb6834"}
fig, ax = plt.subplots(figsize=(7, 6))
for name in fitted:
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    ax.plot(fpr, tpr, lw=2, color=COL[name], label=f"{name} (AUC {scores.loc[name, 'ROC AUC']:.3f})")
ax.plot([0, 1], [0, 1], "k:", label="Random guessing (AUC 0.500)")
ax.set(xlabel="False positive rate", ylabel="True positive rate (recovered bikes found)",
       title="Anthony's models - ROC curves on the test set")
ax.legend(loc="lower right")
save("anthony_roc_curves")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, name in zip(axes, fitted):
    c = info[name]["confusion"]
    ConfusionMatrixDisplay(np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]]),
                           display_labels=["Not recovered", "Recovered"]).plot(
        ax=ax, cmap="Greens", values_format=",d", colorbar=False)
    ax.set_title(f"{name}\nfound {c['tp']} of {c['tp'] + c['fn']}, {c['fp']:,} false alarms", fontsize=11)
    ax.grid(False)
save("anthony_confusion_matrices")

imp = pd.Series(fitted["Random Forest"].feature_importances_,
                index=[n.split("__", 1)[1] for n in prep.get_feature_names_out()]).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp.index, imp.values, color="#1e9e57")
ax.set(title="Random Forest - 10 most important features", xlabel="Importance")
save("anthony_rf_feature_importance")
print("\nTop 5 Random Forest features:", ", ".join(imp.sort_values(ascending=False).head(5).index))
