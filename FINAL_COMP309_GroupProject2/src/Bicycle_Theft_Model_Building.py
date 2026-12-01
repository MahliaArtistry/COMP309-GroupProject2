# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 2: DATA MODELLING + PREDICTIVE MODEL BUILDING + MODEL SCORING AND EVALUATION

GOAL
    Predict whether a stolen bike is RECOVERED (1) or NOT recovered (0).

WHAT THIS FILE DOES (the team's combined, final version)
    1. Data modelling  - cleaning, feature selection, event-grouped train/validation/test split,
                         transformations, and BALANCING the training data with SMOTE
    2. Model building  - every team member's model, trained the same way on the same data
    3. Model scoring   - scores, confusion matrices, ROC and precision-recall curves on the TEST set
    4. Recommendation  - every model is compared by 5-fold cross-validation (train + validation) and
                         on the untouched test set; the final model is the team's choice (TEAM_CHOICE)
    5. Export          - JSON for the web app and the recommended model saved with pickle (for the API)

WHO BUILT WHAT
    Sahil    - Logistic Regression, Decision Tree, the export format, Flask API and React app
    Reinaldo - Random Forest, the event-grouped train/validation/test split
    Anthony  - Random Forest, Gradient Boosting, KNN, cleaning rules and SMOTE balancing
    (Shared data-modelling code lives in team_modelling.py.)

HOW TO RUN:  uv run src/Bicycle_Theft_Model_Building.py   (3-5 minutes)
"""

# =============================================================================
# SETUP
# =============================================================================
import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib

# False = charts are only saved as PNG files in "outputs/figures" (no windows pop up).
# True  = also open every chart on screen (e.g. cell by cell in Spyder / VS Code Interactive).
SHOW_PLOTS = False
if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay)

try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()
import sys
sys.path.insert(0, os.path.join(FOLDER, "src"))
import team_modelling as tm                                  # the shared data-modelling steps

RANDOM_STATE = tm.RANDOM_STATE

# FINAL MODEL - team decision. The app and the API use this model.
# Set to None to use the model with the best cross-validated ROC AUC instead.
TEAM_CHOICE = "Logistic Regression"

CSV_PATH = tm.find_csv(FOLDER)
print("Using:", CSV_PATH)
FIG_DIR = os.path.join(FOLDER, "outputs", "figures")
OUT_DIR = os.path.join(FOLDER, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")


def save(name):
    """Fit the chart neatly, save it as a PNG in outputs/figures/, then show or close it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight")
    print(f"Saved chart: outputs/figures/{name}.png")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# %% 1. Data modelling
# =============================================================================
# SECTION 1 - DATA MODELLING
# 1a. Load, keep STOLEN / RECOVERED (UNKNOWN rows are dropped: most of them are found bikes
#     that were never matched to an owner, so they are not "not recovered").
# 1b. Split by THEFT EVENT into train 60% / validation 20% / test 20% (Reinaldo's split).
# 1c. Clean the training rows (drop pre-2014 late reports and exact duplicates).
# 1d. Transform: fix hidden missing values, fill missing, log + scale numbers, one-hot categories.
# 1e. Balance the TRAINING data with SMOTE. Validation and test stay real (~1% recovered).
# =============================================================================
raw, df = tm.load_binary(CSV_PATH)
print(f"Rows: {len(raw):,} in the file -> {len(df):,} after removing {len(raw) - len(df):,} UNKNOWN-status rows")

df["PART"] = tm.event_split(df)
train = df[df["PART"] == "train"]
train, removed = tm.clean_training_rows(train, raw.columns)
val = df[df["PART"] == "validation"]
test = df[df["PART"] == "test"]
print(f"Removed {removed} pre-2014 / duplicate rows from the training data")

split = pd.DataFrame({
    "rows": [len(train), len(val), len(test)],
    "theft events": [train.EVENT_UNIQUE_ID.nunique(), val.EVENT_UNIQUE_ID.nunique(), test.EVENT_UNIQUE_ID.nunique()],
    "recovered": [int(train.RECOVERED.sum()), int(val.RECOVERED.sum()), int(test.RECOVERED.sum())],
}, index=["train", "validation", "test"])
split["recovered %"] = (split["recovered"] / split["rows"] * 100).round(2)
print("\nSplit (no theft event appears in two parts):")
print(split)

print("\nFeatures used:", tm.FEATURES)
print("Columns NOT used and why:")
for col, why in tm.DROPPED:
    print(f"  {col:45s} {why}")

# Transformations: the cleaning step + preprocessor are LEARNED ON THE TRAINING DATA ONLY
cleaner = FunctionTransformer(tm.clean_inputs)
prep = tm.make_preprocessor()
X_train = prep.fit_transform(cleaner.transform(train[tm.FEATURES]))
X_val = prep.transform(cleaner.transform(val[tm.FEATURES]))
X_test = prep.transform(cleaner.transform(test[tm.FEATURES]))
y_train, y_val, y_test = train["RECOVERED"].values, val["RECOVERED"].values, test["RECOVERED"].values
feature_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
N_NUMERIC = len(tm.NUMERIC) + len(tm.SKEWED)
print(f"\n{len(tm.FEATURES)} features -> {X_train.shape[1]} model columns after one-hot encoding")

# Balance the training data
X_bal, y_bal = tm.smote_balance(X_train, y_train, N_NUMERIC)
before = pd.Series(y_train).value_counts().sort_index()
after = pd.Series(y_bal).value_counts().sort_index()
print(f"\nSMOTE balancing (training data only): recovered {before[1]:,} -> {after[1]:,}, "
      f"not recovered {before[0]:,} -> {after[0]:,}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, counts, title in zip(axes, [before, after], ["Before balancing (training data)", "After SMOTE"]):
    bars = ax.bar(["Not recovered", "Recovered"], counts.values, color=["#7f8c8d", "#1e9e57"], width=0.55)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=3)
    ax.set_title(title, fontweight="bold")
axes[0].set_ylabel("Rows")
save("13_balancing_smote")


# %% 2. Build every team member's model
# =============================================================================
# SECTION 2 - PREDICTIVE MODEL BUILDING
# Every model gets the SAME balanced training data. Each one's settings are chosen by trying a
# small grid and keeping the setting with the best ROC AUC on the VALIDATION set.
# Each model's cut-off for saying "recovered" is also set on the validation set: the score that flags
# the 10% of thefts the model ranks highest (see team_modelling.top_share_threshold for why).
# =============================================================================
MODELS = {
    "Logistic Regression": dict(owner="Sahil", estimator=LogisticRegression(max_iter=3000),
                                grid={"C": [0.001, 0.01, 0.1, 1]}),
    "Decision Tree": dict(owner="Sahil", estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                          grid={"max_depth": [3, 5, 8, 12], "min_samples_leaf": [20, 50, 100]}),
    "Random Forest (Reinaldo)": dict(owner="Reinaldo",
                                     estimator=RandomForestClassifier(n_estimators=150, max_features="sqrt",
                                                                      random_state=RANDOM_STATE, n_jobs=-1),
                                     grid={"max_depth": [8, None], "min_samples_leaf": [5, 10]}),
    "Random Forest (Anthony)": dict(owner="Anthony",
                                    estimator=RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                                                     n_jobs=-1),
                                    grid={"max_depth": [10, 20], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": dict(owner="Anthony",
                              estimator=HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE),
                              grid={"learning_rate": [0.05, 0.1], "max_depth": [3, 6]}),
    "KNN": dict(owner="Anthony", estimator=KNeighborsClassifier(n_jobs=-1),
                grid={"n_neighbors": [15, 51, 101]}),
}

fitted = {}
for name, m in MODELS.items():
    t = time.time()
    best_auc, best_params, best_model = -1, None, None
    for params in ParameterGrid(m["grid"]):
        model = clone(m["estimator"]).set_params(**params).fit(X_bal, y_bal)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        if auc > best_auc:
            best_auc, best_params, best_model = auc, params, model
    fitted[name] = best_model
    m["best_params"], m["val_auc"] = best_params, best_auc
    # Cut-off for saying "recovered": flags the 10% highest-scoring VALIDATION thefts
    m["threshold"] = tm.top_share_threshold(best_model.predict_proba(X_val)[:, 1])
    print(f"{name:26s} ({m['owner']:8s}) best settings {best_params}  validation ROC AUC {best_auc:.3f}"
          f"  [{time.time() - t:.0f}s]")


# %% 2b. Cross-validated comparison (used to choose the best model)
# =============================================================================
# SECTION 2b - 5-FOLD CROSS-VALIDATION ON TRAIN + VALIDATION
# One validation set has only ~79 recovered bikes, so one lucky or unlucky split can change the
# winner. Here every model (with its chosen settings) is re-trained 5 times on different parts of the
# train + validation data and scored on the part it did not see. Each fold keeps theft events together
# and does its own cleaning, preprocessing and SMOTE, so nothing leaks between folds.
# The TEST set is still not touched.
# =============================================================================
from sklearn.model_selection import StratifiedGroupKFold

dev = pd.concat([train, val])
X_dev, y_dev, groups = dev[tm.FEATURES], dev["RECOVERED"].values, dev["EVENT_UNIQUE_ID"].values
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X_dev, y_dev, groups))
t = time.time()
for name, m in MODELS.items():
    aucs = []
    for tr_idx, te_idx in folds:
        fold_prep = tm.make_preprocessor()
        Xtr = fold_prep.fit_transform(tm.clean_inputs(X_dev.iloc[tr_idx]))
        Xte = fold_prep.transform(tm.clean_inputs(X_dev.iloc[te_idx]))
        Xb, yb = tm.smote_balance(Xtr, y_dev[tr_idx], N_NUMERIC)
        model = clone(m["estimator"]).set_params(**m["best_params"]).fit(Xb, yb)
        aucs.append(roc_auc_score(y_dev[te_idx], model.predict_proba(Xte)[:, 1]))
    m["cv_auc"], m["cv_std"] = float(np.mean(aucs)), float(np.std(aucs))
    print(f"{name:26s} 5-fold ROC AUC {m['cv_auc']:.3f} +/- {m['cv_std']:.3f}")
print(f"Cross-validation done in {time.time() - t:.0f}s")


# %% 3. Score the models on the TEST data
# =============================================================================
# SECTION 3 - MODEL SCORING (on the TEST data, which no model or setting choice has seen)
# With ~1% recovered bikes, ACCURACY IS MISLEADING ("always not recovered" scores 99%), so we report:
# Precision, recall, F1 and the confusion matrices use each model's validation-chosen cut-off.
#   Precision     = of the bikes predicted "recovered", how many really were
#   Recall        = of the bikes that really were recovered, how many we found
#   F1            = balance between precision and recall
#   ROC AUC       = ability to rank recovered bikes above the rest (0.5 = guessing, 1 = perfect)
#   PR AUC        = average precision; the more demanding curve score for a rare class
#   Top-10% found = share of recovered bikes found if police check the 10% of thefts ranked highest
# =============================================================================
rows, probs, preds = [], {}, {}
for name, model in fitted.items():
    probs[name] = model.predict_proba(X_test)[:, 1]
    preds[name] = (probs[name] >= MODELS[name]["threshold"]).astype(int)
    rows.append({
        "Model": name, "Owner": MODELS[name]["owner"], "Cut-off": MODELS[name]["threshold"],
        "Accuracy": accuracy_score(y_test, preds[name]),
        "Precision": precision_score(y_test, preds[name], zero_division=0),
        "Recall": recall_score(y_test, preds[name]),
        "F1": f1_score(y_test, preds[name]),
        "ROC AUC": roc_auc_score(y_test, probs[name]),
        "PR AUC": average_precision_score(y_test, probs[name]),
        "Top-10% found": tm.top10_capture(y_test, probs[name]),
        "Validation ROC AUC": MODELS[name]["val_auc"],
        "CV ROC AUC": MODELS[name]["cv_auc"],
        "CV std": MODELS[name]["cv_std"],
    })
scores = pd.DataFrame(rows).set_index("Model").round(3)
print(f"\n=== TEST-SET SCORES ({len(y_test):,} thefts, {int(y_test.sum())} recovered) ===")
print(scores)
scores.to_csv(os.path.join(FIG_DIR, "model_scores.csv"))
print(f"\nBaseline (always 'not recovered') accuracy = {1 - y_test.mean():.3f}  <- why accuracy alone is not useful")

PALETTE = ["#2a78d6", "#eb6834", "#1e9e57", "#8e44ad", "#c0392b", "#7f8c8d"]
COLOURS = dict(zip(fitted, PALETTE))
ax = scores[["Recall", "Precision", "ROC AUC", "PR AUC", "Top-10% found"]].T.plot(
    kind="bar", figsize=(13, 5), color=[COLOURS[n] for n in scores.index], rot=0, width=0.85)
ax.set_title("Model scores on the test data", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=9)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", padding=2, fontsize=7)
sns.despine()
save("10_model_scores")


# %% 4. Confusion matrices, ROC and precision-recall curves
# =============================================================================
# SECTION 4 - CONFUSION MATRICES AND CURVES
# Confusion matrix: rows = what really happened, columns = what the model predicted.
# ROC curve: each point is a different probability cut-off; higher / further left is better.
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, name in zip(axes.ravel(), fitted):
    cm = confusion_matrix(y_test, preds[name])
    ConfusionMatrixDisplay(cm, display_labels=["Not recovered", "Recovered"]).plot(
        ax=ax, cmap="Blues", values_format=",d", colorbar=False)
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"{name}\nfound {tp} of {tp + fn} recovered, {fp:,} false alarms", fontsize=11)
    ax.grid(False)
save("11_confusion_matrices")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for name in fitted:
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    axes[0].plot(fpr, tpr, color=COLOURS[name], lw=2, label=f"{name} (AUC = {scores.loc[name, 'ROC AUC']:.3f})")
    prec, rec, _ = precision_recall_curve(y_test, probs[name])
    axes[1].plot(rec, prec, color=COLOURS[name], lw=2, label=f"{name} (AP = {scores.loc[name, 'PR AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", label="Random guessing (AUC = 0.500)")
axes[0].set(xlabel="False positive rate (not-recovered bikes wrongly flagged)",
            ylabel="True positive rate (recovered bikes found)")
axes[0].set_title("ROC curves on the test data", fontweight="bold")
axes[0].legend(loc="lower right", fontsize=9)
axes[1].axhline(y_test.mean(), color="k", ls=":", label=f"Random guessing (AP = {y_test.mean():.3f})")
axes[1].set(xlabel="Recall (recovered bikes found)", ylabel="Precision (alarms that are right)", ylim=(0, 0.3))
axes[1].set_title("Precision-recall curves on the test data", fontweight="bold")
axes[1].legend(loc="upper right", fontsize=9)
save("12_roc_curves")

# What did the models learn? (strongest features, for the models that report them)
top = {}
top["Logistic Regression"] = pd.Series(fitted["Logistic Regression"].coef_[0], index=feature_names)
for name in ["Decision Tree", "Random Forest (Reinaldo)", "Random Forest (Anthony)"]:
    top[name] = pd.Series(fitted[name].feature_importances_, index=feature_names)
print("\nLogistic Regression - 10 strongest features (positive = more likely recovered):")
print(top["Logistic Regression"].reindex(top["Logistic Regression"].abs().sort_values(ascending=False).index).head(10).round(3))
print("\nRandom Forest (Anthony) - 10 most important features:")
print(top["Random Forest (Anthony)"].sort_values(ascending=False).head(10).round(3))


# %% 5. Recommend the best model
# =============================================================================
# SECTION 5 - SELECT AND RECOMMEND THE BEST MODEL
# We CHOOSE by the 5-fold cross-validated ROC AUC (Section 2b), NOT by the test score, so the test
# set stays an honest final check. Picking the winner by its test score would "peek" at the test set.
# =============================================================================
cv_best = scores.sort_values("CV ROC AUC", ascending=False).index[0]
best = TEAM_CHOICE if TEAM_CHOICE else cv_best
runner_up = scores.drop(index=best).sort_values("CV ROC AUC", ascending=False).index[0]
b = scores.loc[best]
print("\n=== RECOMMENDATION ===")
if TEAM_CHOICE:
    print(f"Final model chosen by the team: {TEAM_CHOICE}. "
          f"(Highest cross-validated ROC AUC: {cv_best}, {scores.loc[cv_best, 'CV ROC AUC']:.3f})")
print(f"Final model: {best}" + ("" if b["Owner"] in best else f" ({b['Owner']})"))
print(f"  5-fold cross-validated ROC AUC {b['CV ROC AUC']:.3f} +/- {b['CV std']:.3f}")
print(f"  On the test set: ROC AUC {b['ROC AUC']:.3f}, PR AUC {b['PR AUC']:.3f}, finds "
      f"{b['Top-10% found']:.0%} of recovered bikes in its top 10%; at its cut-off ({b['Cut-off']:.2f}) recall "
      f"{b['Recall']:.1%}, precision {b['Precision']:.1%}.")
print("Remember: recovery is rare (~1%) and the test set has only "
      f"{int(y_test.sum())} recovered bikes, so differences of 0.01-0.02 are within noise.")


# %% 6. Export for the web app / API
# =============================================================================
# SECTION 6 - EXPORT FOR THE WEB APP AND THE API
#   outputs/model_results.json -> scores, confusion matrices, ROC curves, top features, recommendation
#   outputs/model.pkl          -> the recommended model (cleaning + preprocessing + classifier), pickle
#   outputs/form_options.json  -> the choices for the "Predict" form (taken from the training data)
# =============================================================================
def roc_points(y_true, p, n=120):
    """ROC curve as a short list of points (the full curve has thousands)."""
    fpr, tpr, _ = roc_curve(y_true, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in idx]


def top_features(series, n=10, by_abs=False):
    s = series.reindex(series.abs().sort_values(ascending=False).index) if by_abs \
        else series.sort_values(ascending=False)
    return [{"name": k, "value": float(v)} for k, v in s.head(n).items()]


results = {
    "best_model": best,
    "runner_up": runner_up,
    "chosen_by": "team" if TEAM_CHOICE else "cross-validation",
    "cv_best": cv_best,
    "selection": "highest 5-fold cross-validated ROC AUC on train + validation (test set not used)",
    "split": {"train_rows": int(len(y_train)), "validation_rows": int(len(y_val)), "test_rows": int(len(y_test)),
              "train_recovered": int(y_train.sum()), "validation_recovered": int(y_val.sum()),
              "test_recovered": int(y_test.sum()), "balanced_train_rows": int(len(y_bal))},
    "baseline_accuracy": float(1 - y_test.mean()),
    "features": tm.FEATURES,
    "models": {},
}
for name in fitted:
    tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
    results["models"][name] = {
        "owner": MODELS[name]["owner"],
        "settings": {k: (None if v is None else v) for k, v in MODELS[name]["best_params"].items()},
        "scores": {k: float(v) for k, v in scores.loc[name].drop("Owner").items()},
        "threshold": float(MODELS[name]["threshold"]),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc": roc_points(y_test, probs[name]),
        "top_features": top_features(top[name], by_abs=(name == "Logistic Regression")) if name in top else [],
    }
with open(os.path.join(OUT_DIR, "model_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f)

# Save the recommended model as ONE object: cleaning -> preprocessing -> classifier + its cut-off
deploy = tm.ThresholdModel(Pipeline([("clean", cleaner), ("prep", prep), ("model", fitted[best])]),
                           MODELS[best]["threshold"])
with open(os.path.join(OUT_DIR, "model.pkl"), "wb") as f:
    pickle.dump(deploy, f)

# Deserialization check: load it back and predict three raw test rows, like the API will
with open(os.path.join(OUT_DIR, "model.pkl"), "rb") as f:
    loaded = pickle.load(f)
check = loaded.predict_proba(test[tm.FEATURES].head(3))[:, 1]
assert np.allclose(check, probs[best][:3]), "The saved model does not reproduce the test predictions"
assert (loaded.predict(test[tm.FEATURES]) == preds[best]).all(), "The saved model's cut-off does not match"

# Choices for the prediction form: the most common values of each text column (cleaned)
clean_train = tm.clean_inputs(train[tm.FEATURES])
options = {"categorical": {c: clean_train[c].value_counts().head(60).index.tolist() for c in tm.CATEGORICAL},
           "numeric": {c: {"min": float(clean_train[c].min()), "max": float(clean_train[c].max()),
                           "median": float(clean_train[c].median())} for c in tm.NUMERIC + tm.SKEWED},
           "features": tm.FEATURES}
with open(os.path.join(OUT_DIR, "form_options.json"), "w", encoding="utf-8") as f:
    json.dump(options, f)
print(f"\nSaved web-app data and the '{best}' model (pickle, checked by loading it back) in outputs/")
