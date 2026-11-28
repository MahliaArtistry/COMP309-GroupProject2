# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 3: PREDICTIVE MODEL BUILDING + MODEL SCORING AND EVALUATION

GOAL OF THE PROJECT
    Predict whether a stolen bike is likely to be RECOVERED (returned) or not,
    using the Toronto Police Service "Bicycle Thefts" open dataset.

WHAT THIS FILE DOES (Checkpoint 3 requirements)
    1. Load the prepared data from Checkpoint 2 (data/train.csv, data/test.csv)
    2. Build and tune three models with scikit-learn:
         Logistic Regression, Decision Tree (required) and Random Forest (extra)
    3. Choose a decision threshold for each model (imbalanced data)
    4. Score every model on the untouched TEST data:
         scores, confusion matrices, ROC curves, precision-recall curves
    5. Select and recommend the best model
    6. Serialise (pickle) the best model for the Flask API, and check that it
       deserialises and predicts correctly
    Every section starts with the QUESTION it answers.

RUN ORDER: Bicycle_Theft_Data_Modelling.py first (creates the data folder), then this file.
RUN IT WITH THE ANACONDA PYTHON (Spyder) - it needs scikit-learn and imbalanced-learn.
Takes a few minutes (the Random Forest search is the slowest part).
"""

# =============================================================================
# SETUP - import libraries, load the prepared data
# =============================================================================
import os
import sys
import json
import pickle
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve, ConfusionMatrixDisplay)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

try:
    from IPython.display import display
except ImportError:
    display = print

try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
sys.path.insert(0, os.path.join(FOLDER, "src"))
import bike_features as bf

DATA_DIR = os.path.join(FOLDER, "data")
FIG_DIR = os.path.join(FOLDER, "figures", "v1")
API_DIR = os.path.join(FOLDER, "backend", "model")   # model files for the Flask backend
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(API_DIR, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")


def save(name):
    """Helper: fit the chart neatly, save it as a PNG in the figures folder, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=144)   # fixed size on any screen
    plt.show()


# %% 1. Load the prepared data
# =============================================================================
# SECTION 1 - LOAD THE PREPARED DATA
# QUESTION: What data and settings did Checkpoint 2 hand over?
#   train.csv / test.csv       -> clean features + RECOVERED (+ EVENT_UNIQUE_ID for grouping)
#   modelling_config.json      -> the selected features
# The test data was split off in Checkpoint 2 and is NOT used until Section 5.
# =============================================================================
with open(os.path.join(DATA_DIR, "modelling_config.json")) as f:
    config = json.load(f)
SELECTED, CAT, NUM = config["selected_features"], config["categorical"], config["numeric"]
RANDOM_STATE = config["random_state"]

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), low_memory=False)
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), low_memory=False)
# Categories must be text (e.g. BIKE_MAKE "3G" must not become a number); missing stays NaN
for d in (train, test):
    d[CAT] = d[CAT].astype(object).where(d[CAT].notna(), np.nan)

X_train, y_train, g_train = train[SELECTED], train["RECOVERED"].values, train["EVENT_UNIQUE_ID"].values
X_test, y_test = test[SELECTED], test["RECOVERED"].values

print(f"Selected features ({len(SELECTED)}): {SELECTED}")
print(f"Train: {len(y_train):,} rows, {y_train.sum()} recovered | "
      f"Test: {len(y_test):,} rows, {y_test.sum()} recovered")

# Cross-validation folds on the TRAINING data, grouped by police report.
# Calculated once and reused by every model, so the comparison is fair.
cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
          .split(X_train, y_train, g_train))


# %% 2. Build and tune the models
# =============================================================================
# SECTION 2 - BUILD AND TUNE THE MODELS
# QUESTION: Which settings work best for each algorithm?
# Every model is one pipeline:  preprocess -> (resample) -> model
#   preprocess = fill missing values, one-hot encode, standardise (bike_features.py)
#   resample   = how we handle the imbalance (tuned like any other setting):
#                none / random oversampling / random undersampling
#   model      = the algorithm, with its own settings to try
# GridSearchCV tries every combination with 5-fold grouped cross-validation on the
# training data and keeps the best one.
# SCORING: average precision (AP) = area under the precision-recall curve.
#   It focuses on the rare RECOVERED class, unlike accuracy (99% by always saying "no").
#   A model that guesses randomly gets AP = the recovered rate (~0.008).
# =============================================================================
SAMPLERS = ["passthrough",                                  # no resampling
            RandomOverSampler(random_state=RANDOM_STATE),   # copy recovered rows
            RandomUnderSampler(random_state=RANDOM_STATE)]  # drop not-recovered rows


def make_pipeline(model):
    """preprocess -> resample -> model, as one object that can be pickled for the API."""
    return ImbPipeline([("prep", bf.build_preprocessor(CAT, NUM)),
                        ("resample", "passthrough"),
                        ("model", model)])


searches = {
    # Logistic Regression: a straight-line (linear) model of the log-odds of recovery.
    # C = how strongly we stop it from over-fitting (smaller = simpler model)
    "Logistic Regression": (
        make_pipeline(LogisticRegression(max_iter=3000)),
        {"resample": SAMPLERS,
         "model__class_weight": [None, "balanced"],
         "model__C": [0.01, 0.1, 1.0]}),

    # Decision Tree: a flow chart of yes/no questions.
    # max_depth / min_samples_leaf stop the tree from memorising the training data
    "Decision Tree": (
        make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        {"resample": ["passthrough", SAMPLERS[2]],
         "model__class_weight": [None, "balanced"],
         "model__criterion": ["gini", "entropy"],
         "model__max_depth": [3, 5, 8],
         "model__min_samples_leaf": [20, 50]}),

    # Random Forest: 200 different trees vote; usually more accurate and stable than one tree
    "Random Forest": (
        make_pipeline(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        {"resample": ["passthrough", SAMPLERS[2]],
         "model__class_weight": [None, "balanced_subsample"],
         "model__max_depth": [None, 12],
         "model__min_samples_leaf": [5, 20]}),
}

results_cv = {}
best_models = {}
for name, (pipe, grid) in searches.items():
    print(f"\nTuning {name} ...")
    gs = GridSearchCV(pipe, grid, cv=cv, scoring={"ap": "average_precision", "roc_auc": "roc_auc"},
                      refit="ap", n_jobs=1 if name == "Random Forest" else -1)
    gs.fit(X_train, y_train)
    best_models[name] = gs.best_estimator_
    i = gs.best_index_
    results_cv[name] = {"cv_average_precision": gs.cv_results_["mean_test_ap"][i],
                        "cv_roc_auc": gs.cv_results_["mean_test_roc_auc"][i],
                        "best_settings": {k: (type(v).__name__ if not isinstance(v, (str, int, float, type(None))) else v)
                                          for k, v in gs.best_params_.items()}}
    print(f"  best CV AP = {results_cv[name]['cv_average_precision']:.4f}, "
          f"CV ROC-AUC = {results_cv[name]['cv_roc_auc']:.4f}")
    print(f"  best settings: {results_cv[name]['best_settings']}")

cv_table = pd.DataFrame(results_cv).T
display(cv_table)


# %% 3. Choose a decision threshold for each model
# =============================================================================
# SECTION 3 - DECISION THRESHOLD
# QUESTION: Above what probability should we say "likely to be recovered"?
# Models give a PROBABILITY. The usual cut-off is 0.5, but with ~1% recovered bikes
# 0.5 is the wrong place: some models never reach it, others pass it too often.
# We pick the threshold with the best F1 (balance of precision and recall) using
# OUT-OF-FOLD predictions on the training data - each training row is predicted by a
# model that did not see it. The test data is still not touched.
# =============================================================================
def best_f1_threshold(y_true, proba):
    """The probability cut-off with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = np.nanargmax(f1[:-1])           # the last point has no threshold
    return float(thresholds[best]), float(f1[best])


thresholds = {}
for name, model in best_models.items():
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds[name], f1_oof = best_f1_threshold(y_train, oof)
    print(f"{name:20s} threshold = {thresholds[name]:.4f}  (out-of-fold F1 = {f1_oof:.4f})")


# %% 4. Select the best model (BEFORE looking at the test data)
# =============================================================================
# SECTION 4 - SELECT THE BEST MODEL
# QUESTION: Which model do we recommend?
# Chosen on the CROSS-VALIDATION average precision from Section 2, i.e. before the
# test data is used. Choosing after looking at test scores would make the test score
# an unfair, over-optimistic estimate.
# =============================================================================
BEST = cv_table["cv_average_precision"].astype(float).idxmax()
print(f"Recommended model (best cross-validated average precision): {BEST}")


# %% 5. Score every model on the TEST data
# =============================================================================
# SECTION 5 - MODEL SCORING ON THE TEST DATA
# QUESTION: How well does each model do on bikes it has never seen?
# Scores (for the RECOVERED class):
#   accuracy  = % of all predictions that are right (misleading here!)
#   precision = of the bikes we said "recovered", how many really were
#   recall    = of the bikes really recovered, how many we found
#   F1        = balance of precision and recall
#   ROC-AUC   = how well the model ranks recovered above not recovered (0.5 = guessing)
#   AP        = average precision (guessing = recovered rate)
# A "baseline" that always says "not recovered" is included for comparison.
# =============================================================================
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
all_models = {"Baseline (always 'not recovered')": baseline, **best_models}
thresholds["Baseline (always 'not recovered')"] = 0.5

rows, probas = [], {}
for name, model in all_models.items():
    proba = model.predict_proba(X_test)[:, 1]
    probas[name] = proba
    for label, t in [("tuned", thresholds[name]), ("0.5", 0.5)]:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"model": name, "threshold": label, "threshold_value": round(t, 4),
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred),
                     "roc_auc": roc_auc_score(y_test, proba),
                     "average_precision": average_precision_score(y_test, proba),
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp})
scores = pd.DataFrame(rows)
display(scores[scores["threshold"] == "tuned"].drop(columns="threshold").set_index("model").round(4))
print("Same models at the standard 0.5 threshold:")
display(scores[scores["threshold"] == "0.5"].drop(columns="threshold").set_index("model").round(4))
scores.to_csv(os.path.join(DATA_DIR, "model_comparison.csv"), index=False)
print(f"Recovered rate in the test data (AP of random guessing): {y_test.mean():.4f}")

# ---- confusion matrices (tuned thresholds) -----------------------------------
fig, axes = plt.subplots(1, len(all_models), figsize=(5 * len(all_models), 4.5))
for ax, (name, model) in zip(axes, all_models.items()):
    pred = (probas[name] >= thresholds[name]).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=[0, 1]),
                           display_labels=["Not recovered", "Recovered"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\n(threshold {thresholds[name]:.3f})", fontsize=11)
save("14_confusion_matrices")

# ---- ROC curves ---------------------------------------------------------------
plt.figure(figsize=(8, 7))
for name in best_models:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, probas[name]):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guessing (AUC = 0.5)")
plt.xlabel("False positive rate (not-recovered bikes wrongly flagged)")
plt.ylabel("True positive rate (recovered bikes found = recall)")
plt.title("ROC curves on the test data"); plt.legend(loc="lower right")
save("15_roc_curves")

# ---- precision-recall curves --------------------------------------------------
plt.figure(figsize=(8, 7))
for name in best_models:
    p, r, _ = precision_recall_curve(y_test, probas[name])
    plt.plot(r, p, lw=2, label=f"{name} (AP = {average_precision_score(y_test, probas[name]):.3f})")
plt.axhline(y_test.mean(), color="k", ls="--", label=f"Random guessing (AP = {y_test.mean():.3f})")
plt.xlabel("Recall (recovered bikes found)"); plt.ylabel("Precision (correct 'recovered' predictions)")
plt.title("Precision-recall curves on the test data"); plt.legend(loc="upper right")
save("16_precision_recall_curves")

# ---- score comparison bars ----------------------------------------------------
tuned = scores[scores["threshold"] == "tuned"].set_index("model")
tuned[["precision", "recall", "f1", "roc_auc", "average_precision"]].plot(kind="bar", figsize=(13, 6), rot=0)
plt.title("Model comparison on the test data (tuned thresholds)"); plt.ylabel("score")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # legend outside, so it covers no bar
save("17_model_comparison")


# %% 6. What does the model use? (feature importance)
# =============================================================================
# SECTION 6 - FEATURE IMPORTANCE
# QUESTION: Which features drive the predictions?
# Tree models report how much each column reduced impurity. One-hot columns are added
# back together so each ORIGINAL feature gets one score (e.g. all BIKE_MAKE_* columns).
# Importance shows what the model uses, NOT what causes a bike to be recovered.
# =============================================================================
def grouped_importance(pipe):
    """Tree importance summed back to the original features."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    original = []
    for n in names:
        n = n.split("__", 1)[1]                                  # drop "cat__" / "num__"
        original.append(max((f for f in SELECTED if n == f or n.startswith(f + "_")), key=len))
    return pd.Series(imp, index=original).groupby(level=0).sum().sort_values()


fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, name in zip(axes, ["Decision Tree", "Random Forest"]):
    grouped_importance(best_models[name]).plot(kind="barh", ax=ax, color="#2980b9")
    ax.set_title(f"{name}: feature importance"); ax.set_xlabel("importance (sums to 1)")
save("18_feature_importance")

# Top of the decision tree - the first questions the tree asks
dt = best_models["Decision Tree"]
plt.figure(figsize=(22, 9))
plot_tree(dt.named_steps["model"], max_depth=3, filled=True, fontsize=8, proportion=True,
          feature_names=[n.split("__", 1)[1] for n in dt.named_steps["prep"].get_feature_names_out()],
          class_names=["Not recovered", "Recovered"])
plt.title("Decision tree - first 3 levels")
save("19_decision_tree")


# %% 7. Serialise (pickle) the best model for the API
# =============================================================================
# SECTION 7 - SERIALISATION WITH PICKLE
# QUESTION: How does the Flask API get the trained model?
# pickle.dump() writes the whole fitted pipeline (cleaning settings + encoder +
# scaler + model) to backend/model/model_v1.pkl (the v1 model; the live model.pkl is version 2).
# Saved with it: the threshold, the feature list, and the test scores.
# backend/model/form_options.json lists the values the web form can offer in its drop-downs.
# =============================================================================
best_scores = tuned.loc[BEST]
bundle = {
    "model_name": BEST,
    "pipeline": best_models[BEST],
    "threshold": thresholds[BEST],
    "features": SELECTED, "categorical": CAT, "numeric": NUM,
    "test_scores": {k: float(best_scores[k]) for k in ["precision", "recall", "f1", "roc_auc", "average_precision"]},
    "trained_on": datetime.date.today().isoformat(),
    "sklearn_version": sklearn.__version__,
}
MODEL_PATH = os.path.join(API_DIR, "model_v1.pkl")
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)
print(f"Saved {BEST} to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")

# Drop-down values for the web form: every category value seen at least 30 times in training
form_options = {c: train[c].value_counts().loc[lambda s: s >= 30].index.tolist() for c in CAT}
with open(os.path.join(API_DIR, "form_options.json"), "w") as f:
    json.dump(form_options, f, indent=1)

# The test police reports, so teammates can score THEIR models on exactly the same rows
pd.Series(sorted(set(test["EVENT_UNIQUE_ID"])), name="EVENT_UNIQUE_ID").to_csv(
    os.path.join(DATA_DIR, "test_event_ids.csv"), index=False)


# %% 8. Deserialise and test - the same steps the API will use
# =============================================================================
# SECTION 8 - DESERIALISATION CHECK
# QUESTION: Does the saved model load and give the same answers?
# pickle.load() reads the model back, then we predict 5 ORIGINAL test rows
# (raw police columns, never used in training) exactly as the API will:
#   raw values -> bike_features.clean_features() -> pipeline -> probability -> threshold
# =============================================================================
with open(MODEL_PATH, "rb") as f:
    loaded = pickle.load(f)

raw_test = pd.read_csv(os.path.join(DATA_DIR, "test_raw.csv"), low_memory=False)
sample = pd.concat([raw_test[raw_test["STATUS"] == "RECOVERED"].head(2),
                    raw_test[raw_test["STATUS"] != "RECOVERED"].head(3)])
features = bf.clean_features(sample)[loaded["features"]]
p = loaded["pipeline"].predict_proba(features)[:, 1]
check = sample[["EVENT_UNIQUE_ID", "BIKE_MAKE", "BIKE_TYPE", "BIKE_COST", "STATUS"]].copy()
check["probability_recovered"] = p.round(4)
check["prediction"] = np.where(p >= loaded["threshold"], "LIKELY RECOVERED", "UNLIKELY")
display(check)

# The reloaded model must give exactly the same probabilities as the one in memory
same = np.allclose(p, best_models[BEST].predict_proba(features)[:, 1])
print("Reloaded model gives identical predictions:", same)


# %% 9. Key findings
# =============================================================================
# SECTION 9 - KEY FINDINGS (for the report / slides)
# =============================================================================
b = tuned.loc[BEST]
print("KEY FINDINGS - MODEL BUILDING AND EVALUATION")
print(f"1. Three models tuned with grouped 5-fold cross-validation: {', '.join(best_models)}.")
print(f"2. Recommended model: {BEST} (best cross-validated average precision "
      f"{float(cv_table.loc[BEST, 'cv_average_precision']):.4f}).")
print(f"3. On the unseen test data: ROC-AUC {b['roc_auc']:.3f}, AP {b['average_precision']:.4f} "
      f"({b['average_precision'] / y_test.mean():.1f}x random guessing).")
print(f"4. At threshold {thresholds[BEST]:.3f} it finds {int(b['TP'])} of {int(y_test.sum())} recovered bikes "
      f"(recall {b['recall']:.1%}) with {int(b['FP'])} false alarms (precision {b['precision']:.1%}).")
print(f"5. The baseline is {tuned.iloc[0]['accuracy']:.1%} accurate but finds 0 recovered bikes "
      "-> accuracy is the wrong measure for this problem.")
print("6. Recovery is hard to predict from the report alone: the models rank bikes better than chance, "
      "but individual predictions are unreliable.")
