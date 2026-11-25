# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT: PREDICTIVE MODEL BUILDING + MODEL SCORING AND EVALUATION

GOAL
    Predict whether a stolen bike is RECOVERED (1) or NOT recovered (0).

WHAT THIS FILE DOES
    1. Predictive model building  - Logistic Regression and Decision Tree (scikit-learn)
    2. Model scoring / evaluation - scores, confusion matrices and ROC curves
    3. Select and recommend the best model

NOTE ON DATA PREPARATION
    The full data-modelling checkpoint (cleaning, feature selection, imbalance handling) is a
    separate part of the project. To be able to build the models, this file contains a SIMPLE
    version of that preparation (section 1). When the team's final data-modelling code is ready,
    replace section 1 with it - sections 2 to 5 will not need to change.
"""

# =============================================================================
# SETUP
# =============================================================================
import os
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

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay)

RANDOM_STATE = 42   # fixed seed so everybody gets the same split and the same results

# Project root = parent of the "src" folder this script is in
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()

DATA_DIR = os.path.join(FOLDER, "data")      # the downloaded CSV lives in the "data" folder
csv_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")] if os.path.isdir(DATA_DIR) else []
if not csv_files:
    raise FileNotFoundError(f"No CSV file in {DATA_DIR} - put the downloaded dataset in the \"data\" folder.")
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
CSV_PATH = os.path.join(DATA_DIR, (bike_files or csv_files)[0])
print("Using:", CSV_PATH)

FIG_DIR = os.path.join(FOLDER, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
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


# %% 1. Prepare the data (simple version)
# =============================================================================
# SECTION 1 - PREPARE THE DATA
# Load the CSV, build the target, choose the features and split into train / test.
# =============================================================================
df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.upper()
df = df[df["OCC_YEAR"] >= 2014].copy()          # a few rows have impossible old dates

# TARGET: 1 = RECOVERED, 0 = not recovered.  ASSUMPTION: UNKNOWN counts as not recovered.
df["RECOVERED"] = (df["STATUS"].astype(str).str.upper() == "RECOVERED").astype(int)

# Hidden missing values -> real missing values (the imputer fills them later)
df.loc[df["BIKE_COST"] <= 0, "BIKE_COST"] = np.nan                  # $0 / negative cost = unknown
bad_loc = ~(df["LAT_WGS84"].between(43.5, 44) & df["LONG_WGS84"].between(-79.7, -79.1))
df.loc[bad_loc, ["LAT_WGS84", "LONG_WGS84"]] = np.nan               # 0 / wrong coordinates
df["BIKE_MAKE"] = df["BIKE_MAKE"].replace({"UNKNOWN MAKE": np.nan, "UNKNOWN": np.nan})

NUMERIC = ["OCC_YEAR", "OCC_HOUR", "BIKE_SPEED", "BIKE_COST", "LAT_WGS84", "LONG_WGS84"]
CATEGORICAL = ["OCC_MONTH", "OCC_DOW", "PREMISES_TYPE", "BIKE_TYPE", "BIKE_MAKE",
               "BIKE_COLOUR", "NEIGHBOURHOOD_158", "DIVISION"]

# NOT used as features:
#   STATUS / RECOVERED   -> the target itself
#   PRIMARY_OFFENCE      -> target leakage (e.g. "PROPERTY - FOUND" only appears for found bikes)
#   IDs, full dates, REPORT_* columns, HOOD_*/x/y -> identifiers or duplicates of other columns

X = df[NUMERIC + CATEGORICAL].copy()
for col in CATEGORICAL:                           # missing text -> its own "MISSING" category
    X[col] = X[col].astype("object").where(X[col].notna(), "MISSING").astype(str)
y = df["RECOVERED"]

# 80% train / 20% test. stratify=y keeps the same recovered % (~1%) in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_train):,} rows ({y_train.sum()} recovered)   "
      f"Test: {len(X_test):,} rows ({y_test.sum()} recovered)")

# Preprocessing used inside both models. It is fitted on the TRAIN data only (no leakage):
#   numbers -> fill missing with the median, then standardise (mean 0, std 1)
#   text    -> one-hot encode; categories with < 50 rows are grouped as "infrequent"
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CATEGORICAL),
])


# %% 2. Build the models
# =============================================================================
# SECTION 2 - PREDICTIVE MODEL BUILDING
# Two classifiers (the minimum required). Both use class_weight="balanced": only ~1% of
# bikes are recovered, so the rare class is given a much higher weight - otherwise a model
# could score 99% accuracy by always predicting "not recovered".
# Hyper-parameters are chosen with 5-fold cross-validation on the TRAIN data only,
# optimising ROC AUC (a score that is not fooled by class imbalance).
# =============================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

candidates = {
    "Logistic Regression": (
        Pipeline([("prep", preprocess),
                  ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                               random_state=RANDOM_STATE))]),
        {"model__C": [0.001, 0.01, 0.1, 1]}),   # C = inverse regularisation strength
    "Decision Tree": (
        Pipeline([("prep", preprocess),
                  ("model", DecisionTreeClassifier(class_weight="balanced",
                                                   random_state=RANDOM_STATE))]),
        {"model__max_depth": [3, 5, 8, 12],
         "model__min_samples_leaf": [20, 50, 100]}),   # limits depth -> avoids over-fitting
}

fitted = {}
for name, (pipe, grid) in candidates.items():
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    fitted[name] = search.best_estimator_
    print(f"\n{name}: best settings = {search.best_params_}   (cross-validated ROC AUC = {search.best_score_:.3f})")


# %% 3. Score the models
# =============================================================================
# SECTION 3 - MODEL SCORING (on the TEST data, which the models have never seen)
# With ~1% recovered bikes, ACCURACY IS MISLEADING, so we also report:
#   Precision = of the bikes predicted "recovered", how many really were
#   Recall    = of the bikes that really were recovered, how many we found
#   F1        = balance between precision and recall
#   ROC AUC   = ability to rank recovered bikes above not-recovered ones (0.5 = guessing, 1 = perfect)
#   PR AUC    = average precision; the more honest curve score for a rare class
# =============================================================================
rows, probs, preds = [], {}, {}
for name, model in fitted.items():
    probs[name] = model.predict_proba(X_test)[:, 1]
    preds[name] = model.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds[name]),
        "Precision": precision_score(y_test, preds[name], zero_division=0),
        "Recall": recall_score(y_test, preds[name]),
        "F1": f1_score(y_test, preds[name]),
        "ROC AUC": roc_auc_score(y_test, probs[name]),
        "PR AUC": average_precision_score(y_test, probs[name]),
    })
scores = pd.DataFrame(rows).set_index("Model").round(3)
print("\n=== TEST-SET SCORES ===")
print(scores)
scores.to_csv(os.path.join(FIG_DIR, "model_scores.csv"))

# Baseline for comparison: always predicting "not recovered"
print(f"\nBaseline (always 'not recovered') accuracy = {1 - y_test.mean():.3f}  <- why accuracy alone is not useful")

# Bar chart of the main scores
ax = scores[["Precision", "Recall", "F1", "ROC AUC", "PR AUC"]].T.plot(
    kind="bar", figsize=(9, 5), color=["#2a78d6", "#eb6834"], rot=0)
ax.set_title("Model scores on the test data", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", padding=2)
sns.despine()
save("10_model_scores")


# %% 4. Confusion matrices and ROC curves
# =============================================================================
# SECTION 4 - CONFUSION MATRICES AND ROC CURVES
# Confusion matrix: rows = what really happened, columns = what the model predicted.
# ROC curve: each point is a different probability cut-off; the higher / further left the
# curve, the better. The dotted diagonal is random guessing.
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name in zip(axes, fitted):
    ConfusionMatrixDisplay(confusion_matrix(y_test, preds[name]),
                           display_labels=["Not recovered", "Recovered"]).plot(
        ax=ax, cmap="Blues", values_format=",d", colorbar=False)
    tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
    ax.set_title(f"{name}\nfound {tp} of {tp + fn} recovered bikes, {fp:,} false alarms")
    ax.grid(False)
save("11_confusion_matrices")

plt.figure(figsize=(7, 6))
for name, colour in zip(fitted, ["#2a78d6", "#eb6834"]):
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    plt.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (AUC = {scores.loc[name, 'ROC AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k:", label="Random guessing (AUC = 0.500)")
plt.xlabel("False positive rate (not-recovered bikes wrongly flagged)")
plt.ylabel("True positive rate (recovered bikes found)")
plt.title("ROC curves on the test data", fontsize=14, fontweight="bold")
plt.legend(loc="lower right")
save("12_roc_curves")

# What did each model learn? (top 10 features)
feature_names = fitted["Logistic Regression"].named_steps["prep"].get_feature_names_out()
coef = pd.Series(fitted["Logistic Regression"].named_steps["model"].coef_[0], index=feature_names)
imp = pd.Series(fitted["Decision Tree"].named_steps["model"].feature_importances_, index=feature_names)
print("\nLogistic Regression - 10 strongest features (positive = more likely recovered):")
print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(10).round(3))
print("\nDecision Tree - 10 most important features:")
print(imp.sort_values(ascending=False).head(10).round(3))


# %% 5. Recommend the best model
# =============================================================================
# SECTION 5 - SELECT AND RECOMMEND THE BEST MODEL
# Because the classes are so imbalanced we choose by ROC AUC (ties broken by PR AUC),
# not by accuracy.
# =============================================================================
best = scores.sort_values(["ROC AUC", "PR AUC"], ascending=False).index[0]
other = [m for m in scores.index if m != best][0]
print("\n=== RECOMMENDATION ===")
print(f"Best model: {best}")
print(f"  ROC AUC {scores.loc[best, 'ROC AUC']:.3f} vs {scores.loc[other, 'ROC AUC']:.3f} for {other}; "
      f"recall {scores.loc[best, 'Recall']:.3f}, precision {scores.loc[best, 'Precision']:.3f}, "
      f"PR AUC {scores.loc[best, 'PR AUC']:.3f}.")
print("Remember: recovery is rare (~1%), so even the best model gives only a modest likelihood estimate.")


# %% 6. Export for the web app / API
# =============================================================================
# SECTION 6 - EXPORT FOR THE WEB APP AND THE API
# Everything the web app shows about the models comes from here (no typed-in numbers):
#   outputs/model_results.json -> scores, confusion matrices, ROC curves, top features, recommendation
#   outputs/model.pkl          -> the recommended model, saved with pickle, used by /api/predict
#   outputs/form_options.json  -> the choices for the "Predict" form (taken from the training data)
# =============================================================================
import json
import pickle

OUT_DIR = os.path.join(FOLDER, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def roc_points(y_true, p, n=120):
    """ROC curve as a short list of points (the full curve has thousands)."""
    fpr, tpr, _ = roc_curve(y_true, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in idx]


def top_features(series, n=10, by_abs=False):
    s = series.reindex(series.abs().sort_values(ascending=False).index) if by_abs \
        else series.sort_values(ascending=False)
    return [{"name": k.replace("cat__", "").replace("num__", ""), "value": float(v)}
            for k, v in s.head(n).items()]


results = {
    "best_model": best,
    "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
              "train_recovered": int(y_train.sum()), "test_recovered": int(y_test.sum())},
    "baseline_accuracy": float(1 - y_test.mean()),
    "models": {},
}
for name in fitted:
    tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
    results["models"][name] = {
        "scores": {k: float(v) for k, v in scores.loc[name].items()},
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc": roc_points(y_test, probs[name]),
    }
results["models"]["Logistic Regression"]["top_features"] = top_features(coef, by_abs=True)
results["models"]["Decision Tree"]["top_features"] = top_features(imp)
with open(os.path.join(OUT_DIR, "model_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f)

# Save the recommended model (the whole pipeline: preprocessing + classifier)
with open(os.path.join(OUT_DIR, "model.pkl"), "wb") as f:
    pickle.dump(fitted[best], f)

# Choices for the prediction form: the most common values of each text column
options = {"categorical": {c: X_train[c].value_counts().head(60).index.tolist() for c in CATEGORICAL},
           "numeric": {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                           "median": float(X_train[c].median())} for c in NUMERIC},
           "features": NUMERIC + CATEGORICAL}
with open(os.path.join(OUT_DIR, "form_options.json"), "w", encoding="utf-8") as f:
    json.dump(options, f)
print(f"Saved web-app data and the '{best}' model (pickle) in outputs/")
