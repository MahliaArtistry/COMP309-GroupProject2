# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - shared helper functions for the 5 student model files.

Every student model uses the SAME steps, so the comparison is fair:
    1. load_prepared()  - load the cleaned, split and balanced data (from Bicycle_Theft_Data_Prep.py)
    2. tune()           - find the best settings with 5-fold cross-validation (GridSearchCV)
    3. train_final()    - train the model on the BALANCED training set
    4. evaluate()       - test on the untouched test set: scores, confusion matrix, ROC curve,
                          then save the model with pickle (for the Flask API) and the results
                          (for Bicycle_Theft_Compare_Models.py)
You don't need to run this file - the model files import it.
"""
import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             classification_report)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn import FunctionSampler

try:
    from IPython.display import display
except ImportError:
    display = print

try:
    FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:
    FOLDER = os.getcwd()

PREP_FILE = os.path.join(FOLDER, "prepared", "prepared_data.pkl")
FIG_DIR = os.path.join(FOLDER, "figures")
MODEL_DIR = os.path.join(FOLDER, "models")
RESULT_DIR = os.path.join(FOLDER, "results")
for d in (FIG_DIR, MODEL_DIR, RESULT_DIR):
    os.makedirs(d, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)


def make_preprocessor(numeric, skewed, categorical):
    """
    The data transformation steps (used by the data prep AND the feature/balancing tests):
      numbers        : fill missing with the median -> scale (mean 0, std 1)
      skewed numbers : fill missing with the median -> log(1 + x) -> scale
      categories     : fill missing with "MISSING" -> one-hot encode (max 15 values per column,
                       rare ones grouped as "infrequent", never-seen values ignored)
    Output columns are always in this order: numbers, skewed numbers, then one-hot columns.
    """
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), numeric))
    if skewed:
        parts.append(("skew", Pipeline([("impute", SimpleImputer(strategy="median")),
                                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                        ("scale", StandardScaler())]), skewed))
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                max_categories=15, sparse_output=False))]),
                      categorical))
    return ColumnTransformer(parts)


def smote_balance_after(X, y, n_numeric, random_state=RANDOM_STATE):
    """Same as smote_balance, for when we only know that the first n_numeric columns are numbers
    and everything after them is one-hot (used inside cross-validation pipelines)."""
    mask = np.arange(np.asarray(X).shape[1]) >= n_numeric
    return smote_balance(X, y, mask, random_state)


def smote_balance(X, y, onehot_mask, random_state=RANDOM_STATE):
    """
    Balance the classes with SMOTE, then round the one-hot (category) columns back to 0 or 1.
    WHY: SMOTE makes a fake row by blending two real rows, e.g. 30% "Trek" + 70% "Giant".
    Real bikes are always 0 or 1, so without rounding the trees learn to spot the FAKE rows
    (value 0.3) instead of real patterns. Rounding turns it into a normal bike ("Giant").
    """
    X_bal, y_bal = SMOTE(random_state=random_state).fit_resample(X, y)
    X_bal = np.asarray(X_bal, dtype=float).copy()
    X_bal[:, onehot_mask] = np.round(X_bal[:, onehot_mask])
    return X_bal, np.asarray(y_bal)


def onehot_columns(feature_names):
    """True for the one-hot category columns (their names start with 'cat__')."""
    return np.array([str(n).startswith("cat__") for n in feature_names])


def load_prepared():
    """Load the data prepared by Bicycle_Theft_Data_Prep.py."""
    if not os.path.exists(PREP_FILE):
        raise FileNotFoundError("Run Bicycle_Theft_Data_Prep.py first - it creates prepared/prepared_data.pkl")
    with open(PREP_FILE, "rb") as f:
        P = pickle.load(f)
    print(f"Training rows (balanced with SMOTE): {len(P['y_train_bal']):,}   "
          f"Test rows (real, not balanced): {len(P['y_test']):,}")
    return P


def tune(model, param_grid, P, cv_folds=5):
    """
    Try every combination in param_grid with 5-fold cross-validation and keep the best.
    SMOTE is applied INSIDE each fold (imblearn pipeline): the fold used for checking
    only ever contains real rows, so the scores are honest.
    Scoring = ROC-AUC, because accuracy is meaningless with ~1% recovered bikes.
    """
    balancer = FunctionSampler(func=smote_balance, validate=False,
                               kw_args={"onehot_mask": onehot_columns(P["feature_names"])})
    pipe = ImbPipeline([("smote", balancer), ("model", model)])
    grid = {f"model__{k}": v for k, v in param_grid.items()}
    search = GridSearchCV(pipe, grid, scoring="roc_auc", n_jobs=-1, refit=False,
                          cv=StratifiedKFold(cv_folds, shuffle=True, random_state=RANDOM_STATE))
    t = time.time()
    search.fit(P["X_train_prep"], P["y_train"])
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    results = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    results["params"] = results["params"].apply(lambda d: {k.replace("model__", ""): v for k, v in d.items()})
    results = results.sort_values("mean_test_score", ascending=False).rename(
        columns={"mean_test_score": "cv_roc_auc", "std_test_score": "cv_std"})
    print(f"Tried {len(results)} settings in {time.time() - t:.0f}s")
    display(results.head(5).round(4))
    print("Best settings:", best, f"(cross-validation ROC-AUC = {search.best_score_:.4f})")
    return best, search.best_score_, results


def train_final(model, best_params, P):
    """Train the model with the best settings on the full BALANCED training set."""
    final = clone(model).set_params(**best_params)
    t = time.time()
    final.fit(P["X_train_bal"], P["y_train_bal"])
    print(f"Trained on {len(P['y_train_bal']):,} balanced rows in {time.time() - t:.1f}s")
    return final


def evaluate(model, P, name, student, best_params, cv_auc):
    """
    Test the model on the TEST set it has never seen (real ~1% recovered rate).
    Prints the scores, draws the confusion matrix and ROC curve, and saves:
      models/<name>.pkl  - preprocessor + model in one pipeline (pickle) -> used by the Flask API
      results/<name>.pkl - scores and predictions -> used by the comparison file
    """
    X_test, y_test = P["X_test_prep"], P["y_test"]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    scores = {
        "model": name, "student": student,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "cv_roc_auc": cv_auc,
    }
    print(f"\n===== {name} - results on the TEST set =====")
    display(pd.Series(scores).drop(["model", "student"]).astype(float).round(4).to_frame("score"))
    print(classification_report(y_test, y_pred, target_names=["Stolen (0)", "Recovered (1)"], digits=3))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"Found {tp} of {tp + fn} recovered bikes (recall), with {fp:,} false alarms out of {tn + fp:,} stolen bikes.")

    # Confusion matrix + ROC curve side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Stolen", "Recovered"],
                                            cmap="Blues", values_format=",", ax=axes[0], colorbar=False)
    axes[0].set_title(f"{name} - confusion matrix", fontweight="bold")
    axes[0].grid(False)
    fpr, tpr, _ = roc_curve(y_test, y_proba)        # drawn by hand so it works on any sklearn version
    axes[1].plot(fpr, tpr, color="#2980b9", lw=2, label=f"{name} (AUC = {scores['roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.50)")
    axes[1].set_xlabel("False positive rate (stolen bikes wrongly flagged)")
    axes[1].set_ylabel("True positive rate (recovered bikes found)")
    axes[1].set_title(f"{name} - ROC curve", fontweight="bold"); axes[1].legend(loc="lower right")
    slug = name.lower().replace(" ", "_")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"m_{slug}.png"), bbox_inches="tight")
    plt.show()

    # Save the deployable model: preprocessor + trained model in ONE pipeline (serialization)
    deploy = Pipeline([("preprocessor", P["preprocessor"]), ("model", model)])
    with open(os.path.join(MODEL_DIR, f"{slug}.pkl"), "wb") as f:
        pickle.dump(deploy, f)
    with open(os.path.join(RESULT_DIR, f"{slug}.pkl"), "wb") as f:
        pickle.dump({"scores": scores, "best_params": best_params, "y_pred": y_pred, "y_proba": y_proba}, f)
    print(f"Saved models/{slug}.pkl and results/{slug}.pkl")
    return scores
