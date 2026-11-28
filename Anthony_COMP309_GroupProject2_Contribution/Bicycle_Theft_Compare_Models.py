# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
MODEL SCORING, EVALUATION AND COMPARISON (whole group)

HOW TO RUN: after Bicycle_Theft_Data_Prep.py and all 5 student model files have been run,
press F5 here. It works with however many student models have been run so far.

WHAT THIS FILE DOES
    1. Collects every student's test results
    2. Compares them: score table, bar chart, ROC curves on one chart, confusion matrices
    3. Picks and recommends the best model
    4. Saves it as best_model.pkl (pickle) for the Flask API, and checks it loads back correctly

WHICH SCORE DO WE USE TO PICK THE BEST MODEL?
    Accuracy is useless here: a model that always says "stolen" gets 99% accuracy.
    We rank by ROC-AUC: how well the model RANKS bikes from most to least likely
    to be recovered (0.5 = random guessing, 1.0 = perfect). It doesn't depend on
    the 0.5 cut-off, which suits an app that shows a LIKELIHOOD to the user.
"""

# %% 1. Collect every student's results
import os
import glob
import json
import pickle
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay

try:
    from IPython.display import display
except ImportError:
    display = print

try:
    FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:
    FOLDER = os.getcwd()
FIG_DIR = os.path.join(FOLDER, "figures")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

with open(os.path.join(FOLDER, "prepared", "prepared_data.pkl"), "rb") as f:
    P = pickle.load(f)
y_test = P["y_test"]

results = {}
for path in sorted(glob.glob(os.path.join(FOLDER, "results", "*.pkl"))):
    with open(path, "rb") as f:
        r = pickle.load(f)
    results[r["scores"]["model"]] = r
if not results:
    raise FileNotFoundError("No results yet - run the student model files first.")
print(f"Found {len(results)} models:", list(results))

# %% 2. Score table
table = pd.DataFrame([r["scores"] for r in results.values()]).set_index("model")
table = table[["student", "roc_auc", "cv_roc_auc", "recall", "precision", "f1", "accuracy"]]
table = table.sort_values("roc_auc", ascending=False)
table["best_settings"] = [results[m]["best_params"] for m in table.index]
print("All scores are on the TEST set (8,040 real thefts, 80 recovered), except cv_roc_auc.")
display(table.round(4))
table.round(4).to_csv(os.path.join(FOLDER, "results", "model_comparison.csv"))

# Bar chart of the main scores
metrics = ["roc_auc", "recall", "precision", "f1"]
fig, ax = plt.subplots(figsize=(12, 5))
table[metrics].plot(kind="bar", ax=ax, width=0.8, rot=0,
                    color=["#2980b9", "#27ae60", "#e67e22", "#8e44ad"])
ax.set_title("Model comparison on the test set", fontweight="bold")
ax.set_ylabel("Score (higher is better)"); ax.set_xlabel(""); ax.set_ylim(0, 1)
ax.legend(["ROC-AUC", "Recall (recovered bikes found)", "Precision", "F1"], loc="upper right")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m10_comparison_scores.png"), bbox_inches="tight"); plt.show()

# %% 3. ROC curves of every model on one chart
fig, ax = plt.subplots(figsize=(8, 7))
colours = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b"]
for colour, m in zip(colours, table.index):
    fpr, tpr, _ = roc_curve(y_test, results[m]["y_proba"])
    ax.plot(fpr, tpr, lw=2, color=colour, label=f"{m} (AUC = {table.loc[m, 'roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.500)")
ax.set_xlabel("False positive rate (stolen bikes wrongly flagged)")
ax.set_ylabel("True positive rate (recovered bikes found)")
ax.set_title("ROC curves - all models", fontweight="bold"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m11_comparison_roc.png"), bbox_inches="tight"); plt.show()

# %% 4. Confusion matrices side by side
n = len(table)
fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2))
axes = np.atleast_1d(axes)
for ax, m in zip(axes, table.index):
    ConfusionMatrixDisplay(confusion_matrix(y_test, results[m]["y_pred"]),
                           display_labels=["Stolen", "Recovered"]).plot(
        ax=ax, cmap="Blues", values_format=",", colorbar=False)
    ax.set_title(m, fontweight="bold"); ax.grid(False)
plt.suptitle("Confusion matrices on the test set (rows = actual, columns = predicted)", fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m12_comparison_confusion.png"), bbox_inches="tight"); plt.show()

# %% 5. Pick and recommend the best model
best_name = table.index[0]
best = table.loc[best_name]
print(f"BEST MODEL: {best_name} ({best['student']})")
print(f"  ROC-AUC {best['roc_auc']:.3f} on the test set (cross-validation {best['cv_roc_auc']:.3f})")
print(f"  At the default 0.5 cut-off: recall {best['recall']:.1%}, precision {best['precision']:.1%}")
print("\nHOW TO READ THE TRADE-OFF:")
for m in table.index:
    cm = confusion_matrix(y_test, results[m]["y_pred"])
    print(f"  {m:20s} finds {cm[1, 1]:2d} of {cm[1].sum()} recovered bikes, with {cm[0, 1]:,} false alarms")
print("Models with high recall flag many bikes (lots of false alarms); models with high precision flag few.")
print("Because the app shows a LIKELIHOOD, we rank by ROC-AUC and show the probability, not just yes/no.")

# %% 6. Save the best model for the Flask API and test it loads back (serialization)
slug = best_name.lower().replace(" ", "_")
best_path = os.path.join(FOLDER, "best_model.pkl")
shutil.copy(os.path.join(FOLDER, "models", f"{slug}.pkl"), best_path)

# Deserialization test: load the pickle like the Flask API will, and predict RAW test rows.
# The pickle contains the preprocessor too, so it takes the original columns (no manual encoding).
with open(best_path, "rb") as f:
    loaded = pickle.load(f)
sample = P["X_test"].head(5)
check = sample.copy()
check["prob_recovered"] = loaded.predict_proba(sample)[:, 1].round(3)
check["prediction"] = np.where(loaded.predict(sample) == 1, "Likely returned", "Not likely returned")
check["actual"] = np.where(y_test.head(5).values == 1, "Recovered", "Stolen")
print(f"\nSaved {best_path} and loaded it back - predictions on 5 raw test rows:")
display(check[["PREMISES_TYPE", "BIKE_TYPE", "BIKE_COST", "REPORT_DELAY_DAYS", "prob_recovered", "prediction", "actual"]])

# Save the model's input columns and one example request - useful for Flask and POSTMAN
example = P["X_test"].iloc[0].to_dict()
example = {k: (None if pd.isna(v) else (round(v.item(), 4) if hasattr(v, "item") else v)) for k, v in example.items()}
with open(os.path.join(FOLDER, "model_columns.json"), "w") as f:
    json.dump({"features": P["FEATURES"], "best_model": best_name, "example_request": example}, f, indent=2)
print("Saved model_columns.json (input columns + an example request for POSTMAN)")
