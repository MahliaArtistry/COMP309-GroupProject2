# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
STUDENT 1: ______________________   MODEL: LOGISTIC REGRESSION  (required by the project)

HOW TO RUN: run Bicycle_Theft_Data_Prep.py once first, then press F5 here.

HOW LOGISTIC REGRESSION WORKS (in plain words)
    It gives every feature a weight (coefficient). For a new theft it adds up
    weight x value for all features and squashes the total into a probability
    between 0 and 1 with the S-shaped "sigmoid" curve. Above 0.5 -> "recovered".
    + Simple, fast, and easy to explain (each weight shows a feature's effect)
    - Can only draw straight-line boundaries, so it misses combinations of features

SETTINGS WE TUNE
    C       - how strongly we stop the weights from getting too big (smaller C = simpler model)
"""

# %% 1. Load the prepared (cleaned + balanced) data
import os
from model_utils import load_prepared, tune, train_final, evaluate, display, FIG_DIR
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

STUDENT = "Student 1"
P = load_prepared()

# %% 2. Tune the settings with 5-fold cross-validation
model = LogisticRegression(max_iter=2000, solver="lbfgs")
param_grid = {"C": [0.001, 0.01, 0.1, 1, 10]}
best, cv_auc, cv_table = tune(model, param_grid, P)

# %% 3. Train the final model on the balanced training set
final = train_final(model, best, P)

# %% 4. Test it: scores, confusion matrix, ROC curve (and save with pickle)
scores = evaluate(final, P, "Logistic Regression", STUDENT, best, cv_auc)

# %% 5. What did the model learn? (coefficients)
# Positive weight = makes recovery MORE likely, negative = LESS likely.
# Numbers are scaled, so the weights can be compared with each other.
coef = pd.Series(final.coef_[0], index=P["feature_names"]).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top.index, top.values, color=["#c0392b" if v < 0 else "#27ae60" for v in top.values])
ax.set_title("Logistic Regression - strongest weights (green = more likely recovered)")
ax.set_xlabel("Coefficient")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_logistic_regression_weights.png"), bbox_inches="tight"); plt.show()
display(top.round(3).to_frame("coefficient"))
