# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
STUDENT 4: ______________________   MODEL: K-NEAREST NEIGHBOURS (KNN)

HOW TO RUN: run Bicycle_Theft_Data_Prep.py once first, then press F5 here.
(This one takes a few minutes - KNN compares every test bike with every training bike.)

HOW KNN WORKS (in plain words)
    It doesn't really "learn" - it remembers all training bikes. For a new theft it
    finds the K most similar past thefts (closest in distance, using all features)
    and lets them vote: if most of them were recovered, it predicts "recovered".
    This is why we SCALED the numbers in the data prep - otherwise bike cost
    (in thousands) would swamp the hour of day (0-23) in the distance.
    + Very simple idea, no assumptions about the shape of the data
    - Slow to predict on big data; struggles when there are many features

SETTINGS WE TUNE
    n_neighbors - how many neighbours vote (K)
    weights     - "uniform" = every neighbour counts the same, "distance" = closer ones count more
"""

# %% 1. Load the prepared (cleaned + balanced) data
import os
from model_utils import load_prepared, tune, train_final, evaluate, display, FIG_DIR
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

STUDENT = "Student 4"
P = load_prepared()

# %% 2. Tune the settings with 5-fold cross-validation
model = KNeighborsClassifier(n_jobs=-1)
param_grid = {"n_neighbors": [15, 51, 101],
              "weights": ["uniform", "distance"]}
best, cv_auc, cv_table = tune(model, param_grid, P)

# %% 3. Train the final model on the balanced training set
final = train_final(model, best, P)

# %% 4. Test it: scores, confusion matrix, ROC curve (and save with pickle)
scores = evaluate(final, P, "KNN", STUDENT, best, cv_auc)

# %% 5. How does K change the result? (cross-validation score for each K tried)
# KNN has no feature importance - instead we show how the number of neighbours matters.
# Small K = follows individual bikes closely (can overfit); large K = smoother, more general.
cv_table["K"] = cv_table["params"].apply(lambda d: d["n_neighbors"])
cv_table["weights"] = cv_table["params"].apply(lambda d: d["weights"])
fig, ax = plt.subplots(figsize=(9, 4.5))
for w, colour in [("uniform", "#2980b9"), ("distance", "#e67e22")]:
    part = cv_table[cv_table["weights"] == w].sort_values("K")
    ax.plot(part["K"], part["cv_roc_auc"], marker="o", lw=2, color=colour, label=f"weights = {w}")
ax.set_xlabel("K (number of neighbours)"); ax.set_ylabel("Cross-validation ROC-AUC")
ax.set_title("KNN - effect of K on ROC-AUC"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_knn_k_values.png"), bbox_inches="tight"); plt.show()
