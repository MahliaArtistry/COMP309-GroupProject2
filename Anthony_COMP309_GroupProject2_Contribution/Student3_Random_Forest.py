# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
STUDENT 3: ______________________   MODEL: RANDOM FOREST

HOW TO RUN: run Bicycle_Theft_Data_Prep.py once first, then press F5 here.
(This one takes a few minutes - it trains many trees.)

HOW A RANDOM FOREST WORKS (in plain words)
    It builds MANY decision trees (e.g. 200). Each tree sees a random sample of the
    rows and a random subset of the features at each question, so every tree is a bit
    different. To predict, all trees vote and the majority wins.
    + Much more accurate and stable than one tree; hard to overfit
    - Slower, and harder to explain than a single tree

SETTINGS WE TUNE
    n_estimators      - number of trees
    max_depth         - how deep each tree can go
    min_samples_leaf  - smallest group allowed at the end of a branch
"""

# %% 1. Load the prepared (cleaned + balanced) data
import os
from model_utils import load_prepared, tune, train_final, evaluate, display, FIG_DIR
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

STUDENT = "Student 3"
P = load_prepared()

# %% 2. Tune the settings with 5-fold cross-validation
model = RandomForestClassifier(random_state=42, n_jobs=-1)
param_grid = {"n_estimators": [200],
              "max_depth": [10, 20],
              "min_samples_leaf": [5, 20]}
best, cv_auc, cv_table = tune(model, param_grid, P)

# %% 3. Train the final model on the balanced training set
final = train_final(model, best, P)

# %% 4. Test it: scores, confusion matrix, ROC curve (and save with pickle)
scores = evaluate(final, P, "Random Forest", STUDENT, best, cv_auc)

# %% 5. What did the model learn? (feature importance averaged over all trees)
imp = pd.Series(final.feature_importances_, index=P["feature_names"]).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 5))
imp.sort_values().plot(kind="barh", color="#27ae60", ax=ax)
ax.set_title("Random Forest - most important features"); ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_random_forest_importance.png"), bbox_inches="tight"); plt.show()
display(imp.round(4).to_frame("importance"))
