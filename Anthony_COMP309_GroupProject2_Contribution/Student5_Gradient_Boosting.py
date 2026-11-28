# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
STUDENT 5: ______________________   MODEL: GRADIENT BOOSTING (HistGradientBoosting)

HOW TO RUN: run Bicycle_Theft_Data_Prep.py once first, then press F5 here.

HOW GRADIENT BOOSTING WORKS (in plain words)
    Like a random forest it uses many small trees, but they are built ONE AFTER ANOTHER.
    Each new tree focuses on the bikes the previous trees got wrong, and fixes a bit
    of their mistakes. The final prediction adds up all the trees.
    (HistGradientBoosting is scikit-learn's fast version: it groups numbers into bins first.)
    + Often the most accurate model on table data like ours
    - More settings to tune, and can overfit if it runs too long

SETTINGS WE TUNE
    learning_rate - how big a correction each new tree makes
    max_depth     - how deep each small tree is
    max_iter      - how many trees in total
"""

# %% 1. Load the prepared (cleaned + balanced) data
import os
from model_utils import load_prepared, tune, train_final, evaluate, display, FIG_DIR
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

STUDENT = "Student 5"
P = load_prepared()

# %% 2. Tune the settings with 5-fold cross-validation
model = HistGradientBoostingClassifier(random_state=42)
param_grid = {"learning_rate": [0.05, 0.1],
              "max_depth": [3, 6],
              "max_iter": [200, 400]}
best, cv_auc, cv_table = tune(model, param_grid, P)

# %% 3. Train the final model on the balanced training set
final = train_final(model, best, P)

# %% 4. Test it: scores, confusion matrix, ROC curve (and save with pickle)
scores = evaluate(final, P, "Gradient Boosting", STUDENT, best, cv_auc)

# %% 5. What did the model learn? (permutation importance)
# Shuffle one feature at a time on the test set and see how much ROC-AUC drops.
# A big drop = the model relies on that feature.
perm = permutation_importance(final, P["X_test_prep"], P["y_test"], scoring="roc_auc",
                              n_repeats=5, random_state=42, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=P["feature_names"]).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 5))
imp.sort_values().plot(kind="barh", color="#e67e22", ax=ax)
ax.set_title("Gradient Boosting - permutation importance (drop in ROC-AUC)"); ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_gradient_boosting_importance.png"), bbox_inches="tight"); plt.show()
display(imp.round(4).to_frame("importance"))
