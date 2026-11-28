# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft
STUDENT 2: ______________________   MODEL: DECISION TREE  (required by the project)

HOW TO RUN: run Bicycle_Theft_Data_Prep.py once first, then press F5 here.

HOW A DECISION TREE WORKS (in plain words)
    It asks a series of yes/no questions, like a flowchart:
    "Was it reported within 2 hours?" -> "Was the bike over $1,000?" -> ...
    At each step it picks the question that best separates recovered from stolen bikes.
    The answer at the end of the branch (the "leaf") is the prediction.
    + Very easy to explain - you can draw it; handles feature combinations
    - A deep tree memorises the training data (overfitting), so we limit its size

SETTINGS WE TUNE
    max_depth         - how many questions deep the tree can go
    min_samples_leaf  - smallest group allowed at the end of a branch
    criterion         - how "best question" is measured (gini or entropy)
"""

# %% 1. Load the prepared (cleaned + balanced) data
import os
from model_utils import load_prepared, tune, train_final, evaluate, display, FIG_DIR
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

STUDENT = "Student 2"
P = load_prepared()

# %% 2. Tune the settings with 5-fold cross-validation
model = DecisionTreeClassifier(random_state=42)
param_grid = {"max_depth": [4, 6, 8, 12],
              "min_samples_leaf": [20, 50, 100],
              "criterion": ["gini", "entropy"]}
best, cv_auc, cv_table = tune(model, param_grid, P)

# %% 3. Train the final model on the balanced training set
final = train_final(model, best, P)

# %% 4. Test it: scores, confusion matrix, ROC curve (and save with pickle)
scores = evaluate(final, P, "Decision Tree", STUDENT, best, cv_auc)

# %% 5. What did the model learn? (feature importance + the top of the tree)
imp = pd.Series(final.feature_importances_, index=P["feature_names"]).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 5))
imp.sort_values().plot(kind="barh", color="#8e44ad", ax=ax)
ax.set_title("Decision Tree - most important features"); ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_decision_tree_importance.png"), bbox_inches="tight"); plt.show()

# Draw only the first 3 levels so it is readable on a slide
fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(final, max_depth=3, feature_names=list(P["feature_names"]), class_names=["Stolen", "Recovered"],
          filled=True, rounded=True, fontsize=9, ax=ax, impurity=False, proportion=True)
ax.set_title("Decision Tree - first 3 levels", fontsize=16, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "m_decision_tree_top.png"), bbox_inches="tight"); plt.show()
