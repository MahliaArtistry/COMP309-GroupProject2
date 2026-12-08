# -*- coding: utf-8 -*-
"""
EXTRA - LEARNING CURVE (training bikes only; the test set is NOT used)
Question: would more data make the recovery model better? i.e. what does the deployed model lose by being
trained on the 80% training bikes instead of all bikes?

Method: the frozen choice from step 6 (same features, model, settings, imbalance strategy).
Grouped 5-fold CV on the training bikes, 2 repeats. In each fold the model learns from 25 / 50 / 75 / 100% of
that fold's training REPORTS (picked at random) and is always scored on the same full validation fold.
If the score is still climbing at 100%, more data would help; if it is flat, it would not.

This is a diagnostic run AFTER the choices were frozen: it changes no choice.
Output: outputs/tables/extra_learning_curve.csv, outputs/figures/extra_learning_curve.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

import common as c

frozen = c.load_json(c.FROZEN)
CHOSEN = frozen["chosen"]["model"]
pipe, cols = c.frozen_pipeline(frozen, "final", CHOSEN)
df = c.load_model_dataset()
train = df[df.SPLIT == "train"].reset_index(drop=True)
X, y, groups = train[c.all_columns(cols)], train["RECOVERED"].to_numpy(), train["EVENT_UNIQUE_ID"].to_numpy()
FRACTIONS = [0.25, 0.5, 0.75, 1.0]

rows = []
for rep in range(2):
    rng = np.random.default_rng(c.SEED + rep)
    for k, (tr, va) in enumerate(c.grouped_folds(y, groups, seed=c.SEED + rep)):
        reports = rng.permutation(np.unique(groups[tr]))
        for f in FRACTIONS:
            keep = np.isin(groups[tr], reports[:int(round(f * len(reports)))])
            idx = tr[keep]
            p = clone(pipe).fit(X.iloc[idx], y[idx]).predict_proba(X.iloc[va])[:, 1]
            rows.append({"repeat": rep, "fold": k, "fraction": f, "train_bikes": len(idx),
                         "train_recovered": int(y[idx].sum()), "val_roc_auc": roc_auc_score(y[va], p)})
        print(f"  repeat {rep + 1} fold {k + 1} done", flush=True)
res = pd.DataFrame(rows)
curve = res.groupby("fraction").agg(train_bikes=("train_bikes", "mean"), train_recovered=("train_recovered", "mean"),
                                    roc_auc=("val_roc_auc", "mean"),
                                    se=("val_roc_auc", lambda s: s.std(ddof=1) / np.sqrt(len(s))))
c.section(f"LEARNING CURVE - {CHOSEN} (training bikes only)")
print(curve.round(4).to_string())
c.save_table(curve.round(4), "extra_learning_curve")

# gain from the last step (75% -> 100% of the CV training folds), paired by fold
wide = res.pivot_table(index=["repeat", "fold"], columns="fraction", values="val_roc_auc")
last = wide[1.0] - wide[0.75]
print(f"\nGain from 75% -> 100%: {last.mean():+.4f} ROC-AUC (SE {last.std(ddof=1) / np.sqrt(len(last)):.4f}) "
      f"for +{curve.loc[1.0, 'train_bikes'] - curve.loc[0.75, 'train_bikes']:,.0f} bikes")

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.errorbar(curve["train_bikes"], curve["roc_auc"], yerr=curve["se"], color=c.BLUE, marker="o", markersize=8,
            capsize=4, lw=2)
for f, r in curve.iterrows():
    ax.annotate(f"{f:.0%}\n{r.train_recovered:.0f} recovered", (r.train_bikes, r.roc_auc), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=8.5, color=c.INK_2)
ax.set_xlabel("training bikes the model learned from")
ax.set_ylabel("validation ROC-AUC (grouped CV)")
ax.set_title(f"Learning curve: {CHOSEN}")
c.save_fig("extra_learning_curve")
c.write_findings("extra", [f"Learning curve ({CHOSEN}, training bikes only): ROC-AUC " + ", ".join(
    f"{r.roc_auc:.3f} with {r.train_bikes:,.0f} bikes" for _, r in curve.iterrows())
    + f". Last step (75% -> 100%) gained {last.mean():+.3f}."])
