# -*- coding: utf-8 -*-
"""
EXTRA - LEAK CHECK: what happens to OUR model if the leaky rows are put back?
(training bikes only; the sealed test bikes are not used; no choice, model or output of steps 1-9 changes)

The team's combined code keeps every STOLEN / RECOVERED row, including
  - found / seized property   (the police already had the bike)  -> about 57% "recovered"
  - police-initiated records  (arrests, searches)                -> about 11.5% "recovered"
Our pipeline removes them in step 2. Here the SAME frozen models, settings and features are scored with
grouped cross-validation (5 folds x 3 repeats, police reports kept together) on:
  A  clean      : our training bikes (what our pipeline uses)
  B  with leak  : the same bikes + the leaky rows put back (as in the team's code)
  C  with leak, scored on real thefts only : trained as B, but scored only on the real theft reports
     -> shows whether the leaky rows help predict a REAL stolen bike, or only inflate the score
Leaky rows whose police report also appears among the test bikes are left out, so the test stays untouched.

Output: outputs/tables/extra_leak_check.csv
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import common as c

frozen = c.load_json(c.FROZEN)
df = c.load_model_dataset()
train = df[df.SPLIT == "train"].copy()
test_reports = set(df.loc[df.SPLIT == "test", "EVENT_UNIQUE_ID"])

with c.warehouse() as con:
    leaky = pd.read_sql("SELECT * FROM silver_thefts WHERE EXCLUSION_REASON LIKE 'LEAK:%'", con)
leaky = leaky[~leaky["EVENT_UNIQUE_ID"].isin(test_reports)].copy()
train["is_leaky"] = 0
leaky["is_leaky"] = 1

c.section("LEAK CHECK - same model, with and without the leaky rows (training bikes only)")
with_leak = pd.concat([train, leaky], ignore_index=True)
for name, d in [("A clean", train), ("B with leak", with_leak)]:
    rec = int(d["RECOVERED"].sum())
    print(f"{name:<12} {len(d):>6,} bikes, {rec} recovered; leaky rows: {int(d.is_leaky.sum())} "
          f"({int(d.loc[d.is_leaky == 1, 'RECOVERED'].sum())} recovered = "
          f"{d.loc[d.is_leaky == 1, 'RECOVERED'].sum() / rec:.0%} of all recovered)")


def grouped_cv(d, pipe, cols, repeats=3):
    """Mean ROC-AUC on all validation rows, and on the real theft reports only."""
    X, y, g, leak = d[c.all_columns(cols)], d["RECOVERED"].to_numpy(), d["EVENT_UNIQUE_ID"].to_numpy(), d["is_leaky"].to_numpy()
    all_auc, real_auc = [], []
    for r in range(repeats):
        for tr, va in StratifiedGroupKFold(n_splits=c.CV_FOLDS, shuffle=True, random_state=c.SEED + r).split(X, y, g):
            p = clone(pipe).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
            all_auc.append(roc_auc_score(y[va], p))
            real = leak[va] == 0
            real_auc.append(roc_auc_score(y[va][real], p[real]))
    return np.mean(all_auc), np.std(all_auc, ddof=1) / np.sqrt(len(all_auc)), np.mean(real_auc)


rows = []
for model in ["Logistic Regression", "Random Forest"]:
    pipe, cols = c.frozen_pipeline(frozen, "final", model)
    a, a_se, _ = grouped_cv(train, pipe, cols)
    b, b_se, b_real = grouped_cv(with_leak, pipe, cols)
    rows.append({"model": model, "A_clean_auc": a, "A_se": a_se, "B_with_leak_auc": b, "B_se": b_se,
                 "C_with_leak_scored_on_real_thefts": b_real, "inflation_B_minus_A": b - a})
    print(f"  {model:<20} A clean {a:.3f}  |  B with leak {b:.3f}  (+{b - a:.3f})  |  C real thefts only {b_real:.3f}",
          flush=True)
res = pd.DataFrame(rows).round(4)
print("\n" + res.to_string(index=False))
c.save_table(res, "extra_leak_check", index=False)
c.write_findings("extra_leak", [
    f"{r.model}: clean {r.A_clean_auc:.3f} -> with the leaky rows {r.B_with_leak_auc:.3f} (+{r.inflation_B_minus_A:.3f}); "
    f"trained with them but scored on real theft reports only: {r.C_with_leak_scored_on_real_thefts:.3f}."
    for r in res.itertuples()])
