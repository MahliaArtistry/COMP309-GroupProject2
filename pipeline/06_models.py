# -*- coding: utf-8 -*-
"""
STEP 6 - IMBALANCE, MODEL BUILDING AND THE FROZEN CHOICE (training bikes only)
Professor's checklist: managing imbalanced classes; predictive model building
(Logistic Regression and Decision Tree required; Random Forest added).

Two feature sets are built side by side:
  final                - the features chosen in step 5 (bike, time, year, report delay, and the
                         compact area: theft density, km from downtown, premises type)
  with detailed place  - the same + the detailed place columns (location type, division,
                         neighbourhood recovery rate, coordinates). Built so the team can SEE what
                         they do - a reported comparison, never a candidate picked on the test set.

A. Imbalance: 5 strategies compared with grouped CV; resampling happens inside each training fold.
B. Tuning: GridSearchCV, grouped 5-fold, ROC-AUC - for every model and both feature sets.
C. Comparison: 5 folds x 3 repeats; the final model is chosen by the rule in common.py
   (best ROC-AUC, a simpler model wins within one standard error).
D. FREEZE: every choice (features, settings, cut-offs, calibration plan) is written to
   outputs/data/frozen_selection.json. Step 7 refuses to run without it.

Input : warehouse view + split.csv + features.json
Output: frozen_selection.json, oof_predictions.csv, outputs/tables/06_*, outputs/figures/06_*
"""
# %% Setup
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

import common as c

if c.FROZEN.exists():
    c.FROZEN.unlink()                        # a new freeze is made every time this step runs
df = c.load_model_dataset()
train = df[df.SPLIT == "train"].reset_index(drop=True)
y, groups = train["RECOVERED"].to_numpy(), train["EVENT_UNIQUE_ID"].to_numpy()
feat = c.load_json(c.DATA / "features.json")
SETS = {"final": feat["groups"], "with detailed place": feat["groups"] + ["place"]}
COLS = {name: c.columns_for(g) for name, g in SETS.items()}
folds = c.grouped_folds(y, groups)
findings = []
print(f"Training bikes: {len(y):,}, recovered {y.sum()} ({y.mean() * 100:.2f}%)")
for name, cols in COLS.items():
    print(f"  feature set '{name}': {len(c.all_columns(cols))} features")


def build(model, cols, sampler=None):
    steps = [("prep", c.make_preprocessor(cols))] + ([("sample", sampler)] if sampler is not None else [])
    return ImbPipeline(steps + [("model", model)])


# %% A. Imbalanced classes
c.section("A. IMBALANCED CLASSES - FIVE STRATEGIES (final features, grouped 5-fold CV)")
STRATEGIES = {"nothing": (None, None), "class weights": (None, "balanced"),
              "random under-sampling": (RandomUnderSampler(random_state=c.SEED), None),
              "random over-sampling": (RandomOverSampler(random_state=c.SEED), None),
              "SMOTE": (SMOTE(random_state=c.SEED), None)}
X = train[c.all_columns(COLS["final"])]
rows = []
for s_name, (sampler, weight) in STRATEGIES.items():
    for m_name, model in {"Logistic Regression": LogisticRegression(C=0.1, class_weight=weight, max_iter=4000),
                          "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=30, class_weight=weight,
                                                                  n_jobs=-1, random_state=c.SEED)}.items():
        ap, auc, oof = c.cv_scores(build(model, COLS["final"], sampler), X, y, folds)
        rows.append({"strategy": s_name, "model": m_name, "roc_auc": auc.mean(), "avg_precision": ap.mean(),
                     "recall_at_0.5": ((oof >= 0.5) & (y == 1)).sum() / y.sum(), "flagged_at_0.5_%": (oof >= 0.5).mean() * 100})
        print(f"  {s_name:<24} {m_name:<20} AUC {auc.mean():.3f}  recall@0.5 {rows[-1]['recall_at_0.5']:.2f}  "
              f"flagged {rows[-1]['flagged_at_0.5_%']:.1f}%", flush=True)
imb = pd.DataFrame(rows).round(4)
c.save_table(imb, "06_imbalance_strategies", index=False)
imb_mean = imb.groupby("strategy")["roc_auc"].mean().sort_values(ascending=False)
strategy = imb_mean.index[0]
sampler, weight = STRATEGIES[strategy]
print(f"\nMean ROC-AUC per strategy:\n{imb_mean.round(4).to_string()}\n-> chosen: {strategy}")
findings.append(f"No imbalance handling: models flag {imb[imb.strategy == 'nothing']['flagged_at_0.5_%'].max():.1f}% of "
                f"bikes at the 0.5 cut-off and find {imb[imb.strategy == 'nothing']['recall_at_0.5'].max() * 100:.0f}% of recoveries.")
findings.append(f"Imbalance strategy chosen by CV ROC-AUC: {strategy} ({imb_mean.iloc[0]:.3f}; others "
                f"{imb_mean.iloc[1:].min():.3f}-{imb_mean.iloc[1:].max():.3f}).")

fig, ax = plt.subplots(figsize=(9, 4))
order = list(imb_mean.index[::-1])
for k, (m_name, colour) in enumerate(zip(["Logistic Regression", "Random Forest"], [c.BLUE, c.ORANGE])):
    r = imb[imb.model == m_name].set_index("strategy").loc[order]
    ax.scatter(r["roc_auc"], np.arange(len(order)) + (k - 0.5) * 0.25, s=45, color=colour, label=m_name, zorder=3)
ax.set_yticks(range(len(order)), order)
ax.axvline(0.5, color=c.GREY, ls="--", lw=1.2, label="random guessing")
ax.set_xlabel("cross-validated ROC-AUC")
ax.set_title("Imbalance strategies compared")
ax.legend(loc="lower right")
c.save_fig("06_imbalance_strategies")

# %% B. Tune every model, both feature sets
c.section("B. TUNING (GridSearchCV, grouped 5-fold, ROC-AUC)")
SEARCH = {
    "Logistic Regression": (lambda: LogisticRegression(max_iter=5000), {"C": [0.01, 0.03, 0.1, 0.3, 1.0]}),
    "Decision Tree": (lambda: DecisionTreeClassifier(random_state=c.SEED),
                      {"criterion": ["gini", "entropy"], "max_depth": [4, 6, 8, 12], "min_samples_leaf": [50, 100, 200]}),
    "Random Forest": (lambda: RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=c.SEED),
                      {"max_depth": [8, 12, None], "min_samples_leaf": [10, 30, 60]}),
}


def make_model(m_name, params):
    return SEARCH[m_name][0]().set_params(class_weight=weight, **params)


tuned, tuning_rows = {}, []
for set_name, cols in COLS.items():
    Xs = train[c.all_columns(cols)]
    for m_name, (factory, grid) in SEARCH.items():
        gs = GridSearchCV(build(factory().set_params(class_weight=weight), cols, sampler),
                          {f"model__{k}": v for k, v in grid.items()}, scoring="roc_auc", cv=folds, refit=False)
        gs.fit(Xs, y)
        best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        tuned[(set_name, m_name)] = best
        tuning_rows.append({"feature_set": set_name, "model": m_name, "best_cv_roc_auc": gs.best_score_,
                            "settings_tried": len(gs.cv_results_["params"]), "best_settings": best})
        print(f"  {set_name:<14} {m_name:<20} CV ROC-AUC {gs.best_score_:.3f}  {best}", flush=True)
c.save_table(pd.DataFrame(tuning_rows).round(4), "06_tuning", index=False)

# %% C. Compare tuned models: 5 folds x 3 repeats
c.section("C. COMPARE TUNED MODELS (5 folds x 3 repeats)")
rep_folds = c.repeated_grouped_folds(y, groups)
comp, oof_store = [], {}
for set_name, cols in COLS.items():
    Xs = train[c.all_columns(cols)]
    for m_name in SEARCH:
        ap, auc, _ = c.cv_scores(build(make_model(m_name, tuned[(set_name, m_name)]), cols, sampler), Xs, y, rep_folds)
        _, _, oof = c.cv_scores(build(make_model(m_name, tuned[(set_name, m_name)]), cols, sampler), Xs, y, folds)
        oof_store[f"{set_name} | {m_name}"] = oof
        comp.append({"feature_set": set_name, "model": m_name, "cv_roc_auc": auc.mean(),
                     "cv_roc_auc_se": auc.std(ddof=1) / np.sqrt(len(auc)), "cv_avg_precision": ap.mean(),
                     "cv_top10_capture": c.top_share(y, oof), "flag_cutoff_top10": float(np.quantile(oof, 0.90))})
        print(f"  {set_name:<14} {m_name:<20} ROC-AUC {auc.mean():.3f} (SE {comp[-1]['cv_roc_auc_se']:.3f})  "
              f"AP {ap.mean():.4f}  top-10% finds {comp[-1]['cv_top10_capture'] * 100:.0f}%", flush=True)
comp = pd.DataFrame(comp)
c.save_table(comp.round(4), "06_model_comparison_cv", index=False)
pd.DataFrame({"theft_id": train["theft_id"], "RECOVERED": y, **oof_store}).to_csv(c.DATA / "oof_predictions.csv", index=False)

final_rows = comp[comp.feature_set == "final"].set_index("model")
best = final_rows["cv_roc_auc"].idxmax()
cutoff = final_rows.loc[best, "cv_roc_auc"] - final_rows.loc[best, "cv_roc_auc_se"]
eligible = final_rows.index[final_rows["cv_roc_auc"] >= cutoff].tolist()
chosen = next(m for m in c.SIMPLICITY_ORDER if m in eligible)
print(f"\nBest (final features): {best} {final_rows.loc[best, 'cv_roc_auc']:.3f}; one-SE cut-off {cutoff:.3f}; "
      f"within it: {eligible} -> CHOSEN: {chosen}")
findings.append("CV ROC-AUC (5x3), final features: " + "; ".join(
    f"{m} {r.cv_roc_auc:.3f} (SE {r.cv_roc_auc_se:.3f})" for m, r in final_rows.iterrows()) + ".")
loc_rows = comp[comp.feature_set == "with detailed place"].set_index("model")
findings.append("Same models WITH detailed place: " + "; ".join(f"{m} {r.cv_roc_auc:.3f}" for m, r in loc_rows.iterrows()) + ".")
findings.append(f"Chosen by the one-standard-error rule: {chosen}"
                + ("." if chosen == best else f" (best was {best}; {chosen} is simpler and within one SE)."))

fig, ax = plt.subplots(figsize=(9, 3.8))
for k, (set_name, colour) in enumerate(zip(COLS, [c.BLUE, c.ORANGE])):
    r = comp[comp.feature_set == set_name]
    ax.errorbar(r["cv_roc_auc"], np.arange(len(r)) + (k - 0.5) * 0.25, xerr=1.96 * r["cv_roc_auc_se"], fmt="o",
                color=colour, ecolor=colour, capsize=3, label=f"{set_name} features")
ax.set_yticks(range(3), list(SEARCH))
ax.axvline(0.5, color=c.GREY, ls="--", lw=1.2)
ax.set_xlabel("cross-validated ROC-AUC (95% interval)")
ax.set_title("Tuned models on the training bikes")
ax.legend(loc="lower right")
c.save_fig("06_model_comparison_cv")

# %% D. Calibration plan + priority tiers (still training bikes only), then FREEZE
c.section("D. CALIBRATION, PRIORITY TIERS AND THE FREEZE")
cols = COLS["final"]
Xc = train[c.all_columns(cols)]
oof_cal = np.full(len(y), np.nan)
for tr_i, va_i in folds:      # outer fold: calibrate on the fold's training part only (its own grouped folds)
    cal = CalibratedClassifierCV(build(make_model(chosen, tuned[("final", chosen)]), cols, sampler), method="sigmoid",
                                 cv=c.grouped_folds(y[tr_i], groups[tr_i], seed=c.SEED + 10))
    oof_cal[va_i] = cal.fit(Xc.iloc[tr_i], y[tr_i]).predict_proba(Xc.iloc[va_i])[:, 1]
tiers = {"high": float(np.quantile(oof_cal, 0.90)), "medium": float(np.quantile(oof_cal, 0.70))}
tier = np.where(oof_cal >= tiers["high"], "High", np.where(oof_cal >= tiers["medium"], "Medium", "Low"))
tier_tab = pd.DataFrame({"tier": tier, "y": y}).groupby("tier")["y"].agg(bikes="size", recovered="sum").reindex(["High", "Medium", "Low"])
tier_tab["rate_%"] = (tier_tab["recovered"] / tier_tab["bikes"] * 100).round(2)
print(f"Calibrated out-of-fold chance: mean {oof_cal.mean() * 100:.2f}% (actual {y.mean() * 100:.2f}%); "
      f"tier cut-offs high >= {tiers['high'] * 100:.2f}%, medium >= {tiers['medium'] * 100:.2f}%")
print(tier_tab.to_string())
c.save_table(tier_tab, "06_tiers_training_oof")

frozen = {
    "frozen_at": datetime.now().isoformat(timespec="seconds"),
    "rule": "final model = best mean CV ROC-AUC (5x3) on final features; simpler model wins within one SE",
    "imbalance_strategy": strategy,
    "feature_sets": {k: {"groups": SETS[k], **COLS[k]} for k in COLS},
    "tuned_settings": {f"{s} | {m}": p for (s, m), p in tuned.items()},
    "flag_cutoff_top10": {f"{r.feature_set} | {r.model}": r.flag_cutoff_top10 for r in comp.itertuples()},
    "chosen": {"feature_set": "final", "model": chosen, "calibration": "sigmoid, grouped 5-fold",
               "tiers": {"high_share": 0.10, "medium_share": 0.20, "cutoffs": tiers}},
    "comparison_only": "the 'with detailed place' models are scored on the test set for reporting, never selected",
    "train_base_rate": float(y.mean()), "split_sha256": c.sha256(c.DATA / "split.csv"),
}
c.save_json(frozen, c.FROZEN)
print(f"FROZEN -> outputs/data/frozen_selection.json  (sha256 {c.sha256(c.FROZEN)[:12]}...)")
findings.append(f"Calibrated chance (training, out-of-fold): mean {oof_cal.mean() * 100:.2f}% vs actual "
                f"{y.mean() * 100:.2f}%. Tiers: High = top 10% (recovered {tier_tab.loc['High', 'rate_%']:.2f}%), "
                f"Medium = next 20% ({tier_tab.loc['Medium', 'rate_%']:.2f}%), Low = rest ({tier_tab.loc['Low', 'rate_%']:.2f}%).")
findings.append("All choices frozen to frozen_selection.json BEFORE the test set is opened.")

c.write_findings("06", findings)
c.log_run("06_models", chosen=chosen, imbalance=strategy, frozen_sha256=c.sha256(c.FROZEN))
