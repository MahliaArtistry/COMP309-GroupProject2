# -*- coding: utf-8 -*-
"""
STEP 5 - FEATURE DECISIONS (training bikes only)
Professor's checklist: feature selection, with evidence.

A. Decision table for ALL 35 raw columns: used or not, and why (Reinaldo's discipline).
B. One feature at a time: chi-square (categories), Mann-Whitney U (numbers), mutual information.
C. What each feature GROUP adds: the full model vs the model without that group, for Logistic
   Regression and Random Forest, two ways:
     - grouped CV, 5 folds x 3 repeats (police reports kept together)
     - forward in time (learn from earlier years, predict later years - real use)

RULE: use every relevant fact known at report time (bike, time, year, report delay, location).
A group is dropped ONLY if the data clearly shows it hurts: removing it improves ROC-AUC on
BOTH tests for BOTH models. Otherwise it is kept and its measured contribution is reported.

Input : warehouse view + split.csv
Output: outputs/data/features.json, outputs/tables/05_*, outputs/figures/05_*
"""
# %% Setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import common as c

df = c.load_model_dataset()
train = df[df.SPLIT == "train"].reset_index(drop=True)
y = train["RECOVERED"].to_numpy()
findings = []

# %% A. Decision table for all 35 raw columns
c.section("A. DECISION FOR EVERY RAW COLUMN")
DECISIONS = {
    "OBJECTID": ("not used", "row ID (kept as theft_id for lineage only)"),
    "EVENT_UNIQUE_ID": ("not used", "report ID - used only to GROUP the split, never as a feature"),
    "OCC_DATE": ("used (derived)", "-> LOG_REPORT_DELAY (with REPORT_DATE)"),
    "OCC_YEAR": ("used", "OCC_YEAR - tested forward in time"),
    "OCC_MONTH": ("used", "OCC_MONTH"), "OCC_DOW": ("used", "OCC_DOW"),
    "OCC_DAY": ("not used", "day of month has no meaning on its own"),
    "OCC_DOY": ("not used", "repeats OCC_MONTH"),
    "OCC_HOUR": ("used (derived)", "-> HOUR_SIN, HOUR_COS (hour on a circle)"),
    "REPORT_DATE": ("used (derived)", "-> LOG_REPORT_DELAY; known at report time"),
    "REPORT_YEAR": ("not used", "repeats the report date"), "REPORT_MONTH": ("not used", "repeats the report date"),
    "REPORT_DOW": ("not used", "repeats the report date"), "REPORT_DAY": ("not used", "repeats the report date"),
    "REPORT_DOY": ("not used", "repeats the report date"), "REPORT_HOUR": ("not used", "repeats the report date"),
    "DIVISION": ("used", "DIVISION (police division)"),
    "LOCATION_TYPE": ("used", "LOCATION_TYPE (detailed place)"),
    "PREMISES_TYPE": ("used", "PREMISES_TYPE"),
    "BIKE_MAKE": ("used (cleaned)", "BIKE_MAKE - spellings merged into brands"),
    "BIKE_MODEL": ("not used", "40% empty, ~12,000 free-text values"),
    "BIKE_TYPE": ("used", "BIKE_TYPE"),
    "BIKE_SPEED": ("used (derived)", "-> BIKE_GEARS + SPEED_IS_KMH (gears vs km/h)"),
    "BIKE_COLOUR": ("used (derived)", "-> BIKE_COLOUR (main colour) + MULTI_COLOUR"),
    "BIKE_COST": ("used (derived)", "-> LOG_BIKE_COST ($0/blank -> missing, capped); NO 'cost missing' flag (leak)"),
    "STATUS": ("TARGET", "-> RECOVERED (1 = recovered); UNKNOWN rows removed"),
    "PRIMARY_OFFENCE": ("not used - LEAK", "reveals found/seized bikes; used only to REMOVE leaky rows"),
    "HOOD_158": ("not used", "number version of NEIGHBOURHOOD_158"),
    "NEIGHBOURHOOD_158": ("used", "NEIGHBOURHOOD -> theft density (area group); target-encoded version tested in place group"),
    "HOOD_140": ("not used", "old 140-neighbourhood map, replaced by the 158 map"),
    "NEIGHBOURHOOD_140": ("not used", "old 140-neighbourhood map, replaced by the 158 map"),
    "LONG_WGS84": ("used", "LONGITUDE (+ KM_FROM_DOWNTOWN)"), "LAT_WGS84": ("used", "LATITUDE (+ KM_FROM_DOWNTOWN)"),
    "x": ("not used", "same point as LAT/LONG in map units"), "y": ("not used", "same point as LAT/LONG in map units"),
}
raw_cols = list(c.load_raw().columns)
assert set(raw_cols) == set(DECISIONS), "every raw column needs a decision"
decisions = pd.DataFrame([(col, *DECISIONS[col]) for col in raw_cols], columns=["raw_column", "decision", "reason / feature"])
print(decisions.to_string(index=False))
c.save_table(decisions, "05_column_decisions", index=False)
findings.append(f"All {len(raw_cols)} raw columns have a written decision: "
                f"{decisions['decision'].str.startswith('used').sum()} used (some combined or derived), "
                f"{decisions['decision'].str.startswith('not used').sum()} not used, 1 target.")

# %% B. One feature at a time
c.section("B. STATISTICAL TESTS, ONE FEATURE AT A TIME (training bikes)")
cols = c.columns_for(c.ALL_GROUPS)
cat_like = list(dict.fromkeys(cols["cat"] + cols["te"] + cols["freq"]))   # NEIGHBOURHOOD tested once
num = cols["num"]
rows = []
for col in cat_like:
    table = pd.crosstab(train[col].fillna("MISSING"), y)
    chi2, p, _, _ = chi2_contingency(table)
    rows.append({"feature": col, "test": "chi-square", "p_value": p,
                 "effect_size": np.sqrt(chi2 / (len(train) * (min(table.shape) - 1)))})
for col in num:
    a, b = train.loc[y == 1, col].dropna(), train.loc[y == 0, col].dropna()
    u, p = mannwhitneyu(a, b)
    rows.append({"feature": col, "test": "Mann-Whitney U", "p_value": p, "effect_size": abs(2 * u / (len(a) * len(b)) - 1)})
tests = pd.DataFrame(rows)
codes = pd.DataFrame({col: train[col].fillna("MISSING").astype("category").cat.codes for col in cat_like})
mi = mutual_info_classif(pd.concat([codes, train[num].fillna(train[num].median())], axis=1), y,
                         discrete_features=[True] * len(cat_like) + [False] * len(num), random_state=c.SEED)
tests["mutual_info"] = mi
tests["group"] = tests["feature"].map({f: g for g, d in c.GROUPS.items() for k in d for f in d[k]})
tests["significant_5%"] = tests["p_value"] < 0.05
tests = tests.sort_values("mutual_info", ascending=False).round(5)
print(tests.to_string(index=False))
c.save_table(tests, "05_feature_tests", index=False)
findings.append("Related to recovery on their own (p < 0.05): " + ", ".join(tests.loc[tests["significant_5%"], "feature"]) + ".")

fig, ax = plt.subplots(figsize=(8, 6))
t = tests.iloc[::-1]
ax.barh(t["feature"], t["mutual_info"], color=[c.BLUE if s else c.GREY for s in t["significant_5%"]], height=0.6)
ax.set_xlabel("mutual information with RECOVERED")
ax.set_title("Each feature on its own (blue: p < 0.05)")
c.save_fig("05_feature_tests")

# %% C. What each group adds
c.section("C. WHAT EACH FEATURE GROUP ADDS")
MODELS = {"Logistic Regression": LogisticRegression(C=0.1, class_weight="balanced", max_iter=4000),
          "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=30, class_weight="balanced_subsample",
                                                  max_features="sqrt", n_jobs=-1, random_state=c.SEED)}
grouped = c.repeated_grouped_folds(y, train["EVENT_UNIQUE_ID"].to_numpy())
forward = c.forward_folds(train["OCC_YEAR"].to_numpy())
# Base = the core groups (incl. compact 'area'). Each is judged by removing it; the detailed 'place'
# group overlaps 'area', so it is judged by ADDING it on top of the base instead.
SETS = ({"all groups": c.CORE_GROUPS}
        | {f"without {g}": [x for x in c.CORE_GROUPS if x != g] for g in c.CORE_GROUPS}
        | {"with place": c.CORE_GROUPS + ["place"]})
res = []
for set_name, groups in SETS.items():
    cols_s = c.columns_for(groups)
    X = train[c.all_columns(cols_s)]
    for m_name, model in MODELS.items():
        pipe = Pipeline([("prep", c.make_preprocessor(cols_s)), ("model", model)])
        _, auc_g, _ = c.cv_scores(pipe, X, y, grouped)
        _, auc_f, _ = c.cv_scores(pipe, X, y, forward)
        res.append({"feature_set": set_name, "model": m_name, "grouped_auc": auc_g.mean(), "grouped_se": auc_g.std(ddof=1) / np.sqrt(len(auc_g)),
                    "forward_auc": auc_f.mean()})
        print(f"  {set_name:<20} {m_name:<20} grouped AUC {auc_g.mean():.3f}   forward AUC {auc_f.mean():.3f}", flush=True)
res = pd.DataFrame(res)
full = res[res.feature_set == "all groups"].set_index("model")
contrib = []
for g in c.ALL_GROUPS:
    if g in c.CORE_GROUPS:                                   # gain = base - base without g
        r = res[res.feature_set == f"without {g}"].set_index("model")
        gain_g = full["grouped_auc"] - r["grouped_auc"]      # > 0: the group HELPS
        gain_f = full["forward_auc"] - r["forward_auc"]
    else:                                                    # gain = base with g - base
        r = res[res.feature_set == f"with {g}"].set_index("model")
        gain_g = r["grouped_auc"] - full["grouped_auc"]
        gain_f = r["forward_auc"] - full["forward_auc"]
    clearly_hurts = bool(((gain_g < 0) & (gain_f < 0)).all())
    contrib.append({"group": g, "features": ", ".join(c.all_columns(c.columns_for([g]))),
                    "LR_gain_grouped": gain_g["Logistic Regression"], "RF_gain_grouped": gain_g["Random Forest"],
                    "LR_gain_forward": gain_f["Logistic Regression"], "RF_gain_forward": gain_f["Random Forest"],
                    "decision": "DROP (hurts on both tests, both models)" if clearly_hurts else "keep"})
contrib = pd.DataFrame(contrib).round(4)
print("\nROC-AUC gained by having each group (full model minus model without it):")
print(contrib.to_string(index=False))
c.save_table(res.round(4), "05_feature_sets_cv", index=False)
c.save_table(contrib, "05_group_contribution", index=False)

kept = contrib.loc[contrib["decision"] == "keep", "group"].tolist()
final = c.columns_for(kept)
for r in contrib.itertuples():
    findings.append(f"Group '{r.group}': AUC gain grouped CV LR {r.LR_gain_grouped:+.3f} / RF {r.RF_gain_grouped:+.3f}; "
                    f"forward in time LR {r.LR_gain_forward:+.3f} / RF {r.RF_gain_forward:+.3f} -> {r.decision}.")
findings.append(f"Final features ({len(c.all_columns(final))}): {', '.join(c.all_columns(final))}.")
c.save_json({"groups": kept, **final, "rule": "keep every report-time group unless removing it improves ROC-AUC on "
             "both grouped CV and forward-in-time CV for both models"}, c.DATA / "features.json")
print("Saved outputs/data/features.json")

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, cols_, title in zip(axes, [("LR_gain_grouped", "RF_gain_grouped"), ("LR_gain_forward", "RF_gain_forward")],
                            ["Grouped CV (5 folds x 3 repeats)", "Forward in time (past -> future)"]):
    yy = np.arange(len(contrib))
    ax.barh(yy - 0.18, contrib[cols_[0]], height=0.34, color=c.BLUE, label="Logistic Regression")
    ax.barh(yy + 0.18, contrib[cols_[1]], height=0.34, color=c.ORANGE, label="Random Forest")
    ax.axvline(0, color=c.INK_2, lw=1)
    ax.set_yticks(yy, contrib["group"])
    ax.set_xlabel("ROC-AUC gained by including the group")
    ax.set_title(title)
axes[0].legend(loc="lower right")
c.save_fig("05_group_contribution")

c.write_findings("05", findings)
c.log_run("05_feature_decisions", groups_kept=kept, n_features=len(c.all_columns(final)))
