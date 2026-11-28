# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
STATISTICAL LOGISTIC REGRESSION (step 3 of the version-2 analysis)

Model: log(p / (1 - p)) = b0 + b1*x1 + ... + bk*xk
    * every coefficient b has a standard error, a Wald z-test and a p-value (H0: b = 0)
    * exp(b) is the ODDS RATIO for that feature
    * the likelihood-ratio (LR) test compares a model with and without some features
    * backward selection: drop the feature with the largest p-value, refit, repeat
    * Recursive Feature Elimination (RFE) is scikit-learn's version of backward selection

Goal: EXPLAIN which facts change the odds of recovery, and how sure we are.
Only the TRAINING bikes are used; the test set stays unseen (step 4 compares the models on it).

Design choices
    * Only 273 recovered bikes. Rule of thumb: about 10 events per coefficient, so the model
      keeps about 27 coefficients. Rare brands / colours / bike types are grouped into "other".
    * Each category is compared with a REFERENCE category (the most common one), so an
      odds ratio of 1.5 for "E-bike" means 1.5 times the odds of a regular bike.
    * Numbers are standardised (mean 0, std 1): their odds ratio is "per one standard deviation".
    * Missing cost / gears are filled with the training median. There is deliberately NO
      "cost missing" flag: it may leak the outcome (see Bicycle_Theft_Cleaning_v2.py, section 3).

Outputs: figures/v2/v2_11, v2_12 and data/logit_summary.json (read by the web app).
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
DATA_DIR = os.path.join(FOLDER, "data")
FIG_DIR = os.path.join(FOLDER, "figures", "v2")
os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
ALPHA = 0.05
GREEN, RED, GREY, BLUE = "#27ae60", "#c0392b", "#7f8c8d", "#2c6fbb"
out = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


# %% 1. Build the design matrix (training bikes only)
df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), low_memory=False)
tr = df[df["SPLIT"] == "train"].reset_index(drop=True)
y = tr["RECOVERED"].astype(int)
print(f"Training bikes: {len(tr):,}, recovered: {y.sum()} (events)")


def top_or_other(s, n, label="Other"):
    s = s.fillna("Unknown")
    keep = s.value_counts().head(n).index
    return s.where(s.isin(keep), label)


SEASON = {"December": "Winter", "January": "Winter", "February": "Winter", "March": "Spring", "April": "Spring",
          "May": "Spring", "June": "Summer", "July": "Summer", "August": "Summer", "September": "Fall",
          "October": "Fall", "November": "Fall"}
TYPE_NAMES = {"MT": "Mountain", "RG": "Regular", "OT": "Other type", "RC": "Racer", "EL": "Electric", "TO": "Touring"}

cat = pd.DataFrame({
    "Bike type": top_or_other(tr["BIKE_TYPE"], 6).map(lambda v: TYPE_NAMES.get(v, v)),
    "Brand": top_or_other(tr["BIKE_MAKE"].replace({"OTHER": np.nan}), 5),
    "Colour": top_or_other(tr["BIKE_COLOUR"], 5),
    "Season": tr["OCC_MONTH"].map(SEASON).fillna("Unknown"),
})
REFERENCE = {"Bike type": "Regular", "Brand": "Other", "Colour": "BLACK", "Season": "Summer"}

num_src = {"Cost (log)": "LOG_BIKE_COST", "Gears": "BIKE_GEARS", "E-bike speed given": "SPEED_IS_KMH",
           "Hour (sine)": "HOUR_SIN", "Hour (cosine)": "HOUR_COS", "Year": "OCC_YEAR",
           "Report delay (log)": "LOG_REPORT_DELAY", "Two colours": "MULTI_COLOUR", "Default hour": "HOUR_IS_DEFAULT"}
num = pd.DataFrame({k: tr[v] for k, v in num_src.items()})
# No "cost missing" flag: a blank cost is recovered far more often, most likely because some records
# are completed after the bike is found (see the cleaning leakage check), so the flag could leak the answer.
num = num.fillna(num.median())
binary = ["E-bike speed given", "Two colours", "Default hour"]
continuous = [c for c in num.columns if c not in binary]
num[continuous] = (num[continuous] - num[continuous].mean()) / num[continuous].std()

dummies, GROUPS = [], {}
for col in cat.columns:
    d = pd.get_dummies(cat[col], prefix=col, prefix_sep=": ", dtype=float).drop(columns=f"{col}: {REFERENCE[col]}")
    dummies.append(d)
    GROUPS[col] = list(d.columns)
for c in num.columns:
    GROUPS[c] = [c]
X = sm.add_constant(pd.concat([num] + dummies, axis=1).astype(float))
print(f"Design matrix: {X.shape[1] - 1} coefficients + intercept, {y.sum() / (X.shape[1] - 1):.1f} events per coefficient")
out["design"] = {"n": int(len(X)), "events": int(y.sum()), "coefficients": int(X.shape[1] - 1),
                 "events_per_coef": float(y.sum() / (X.shape[1] - 1)), "reference": REFERENCE,
                 "groups": {k: len(v) for k, v in GROUPS.items()}}


# %% 2. Fit the full model: coefficients, Wald tests, odds ratios
def fit(cols):
    return sm.Logit(y, X[["const"] + cols]).fit(disp=0, maxiter=200)


all_cols = [c for c in X.columns if c != "const"]
full = fit(all_cols)
ci = full.conf_int()
coef = pd.DataFrame({"coef": full.params, "se": full.bse, "z": full.tvalues, "p": full.pvalues,
                     "or": np.exp(full.params), "or_lo": np.exp(ci[0]), "or_hi": np.exp(ci[1])}).drop(index="const")
coef["group"] = [next(g for g, cols in GROUPS.items() if c in cols) for c in coef.index]
coef["kind"] = ["per 1 std" if c in continuous else "vs reference" if ":" in c else "yes vs no" for c in coef.index]
print("\nFull logistic regression (Wald z-tests):")
display(coef.round(4))
out["full"] = {"llf": float(full.llf), "llnull": float(full.llnull), "lr": float(full.llr), "lr_df": int(full.df_model),
               "lr_p": float(full.llr_pvalue), "pseudo_r2": float(full.prsquared), "aic": float(full.aic), "bic": float(full.bic),
               "intercept": float(full.params["const"])}
out["coefficients"] = [dict(term=i, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
                       for i, r in coef.iterrows()]
print(f"\nWhole model vs intercept only: LR = {full.llr:.1f}, df = {int(full.df_model)}, p = {full.llr_pvalue:.2e}; "
      f"McFadden pseudo-R2 = {full.prsquared:.4f}; AIC = {full.aic:.1f}")


# %% 3. Likelihood-ratio test for each feature GROUP (all dummies of a category together)
def lr_test(bigger, smaller, df_diff):
    lr = 2 * (bigger.llf - smaller.llf)
    return float(lr), float(stats.chi2.sf(lr, df_diff))


lr_rows = []
for g, cols in GROUPS.items():
    reduced = fit([c for c in all_cols if c not in cols])
    lr, p = lr_test(full, reduced, len(cols))
    lr_rows.append({"group": g, "df": len(cols), "lr": lr, "p": p, "significant": p < ALPHA})
lr_rows.sort(key=lambda r: r["p"])
out["lr_groups"] = lr_rows
print("\nLikelihood-ratio test per feature group (is the group needed?):")
display(pd.DataFrame(lr_rows).round(4))


# %% 4. Multicollinearity (variance inflation factor) on the continuous features
vif = [{"feature": c, "vif": float(variance_inflation_factor(X[["const"] + continuous].values, i + 1))}
       for i, c in enumerate(continuous)]
out["vif"] = vif
print("\nVIF (above 5-10 would mean features repeat each other):")
display(pd.DataFrame(vif).round(2))


# %% 5. Backward selection by p-value, group by group
steps, current = [], dict(GROUPS)
model = full
steps.append({"step": 0, "removed": None, "p_removed": None, "aic": float(model.aic), "groups": len(current),
              "coefficients": int(model.df_model)})
while True:
    worst, worst_p = None, -1.0
    cols_now = [c for cols in current.values() for c in cols]
    for g, cols in current.items():
        reduced = fit([c for c in cols_now if c not in cols])
        _, p = lr_test(model, reduced, len(cols))
        if p > worst_p:
            worst, worst_p = g, p
    if worst_p <= ALPHA:
        break
    current.pop(worst)
    model = fit([c for cols in current.values() for c in cols])
    steps.append({"step": len(steps), "removed": worst, "p_removed": float(worst_p), "aic": float(model.aic),
                  "groups": len(current), "coefficients": int(model.df_model)})
    print(f"step {len(steps) - 1}: removed {worst:20} (LR p = {worst_p:.3f})  AIC {model.aic:.1f}")
selected = list(current)
out["backward"] = {"steps": steps, "selected": selected, "pseudo_r2": float(model.prsquared), "aic": float(model.aic)}
final_ci = model.conf_int()
out["final"] = [{"term": t, "coef": float(model.params[t]), "p": float(model.pvalues[t]), "or": float(np.exp(model.params[t])),
                 "or_lo": float(np.exp(final_ci.loc[t, 0])), "or_hi": float(np.exp(final_ci.loc[t, 1]))}
                for t in model.params.index if t != "const"]
print(f"\nBackward selection kept {len(selected)} of {len(GROUPS)} groups: {', '.join(selected)}")
print(f"AIC {full.aic:.1f} -> {model.aic:.1f} (lower is better), pseudo-R2 {full.prsquared:.4f} -> {model.prsquared:.4f}")


# %% 6. RFE (scikit-learn) with the same number of coefficients
n_keep = int(model.df_model)
rfe = RFE(LogisticRegression(penalty=None, max_iter=2000), n_features_to_select=n_keep).fit(X[all_cols], y)
rfe_cols = [c for c, keep in zip(all_cols, rfe.support_) if keep]
back_cols = [c for cols in current.values() for c in cols]
overlap = sorted(set(rfe_cols) & set(back_cols))
out["rfe"] = {"selected": rfe_cols, "n": n_keep, "overlap": overlap,
              "ranking": {c: int(r) for c, r in zip(all_cols, rfe.ranking_)}}
print(f"\nRFE kept {n_keep} coefficients; {len(overlap)} of them are also kept by backward selection.")


# %% 7. Does selection help? Grouped 5-fold cross-validated ROC-AUC (training bikes only)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(cv.split(X, y, groups=tr["EVENT_UNIQUE_ID"]))


def cv_auc(cols):
    scores = []
    for a, b in folds:
        m = LogisticRegression(penalty=None, max_iter=3000).fit(X.iloc[a][cols], y.iloc[a])
        scores.append(roc_auc_score(y.iloc[b], m.predict_proba(X.iloc[b][cols])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


cv_rows = []
for name, cols in (("Full model", all_cols), ("Backward selection", back_cols), ("RFE", rfe_cols)):
    m, s = cv_auc(cols)
    cv_rows.append({"model": name, "coefficients": len(cols), "cv_roc_auc": m, "cv_std": s})
out["cv"] = cv_rows
display(pd.DataFrame(cv_rows).round(4))


# %% 8. Figures for the report
c = coef.sort_values("or")
fig, ax = plt.subplots(figsize=(10, 9))
for i, (t, r) in enumerate(c.iterrows()):
    colour = GREEN if r["or_lo"] > 1 else (RED if r["or_hi"] < 1 else GREY)
    ax.plot([r["or_lo"], r["or_hi"]], [i, i], color=colour, lw=2.5)
    ax.plot(r["or"], i, "o", color=colour, ms=7)
ax.axvline(1, color="black", ls="--")
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 4])
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_yticks(range(len(c)))
ax.set_yticklabels(c.index)
ax.set_xlabel("odds ratio (log scale), 95% CI")
ax.set_title("Logistic regression: odds ratio of recovery for each term\n"
             "(green / red = significant, grey = CI includes 1)")
save("v2_11_logit_odds_ratios")

st = pd.DataFrame(steps)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(st["step"], st["aic"], "o-", color=BLUE)
for _, r in st.iterrows():
    if r["removed"]:
        ax.annotate(f"- {r['removed']}", (r["step"], r["aic"]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, rotation=20)
ax.set_xlabel("backward-selection step")
ax.set_ylabel("AIC (lower is better)")
ax.set_title("Backward selection: AIC after removing the least significant feature group")
save("v2_12_backward_selection")

with open(os.path.join(DATA_DIR, "logit_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\nSaved data/logit_summary.json and figures v2_11, v2_12")
