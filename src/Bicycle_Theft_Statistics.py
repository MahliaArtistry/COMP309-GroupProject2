# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
STATISTICAL ANALYSIS (step 2 of the version-2 analysis)

Statistical tests on the cleaned data (data/clean_v2.csv, made by Bicycle_Theft_Cleaning_v2.py):
    1. PDF / CDF and the normal distribution
    2. Pearson correlation
    3. t-test: recovered vs not recovered
    4. z-test for two proportions
    5. Chi-square: observed vs expected
    6. Conditional probability, odds, odds ratios
    7. Entropy and information gain
    8. Sampling and the central limit theorem (bootstrap)

ONLY THE TRAINING BIKES are used, so the test set stays unseen for the final evaluation.
Significance level: 5% (p < 0.05). Many tests are run, so a few
"significant" results could be chance; the strongest results are far below 0.05.

Outputs: figures/v2/v2_06 ... v2_11 (PNG) and data/statistics_summary.json
(read by the web app's analysis dashboard).
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.contingency_tables import Table2x2

try:
    from IPython.display import display
except ImportError:
    display = print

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
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

GREEN, RED, GREY, ORANGE, BLUE = "#27ae60", "#c0392b", "#7f8c8d", "#e67e22", "#2c6fbb"
ALPHA = 0.05
RNG = np.random.default_rng(42)
out = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def p_text(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


# %% 0. Data: training bikes only
df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), low_memory=False)
tr = df[df["SPLIT"] == "train"].copy()
y = tr["RECOVERED"]
tr["COST"] = np.expm1(tr["LOG_BIKE_COST"])
tr["DELAY_DAYS"] = np.expm1(tr["LOG_REPORT_DELAY"]).round()
print(f"Training bikes: {len(tr):,}, recovered: {int(y.sum())} ({y.mean() * 100:.2f}%)")
out["n"] = int(len(tr))
out["recovered"] = int(y.sum())


# %% 1. PDF / CDF and the normal distribution
# =============================================================================
# QUESTION: What shape do cost and report delay have? Does log(1 + x) make them closer
# to a normal (bell-shaped) distribution, which many methods assume?
# Skewness 0 and excess kurtosis 0 = perfectly normal.
# =============================================================================
shape = []
for label, raw in (("Cost of the bike ($)", tr["COST"]), ("Days until reported", tr["DELAY_DAYS"])):
    v = raw.dropna()
    lv = np.log1p(v)
    shape.append({"feature": label, "skew_raw": float(stats.skew(v)), "kurtosis_raw": float(stats.kurtosis(v)),
                  "skew_log": float(stats.skew(lv)), "kurtosis_log": float(stats.kurtosis(lv)),
                  "normaltest_p_log": float(stats.normaltest(lv).pvalue)})
out["shape"] = shape
display(pd.DataFrame(shape).round(3))
print("Log reduces the skew a lot. With 30,000 bikes even a small departure from normal is 'significant' "
      "(normaltest p < 0.05), so we judge the shape by skewness and the plots, not by the p-value alone.")

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
cost = tr["COST"].dropna()
lc = np.log1p(cost)
sns.histplot(cost[cost < 6000], bins=60, stat="density", ax=axes[0, 0], color=RED)
axes[0, 0].set_title(f"PDF of cost (\\$, shown up to \\$6,000): skewness {stats.skew(cost):.1f}")
axes[0, 0].set_xlabel("cost (\\$)")
sns.histplot(lc, bins=60, stat="density", ax=axes[0, 1], color=GREEN)
xs = np.linspace(lc.min(), lc.max(), 300)
axes[0, 1].plot(xs, stats.norm.pdf(xs, lc.mean(), lc.std()), color="black", lw=2, label="normal curve, same mean and std")
axes[0, 1].set_title(f"PDF of log(1 + cost): skewness {stats.skew(lc):.2f}")
axes[0, 1].set_xlabel("log(1 + cost)")
axes[0, 1].legend()
for grp, colour, name in ((0, GREY, "not recovered"), (1, GREEN, "recovered")):
    v = np.log1p(tr.loc[(y == grp), "COST"].dropna())
    axes[1, 0].plot(np.sort(v), np.arange(1, len(v) + 1) / len(v), color=colour, lw=2, label=name)
axes[1, 0].set_title("CDF of log(1 + cost): recovered vs not recovered")
axes[1, 0].set_xlabel("log(1 + cost)")
axes[1, 0].set_ylabel("share of bikes at or below")
axes[1, 0].legend()
for grp, colour, name in ((0, GREY, "not recovered"), (1, GREEN, "recovered")):
    v = tr.loc[(y == grp), "DELAY_DAYS"].dropna().clip(upper=60)
    axes[1, 1].plot(np.sort(v), np.arange(1, len(v) + 1) / len(v), color=colour, lw=2, label=name)
axes[1, 1].set_title("CDF of days until reported (capped at 60 for the plot)")
axes[1, 1].set_xlabel("days")
axes[1, 1].legend()
save("v2_06_pdf_cdf")


# %% 2. Pearson correlation
# =============================================================================
# QUESTION: Are the numeric features linearly related to each other or to recovery?
# Rule of thumb: |r| > 0.5 = notable correlation. With a 0/1 target, Pearson's r is
# the point-biserial correlation.
# =============================================================================
num_cols = {"LOG_BIKE_COST": "Cost (log)", "BIKE_GEARS": "Gears", "SPEED_IS_KMH": "E-bike speed given",
            "OCC_HOUR": "Hour", "OCC_YEAR": "Year", "LOG_REPORT_DELAY": "Report delay (log)",
            "MULTI_COLOUR": "Two colours", "HOUR_IS_DEFAULT": "Default hour", "RECOVERED": "Recovered"}
corr = tr[list(num_cols)].rename(columns=num_cols).corr(method="pearson")
target_r = []
for col, label in num_cols.items():
    if col == "RECOVERED":
        continue
    sub = tr[[col, "RECOVERED"]].dropna()
    r, p = stats.pearsonr(sub[col], sub["RECOVERED"])
    target_r.append({"feature": label, "r": float(r), "p": float(p), "n": int(len(sub))})
# Gears is only recorded when "E-bike speed given" is 0, so that pair has no variation to correlate:
# Pearson's r is undefined (NaN). It is stored as null ("n/a") - JSON and browsers cannot read NaN.
corr_matrix = [[None if pd.isna(v) else round(float(v), 3) for v in row] for row in corr.values]
out["correlation"] = {"labels": list(corr.columns), "matrix": corr_matrix,
                      "note": "n/a: Gears is only recorded when no e-bike speed is given, so r is undefined for that pair."}
out["target_correlation"] = sorted(target_r, key=lambda d: -abs(d["r"]))
display(pd.DataFrame(out["target_correlation"]).round(4))
strongest = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack().sort_values(ascending=False)
print(f"Strongest correlation between two features: {strongest.index[0]} r = {corr.loc[strongest.index[0]]:.2f}")
print("Every correlation with 'Recovered' is weak (|r| < 0.05): no single number predicts recovery on its own.")

plt.figure(figsize=(9, 7.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .8})
plt.title("Pearson correlation (training bikes)")
save("v2_07_correlation")


# %% 3. t-test (and Mann-Whitney) - recovered vs not recovered
# =============================================================================
# H0: the mean is the same for recovered and not-recovered bikes. Welch's t-test (no equal
# variance assumption). Mann-Whitney U is shown next to it because the raw values are skewed.
# =============================================================================
ttests = []
for col, label in (("LOG_BIKE_COST", "Cost (log)"), ("LOG_REPORT_DELAY", "Report delay (log)"),
                   ("BIKE_GEARS", "Gears"), ("OCC_HOUR", "Hour"), ("OCC_YEAR", "Year")):
    a = tr.loc[y == 1, col].dropna()
    b = tr.loc[y == 0, col].dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b)
    d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)     # Cohen's d (effect size)
    ttests.append({"feature": label, "mean_recovered": float(a.mean()), "mean_not": float(b.mean()),
                   "t": float(t.statistic), "p_t": float(t.pvalue), "p_mw": float(u.pvalue), "cohens_d": float(d),
                   "significant": bool(t.pvalue < ALPHA)})
out["ttests"] = ttests
display(pd.DataFrame(ttests).round(4))
ex = {r["feature"]: r for r in ttests}
print(f"Recovered bikes were reported faster: mean log delay {ex['Report delay (log)']['mean_recovered']:.2f} vs "
      f"{ex['Report delay (log)']['mean_not']:.2f} (t-test p {p_text(ex['Report delay (log)']['p_t'])}).")


# %% 4. z-test for two proportions
# =============================================================================
# H0: the recovery rate is the same in both groups. Large samples (n > 30) -> z-test.
# =============================================================================
groups = {
    "Reported the same day vs later": tr["DELAY_DAYS"] == 0,
    "Cost $1,000 or more vs less": tr["COST"] >= 1000,
    "E-bike (type EL) vs other bikes": tr["BIKE_TYPE"] == "EL",
    "Hour 00:00/12:00 vs other hours": tr["HOUR_IS_DEFAULT"] == 1,
    "Two colours vs one colour": tr["MULTI_COLOUR"] == 1,
}
known = {"Reported the same day vs later": tr["DELAY_DAYS"].notna(), "Cost $1,000 or more vs less": tr["COST"].notna()}
ztests = []
for name, mask in groups.items():
    keep = known.get(name, pd.Series(True, index=tr.index))
    g1, g0 = y[mask & keep], y[~mask & keep]
    z, p = proportions_ztest([g1.sum(), g0.sum()], [len(g1), len(g0)])
    tab = Table2x2(np.array([[g1.sum(), len(g1) - g1.sum()], [g0.sum(), len(g0) - g0.sum()]]))
    lo, hi = tab.oddsratio_confint()
    ztests.append({"comparison": name, "n1": int(len(g1)), "rate1": float(g1.mean()), "n0": int(len(g0)),
                   "rate0": float(g0.mean()), "z": float(z), "p": float(p),
                   "odds1": float(g1.sum() / (len(g1) - g1.sum())), "odds0": float(g0.sum() / (len(g0) - g0.sum())),
                   "odds_ratio": float(tab.oddsratio), "or_lo": float(lo), "or_hi": float(hi),
                   "significant": bool(p < ALPHA)})
out["ztests"] = ztests
display(pd.DataFrame(ztests).round(4))


# %% 5. Chi-square: observed vs expected
# =============================================================================
# H0: bike type and recovery are independent. Expected count = row total x column total / n.
# The standardised residual (observed - expected) / sqrt(expected) shows WHICH types differ:
# about +-2 or more = a notable difference.
# =============================================================================
bt = tr["BIKE_TYPE"].where(tr["BIKE_TYPE"].map(tr["BIKE_TYPE"].value_counts()) >= 100, "other (small)")
obs = pd.crosstab(bt, y)
chi2, p, dof, exp = stats.chi2_contingency(obs)
exp = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
resid = (obs - exp) / np.sqrt(exp)
chi_rows = [{"group": g, "observed": int(obs.loc[g, 1]), "expected": float(exp.loc[g, 1]),
             "bikes": int(obs.loc[g].sum()), "residual": float(resid.loc[g, 1]),
             "contribution": float(((obs - exp) ** 2 / exp).loc[g].sum())} for g in obs.index]
chi_rows.sort(key=lambda r: -r["residual"])
out["chisquare"] = {"feature": "Bike type", "chi2": float(chi2), "p": float(p), "dof": int(dof), "rows": chi_rows}
print(f"\nChi-square, bike type x recovered: chi2 = {chi2:.1f}, dof = {dof}, p = {p_text(p)}")
display(pd.DataFrame(chi_rows).round(2))


# %% 6. Conditional probability, odds and odds ratios (forest plot of section 4)
# =============================================================================
# P(recovered | group); odds = P / (1 - P); odds ratio = odds(group 1) / odds(group 2).
# OR > 1: the event is more likely in group 1. If the 95% CI includes 1, the difference may be chance.
# =============================================================================
zt = pd.DataFrame(ztests).sort_values("odds_ratio")
fig, ax = plt.subplots(figsize=(10, 4.5))
for i, r in enumerate(zt.itertuples()):
    colour = GREEN if r.or_lo > 1 else (RED if r.or_hi < 1 else GREY)
    ax.plot([r.or_lo, r.or_hi], [i, i], color=colour, lw=3)
    ax.plot(r.odds_ratio, i, "o", color=colour, ms=9)
    ax.text(r.or_hi * 1.05, i, f"OR {r.odds_ratio:.2f}  ({r.rate1 * 100:.2f}% vs {r.rate0 * 100:.2f}%)", va="center", fontsize=9)
ax.axvline(1, color="black", ls="--")
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3])
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_yticks(range(len(zt)))
ax.set_yticklabels(zt["comparison"])
ax.set_xlabel("odds ratio (log scale), 95% confidence interval")
ax.set_title("Odds of recovery: group 1 vs group 2 (green = significantly higher, grey = could be chance)")
save("v2_08_odds_ratios")


# %% 7. Entropy and information gain
# =============================================================================
# Entropy H(S) = -p log2 p - q log2 q. Information gain = H(S) - sum(|Sv|/|S| * H(Sv)).
# Numbers are first put into bands (like a decision tree split). Features with many values
# (brand, neighbourhood) get a higher gain partly because they have many values, so the gain
# ratio (gain / split information) is shown as well, as in C4.5.
# =============================================================================
def entropy(s):
    p = s.mean()
    return 0.0 if p in (0, 1) else float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


H = entropy(y)
cost_band = pd.cut(tr["COST"], [0, 250, 500, 1000, 2000, 5000, np.inf], right=False)
delay_band = pd.cut(tr["DELAY_DAYS"], [0, 1, 2, 8, 31, np.inf], right=False)
splits = {"Brand": tr["BIKE_MAKE"], "Neighbourhood": tr["NEIGHBOURHOOD_158"], "Colour": tr["BIKE_COLOUR"],
          "Location type": tr["LOCATION_TYPE"], "Year": tr["OCC_YEAR"], "Bike type": tr["BIKE_TYPE"],
          "Month": tr["OCC_MONTH"], "Premises type": tr["PREMISES_TYPE"], "Day of week": tr["OCC_DOW"],
          "Hour": tr["OCC_HOUR"], "Cost (bands)": cost_band, "Days until reported (bands)": delay_band,
          "Two colours": tr["MULTI_COLOUR"], "Default hour": tr["HOUR_IS_DEFAULT"]}
ig_rows = []
for name, col in splits.items():
    g = col.astype(object).where(col.notna(), "MISSING").astype(str)
    w = g.value_counts(normalize=True)
    cond = sum(w[v] * entropy(y[g == v]) for v in w.index)
    split_info = float(-(w * np.log2(w)).sum())
    ig = H - cond
    ig_rows.append({"feature": name, "values": int(len(w)), "info_gain": float(ig),
                    "gain_ratio": float(ig / split_info) if split_info > 0 else 0.0})
ig_rows.sort(key=lambda r: -r["info_gain"])
out["entropy"] = {"root": H, "rows": ig_rows}
print(f"\nEntropy of 'recovered' (training bikes): {H:.4f} bits (1.0 would be a 50/50 split; ours is very pure)")
display(pd.DataFrame(ig_rows).round(5))

igd = pd.DataFrame(ig_rows).sort_values("info_gain")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
axes[0].barh(igd["feature"], igd["info_gain"], color=BLUE)
axes[0].set_title("Information gain (bits)")
igr = igd.sort_values("gain_ratio")
axes[1].barh(igr["feature"], igr["gain_ratio"], color=GREEN)
axes[1].set_title("Gain ratio (corrects for features with many values)")
save("v2_09_information_gain")


# %% 8. Sampling and the central limit theorem (bootstrap)
# =============================================================================
# Take 5,000 random samples (with replacement) of the training bikes and compute the recovery
# rate each time. By the central limit theorem the sample rates form a bell curve around the
# true rate; its middle 95% is a confidence interval for the rate.
# =============================================================================
yv = y.to_numpy()
boot = np.array([RNG.choice(yv, size=len(yv), replace=True).mean() for _ in range(5000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
se = yv.std(ddof=1) / np.sqrt(len(yv))
out["bootstrap"] = {"rate": float(yv.mean()), "lo": float(lo), "hi": float(hi), "se": float(se),
                    "normal_lo": float(yv.mean() - 1.96 * se), "normal_hi": float(yv.mean() + 1.96 * se),
                    "hist_counts": np.histogram(boot * 100, bins=40)[0].tolist(),
                    "hist_edges": np.histogram(boot * 100, bins=40)[1].round(4).tolist()}
print(f"\nRecovery rate {yv.mean() * 100:.3f}%: bootstrap 95% CI {lo * 100:.3f}% - {hi * 100:.3f}%, "
      f"normal approximation {out['bootstrap']['normal_lo'] * 100:.3f}% - {out['bootstrap']['normal_hi'] * 100:.3f}%")

plt.figure(figsize=(9, 4.5))
sns.histplot(boot * 100, bins=40, stat="density", color=BLUE)
xs = np.linspace(boot.min() * 100, boot.max() * 100, 200)
plt.plot(xs, stats.norm.pdf(xs, yv.mean() * 100, se * 100), color="black", lw=2, label="normal curve (CLT)")
for v in (lo, hi):
    plt.axvline(v * 100, color=RED, ls="--")
plt.title(f"Recovery rate in 5,000 bootstrap samples: 95% CI {lo * 100:.2f}% - {hi * 100:.2f}%")
plt.xlabel("recovery rate (%)")
plt.legend()
save("v2_10_bootstrap")


# %% 9. Save
with open(os.path.join(DATA_DIR, "statistics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, allow_nan=False)        # fail loudly rather than write NaN
print("\nSaved data/statistics_summary.json and figures v2_06 to v2_10 in figures/v2")
