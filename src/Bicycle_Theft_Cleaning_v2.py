# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CLEANING VERSION 2 - a deeper look at the data quality

WHY A VERSION 2?
    Version 1 (Bicycle_Theft_Data_Modelling.py) already removes leakage, fixes costs
    and fills missing values. Version 2 looks deeper:
      1. UNKNOWN status   - who are these rows? Is removing them fair?
      2. Duplicates       - are some bikes recorded twice?
      3. Row filters      - the same filters as version 1 (40,564 rows)
      4. BIKE_MAKE        - one brand written many ways
      5. BIKE_COLOUR      - colour codes and two-colour bikes
      6. Theft hour       - too many thefts at exactly 00:00 and 12:00? (chi-square)
      7. Outliers in cost - the 1.5 x IQR boxplot rule
      8. Missing values   - raw vs version 1 vs version 2
      9. Save the clean data, keeping the SAME test bikes as version 1

    Every section starts with the QUESTION it answers and ends with a DECISION.
    No rule here looks at whether a bike was recovered, so the cleaning cannot
    leak the answer (the recovery numbers are only shown to describe the data).

RUN IT WITH THE ANACONDA PYTHON (Spyder or VS Code).
"""

# =============================================================================
# SETUP
# =============================================================================
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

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
sys.path.insert(0, os.path.join(FOLDER, "src"))
import bike_features as bf
import bike_cleaning_v2 as cv2

csv_files = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv")]
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
if not bike_files:
    raise FileNotFoundError(f"No bicycle CSV file in {FOLDER}")
CSV_PATH = os.path.join(FOLDER, "data", bike_files[0])

FIG_DIR = os.path.join(FOLDER, "figures", "v2")
DATA_DIR = os.path.join(FOLDER, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")

GREEN, RED, GREY, ORANGE = "#27ae60", "#c0392b", "#7f8c8d", "#e67e22"
summary = {}                                  # key numbers, saved as JSON for the report


def save(name):
    """Fit the chart neatly, save it as a PNG in figures/v2, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":      # show only in an interactive window
        plt.show()
    plt.close()


def chi_square(table):
    """Chi-square test of independence -> (chi2, p-value, degrees of freedom)."""
    chi2, p, dof, _ = chi2_contingency(table)
    return chi2, p, dof


# %% 0. Load the data
# =============================================================================
# SECTION 0 - LOAD (same as version 1: 2014 onwards)
# =============================================================================
raw_all = pd.read_csv(CSV_PATH, low_memory=False)
raw_all.columns = raw_all.columns.str.strip().str.upper()
print(f"Rows loaded: {len(raw_all):,}")

df = raw_all[raw_all["OCC_YEAR"] >= 2014].copy()
df["STATUS"] = df["STATUS"].astype(str).str.strip().str.upper()
offence = df["PRIMARY_OFFENCE"].astype(str).str.upper()
# Three kinds of record (see section 3):
#   theft report             - a VICTIM lost a bike: theft, break and enter, robbery
#   found / possession record - police found or seized a bike (removed in version 1 already)
#   police-initiated record   - every other offence (probation breach, drugs, trespass, "PROPERTY -
#                               RECOVERED" ...): police already had the bike, so "recovered" leaks the answer
VICTIM_OFFENCE = r"^(THEFT|B&E|ROBBERY)"
df["RECORD_TYPE"] = np.select(
    [offence.str.contains("FOUND|POSSESSION", regex=True), offence.str.contains(VICTIM_OFFENCE, regex=True)],
    ["found / possession record", "theft report"], "police-initiated record")
print(f"2014 onwards: {len(df):,}")
summary["rows_loaded"] = len(raw_all)
summary["rows_2014_on"] = len(df)


# %% 1. UNKNOWN status - deep dive
# =============================================================================
# SECTION 1 - THE UNKNOWN STATUS ROWS
# QUESTION: Who are the rows with STATUS = UNKNOWN, and is it fair to remove them?
# We cannot give them a category: STATUS is the answer the model must learn, so
# guessing it would mean inventing the answer.
# Instead we check:
#   a) what KIND of records they are (theft reports or found-property records)
#   b) whether the real theft reports with UNKNOWN status look different from the
#      others (chi-square / Mann-Whitney). If they do not, removing them does not
#      bias the data (statisticians call this "missing completely at random").
# =============================================================================
status_by_type = pd.crosstab(df["RECORD_TYPE"], df["STATUS"], margins=True, margins_name="total")
print("\nSTATUS by record type:")
display(status_by_type)

unknown = df["STATUS"] == "UNKNOWN"
unknown_found = int((unknown & (df["RECORD_TYPE"] != "theft report")).sum())
unknown_theft = int((unknown & (df["RECORD_TYPE"] == "theft report")).sum())
print(f"\nUNKNOWN rows: {int(unknown.sum()):,}")
print(f"  found / possession records : {unknown_found:,} "
      f"({unknown_found / unknown.sum() * 100:.0f}%) - removed anyway as leakage")
print(f"  real theft reports         : {unknown_theft:,}")

# b) do UNKNOWN theft reports differ from theft reports with a known outcome?
thefts = df[df["RECORD_TYPE"] == "theft report"].copy()
thefts["IS_UNKNOWN"] = (thefts["STATUS"] == "UNKNOWN").astype(int)
tests = []
for col in ["OCC_YEAR", "PREMISES_TYPE", "BIKE_TYPE", "OCC_MONTH"]:
    chi2, p, dof = chi_square(pd.crosstab(thefts[col].fillna("MISSING"), thefts["IS_UNKNOWN"]))
    tests.append({"feature": col, "test": "chi-square", "statistic": round(chi2, 1), "p_value": p})
cost = pd.to_numeric(thefts["BIKE_COST"], errors="coerce").where(lambda c: c > 0)
u = mannwhitneyu(cost[thefts["IS_UNKNOWN"] == 1].dropna(), cost[thefts["IS_UNKNOWN"] == 0].dropna())
tests.append({"feature": "BIKE_COST", "test": "Mann-Whitney U", "statistic": round(u.statistic, 0),
              "p_value": u.pvalue})
unknown_tests = pd.DataFrame(tests)
unknown_tests["different? (p < 0.05)"] = np.where(unknown_tests["p_value"] < 0.05, "yes", "no")
print("\nDo UNKNOWN theft reports look different from the others?")
display(unknown_tests.round({"p_value": 4}))

year_rate = thefts.groupby("OCC_YEAR")["IS_UNKNOWN"].mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
parts = pd.Series({"found, seized or\npolice-initiated (leakage)": unknown_found,
                   "real theft\nreports": unknown_theft})
axes[0].bar(parts.index, parts.values, color=[GREY, ORANGE])
for i, v in enumerate(parts.values):
    axes[0].text(i, v + 5, f"{v:,}\n({v / parts.sum() * 100:.0f}%)", ha="center", va="bottom")
axes[0].set_title(f"What are the {int(unknown.sum()):,} UNKNOWN-status rows?")
axes[0].set_ylabel("rows")
axes[0].set_ylim(0, parts.max() * 1.25)
axes[1].bar(year_rate.index.astype(int), year_rate.values, color=ORANGE)
axes[1].axhline(thefts["IS_UNKNOWN"].mean() * 100, color=RED, ls="--",
                label=f"average {thefts['IS_UNKNOWN'].mean() * 100:.2f}%")
axes[1].set_title("UNKNOWN status among real theft reports, by year")
axes[1].set_ylabel("% of theft reports")
axes[1].legend()
save("v2_01_unknown_status")

summary["unknown_rows"] = int(unknown.sum())
summary["unknown_found_or_possession"] = unknown_found
summary["unknown_real_thefts"] = unknown_theft
summary["unknown_tests"] = unknown_tests.assign(p_value=unknown_tests["p_value"].round(4)).to_dict("records")
print("""
DECISION: remove UNKNOWN status. Most of these rows are found-property records that are
removed anyway (leakage). The real theft reports with UNKNOWN status are a small share;
the tests above show where they differ, which we report honestly. A later step also
trains the model with UNKNOWN counted as "not recovered" to show the effect.""")


# %% 2. Duplicates
# =============================================================================
# SECTION 2 - DUPLICATES
# QUESTION: Is any bike recorded twice?
# OBJECTID is a row number, so we compare every OTHER column.
# =============================================================================
same = df.drop(columns=["OBJECTID", "RECORD_TYPE"]).duplicated(keep=False)
dup_extra = int(df.drop(columns=["OBJECTID", "RECORD_TYPE"]).duplicated(keep="first").sum())
dup_groups = df[same].groupby("EVENT_UNIQUE_ID").size()
print(f"\nRows identical to another row (except OBJECTID): {int(same.sum()):,} "
      f"in {len(dup_groups):,} groups ({dup_extra:,} extra copies)")
print(f"Recovered among them: {int((df.loc[same, 'STATUS'] == 'RECOVERED').sum()):,}  "
      f"(EVENT_UNIQUE_ID is one of the compared columns, so each copy is in the same police report)")
print("""
DECISION: keep them. Two identical bikes can really be stolen together (for example a
couple's matching bikes), and the police data gives no way to tell. Because the
train/test split keeps every police report together, a copy can never be in both the
training and the test data, so it cannot make the test score look better.""")
summary["duplicate_rows_identical"] = int(same.sum())
summary["duplicate_extra_copies"] = dup_extra


# %% 3. Row filters and a second leakage check
# =============================================================================
# SECTION 3 - WHICH RECORDS ARE REAL VICTIM REPORTS?
# QUESTION: Version 1 removed offences containing FOUND or POSSESSION. Do other offence
# types also describe bikes the police ALREADY HAD (e.g. seized during an arrest)?
# If so, "recovered" is known before any search starts: leakage.
# Rule: keep only offences where a victim lost the bike (THEFT..., B&E..., ROBBERY...).
# =============================================================================
known = df[df["STATUS"] != "UNKNOWN"].copy()
known["RECOVERED"] = (known["STATUS"] == "RECOVERED").astype(int)
by_type = known.groupby("RECORD_TYPE")["RECOVERED"].agg(bikes="size", recovered="sum")
by_type["recovery_%"] = (by_type["recovered"] / by_type["bikes"] * 100).round(2)
print("\nRecovery rate by kind of record (known outcome only):")
display(by_type)
police = known[known["RECORD_TYPE"] == "police-initiated record"]
top_police = (police.groupby("PRIMARY_OFFENCE")["RECOVERED"].agg(bikes="size", recovered="sum")
              .sort_values("recovered", ascending=False).head(8))
print("\nPolice-initiated offences with the most 'recovered' bikes:")
display(top_police)

df = known[known["RECORD_TYPE"] == "theft report"].copy()
print(f"\nRows used for modelling (victim theft reports): {len(df):,}, recovered: {df['RECOVERED'].sum():,} "
      f"({df['RECOVERED'].mean() * 100:.2f}%)")
summary["rows_model"] = len(df)
summary["recovered"] = int(df["RECOVERED"].sum())
summary["rows_without_found"] = int((known["RECORD_TYPE"] != "found / possession record").sum())
summary["leakage_check"] = {
    "by_type": {k: {"bikes": int(r["bikes"]), "recovered": int(r["recovered"]), "rate": float(r["recovery_%"])}
                for k, r in by_type.iterrows()},
    "police_removed": int(len(police)), "police_recovered": int(police["RECOVERED"].sum()),
    "top_police": [{"offence": k, "bikes": int(r["bikes"]), "recovered": int(r["recovered"])}
                   for k, r in top_police.iterrows()]}

# Cost: a BLANK cost is not the same as a $0 cost
cost_raw = pd.to_numeric(df["BIKE_COST"], errors="coerce")
df["COST_STATE"] = np.select([cost_raw.isna(), cost_raw <= 0], ["blank", "$0"], "cost given")
cost_state = df.groupby("COST_STATE")["RECOVERED"].agg(bikes="size", recovered="sum")
cost_state["recovery_%"] = (cost_state["recovered"] / cost_state["bikes"] * 100).round(2)
make_known = df.assign(MAKE_KNOWN=cv2.apply_make_map(df["BIKE_MAKE"], cv2.build_make_map(df["BIKE_MAKE"])).notna()) \
    .groupby(["COST_STATE", "RECOVERED"])["MAKE_KNOWN"].mean().mul(100).round(1)
print("\nRecovery rate by cost state:")
display(cost_state)
print("Brand known (%) by cost state and outcome:")
display(make_known.unstack())
summary["cost_states"] = {k: {"bikes": int(r["bikes"]), "recovered": int(r["recovered"]), "rate": float(r["recovery_%"])}
                          for k, r in cost_state.iterrows()}
summary["cost_blank_brand_known"] = {"recovered": float(make_known.get(("blank", 1), np.nan)),
                                     "not_recovered": float(make_known.get(("blank", 0), np.nan))}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
order = ["theft report", "found / possession record", "police-initiated record"]
bt = by_type.reindex(order)
axes[0].bar(["victim theft\nreports", "found or seized\n(removed in v1)", "police-initiated\n(removed in v2)"],
            bt["recovery_%"], color=[GREEN, GREY, RED])
for i, (r, n) in enumerate(zip(bt["recovery_%"], bt["bikes"])):
    axes[0].text(i, r + 0.4, f"{r:.1f}%\n({n:,} bikes)", ha="center")
axes[0].set_ylim(0, bt["recovery_%"].max() * 1.3)
axes[0].set_ylabel("% recovered")
axes[0].set_title("Recovery rate by kind of police record")
cs = cost_state.reindex(["cost given", "blank", "$0"])
axes[1].bar(["cost given", "cost blank", "cost $0"], cs["recovery_%"], color=[GREEN, ORANGE, GREY])
for i, (r, n) in enumerate(zip(cs["recovery_%"], cs["bikes"])):
    axes[1].text(i, r + 0.08, f"{r:.2f}%\n({n:,} bikes)", ha="center")
axes[1].set_ylim(0, cs["recovery_%"].max() * 1.35)
axes[1].set_title("Victim reports: recovery rate by cost state")
save("v2_13_leakage_check")
ratio = by_type.loc["police-initiated record", "recovery_%"] / by_type.loc["theft report", "recovery_%"]
print(f"""
DECISION: keep only victim theft reports (THEFT, B&E, ROBBERY). Police-initiated records are
recovered {ratio:.0f} times as often as victim reports, because the police already had the bike.""")
print("""
A BLANK cost is recovered far more often than a $0 cost or a known cost. Recovered bikes with a
blank cost usually still have a brand: consistent with a record completed from the bike itself
after it was found (brand visible, price unknown). This cannot be proven from the data, so
"cost missing" is NOT used as a feature; blanks and $0 are both filled with the training median.""")


# %% 4. BIKE_MAKE
# =============================================================================
# SECTION 4 - BIKE_MAKE: ONE BRAND, MANY SPELLINGS
# QUESTION: Is "GI" the same brand as "GIANT"?
# The police data mixes 2-letter codes, words cut to 4 letters and full names.
# The rules are in bike_cleaning_v2.build_make_map (spelling only, never the outcome).
# =============================================================================
make_map = cv2.build_make_map(df["BIKE_MAKE"])
make_map.to_csv(os.path.join(DATA_DIR, "v2_make_map.csv"), index=False)

before = cv2.tidy_make(df["BIKE_MAKE"])
after = cv2.apply_make_map(df["BIKE_MAKE"], make_map)
by_rule = make_map.groupby("rule")["rows"].agg(["count", "sum"]).rename(
    columns={"count": "spellings", "sum": "rows"}).sort_values("rows", ascending=False)
print("\nBIKE_MAKE rules used:")
display(by_rule)
merged = make_map[make_map["rule"].isin(["unique prefix", "manual abbreviation"])]
print("\nBiggest merges (raw spelling -> clean brand):")
display(merged.sort_values("rows", ascending=False).head(20)[["raw", "clean", "rule", "rows"]])

top_brands = after.value_counts().head(15)
make_stats = {
    "distinct_before": int(df["BIKE_MAKE"].nunique()),
    "distinct_after": int(after.nunique()),
    "missing_before_pct": round(df["BIKE_MAKE"].isna().mean() * 100, 1),
    "missing_after_pct": round(after.isna().mean() * 100, 1),
    "rows_merged": int(merged["rows"].sum()),
    # share of the known-brand bikes covered by the 30 most common names
    "top30_cover_before_pct": round(before[before != ""].value_counts().head(30).sum()
                                    / (before != "").sum() * 100, 1),
    "top30_cover_after_pct": round(after.value_counts().head(30).sum() / after.notna().sum() * 100, 1),
}
print("\nBIKE_MAKE before vs after:", make_stats)
summary["bike_make"] = make_stats


# %% 5. BIKE_COLOUR
# =============================================================================
# SECTION 5 - BIKE_COLOUR: CODES AND TWO-COLOUR BIKES
# QUESTION: Are BLK, BLKRED and BLKWHI three colours, or one main colour?
# =============================================================================
colour_main, multi = cv2.clean_colour(df["BIKE_COLOUR"])
colour_stats = {
    "distinct_before": int(df["BIKE_COLOUR"].nunique()),
    "distinct_after": int(colour_main.nunique()),
    "two_colour_bikes": int(multi.sum()),
    "missing_pct": round(colour_main.isna().mean() * 100, 1),
}
print("\nBIKE_COLOUR before vs after:", colour_stats)
display(colour_main.value_counts().head(12).to_frame("bikes"))
summary["bike_colour"] = colour_stats

outcome = make_map.assign(outcome=make_map["rule"].map(
    lambda r: "merged into its brand" if r in ("unique prefix", "manual abbreviation")
    else "already a clean brand name" if r == "full brand name"
    else "unknown word -> missing" if r == "unknown word"
    else "ambiguous code, not guessed" if r.startswith("ambiguous")
    else "rare name, kept")).groupby("outcome")["rows"].sum().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
bar_colours = {"merged into its brand": GREEN, "already a clean brand name": "#82e0aa",
               "unknown word -> missing": RED, "ambiguous code, not guessed": ORANGE,
               "rare name, kept": GREY}
axes[0].barh(outcome.index, outcome.values, color=[bar_colours[k] for k in outcome.index])
for i, v in enumerate(outcome.values):
    axes[0].text(v + 150, i, f"{v:,}", va="center")
axes[0].set_xlim(0, outcome.max() * 1.18)
axes[0].set_title(f"What happened to each bike's BIKE_MAKE ({len(df):,} bikes)")
axes[0].set_xlabel("bikes")
top_brands.sort_values().plot.barh(ax=axes[1], color=GREEN)
axes[1].set_title("Top 15 brands after merging spellings")
axes[1].set_xlabel("bikes")
axes[1].set_ylabel("")
fig.suptitle(f"BIKE_MAKE: {make_stats['rows_merged']:,} bikes fixed   |   "
             f"BIKE_COLOUR: {colour_stats['distinct_before']} codes -> "
             f"{colour_stats['distinct_after']} colours, {colour_stats['two_colour_bikes']:,} two-colour bikes",
             fontsize=12, y=1.02)
save("v2_02_make_colour")


# %% 6. Theft hour - default times
# =============================================================================
# SECTION 6 - THEFT HOUR: TOO MANY AT 00:00 AND 12:00?
# QUESTION: When the owner does not know the time, is 00:00 or 12:00 written by default?
# Test: compare each of those hours with the average of the hour before and after.
# A big "excess" means many of those times are probably not real.
# =============================================================================
hour_counts = df["OCC_HOUR"].value_counts().sort_index()
expected = {h: (hour_counts[(h - 1) % 24] + hour_counts[(h + 1) % 24]) / 2 for h in cv2.DEFAULT_HOURS}
excess = {h: int(hour_counts[h] - expected[h]) for h in cv2.DEFAULT_HOURS}
for h in cv2.DEFAULT_HOURS:
    print(f"\n{h:02d}:00 - recorded {hour_counts[h]:,}, expected about {expected[h]:,.0f} "
          f"from the hours around it -> about {excess[h]:,} extra "
          f"({excess[h] / hour_counts[h] * 100:.0f}% of that hour)")

df["HOUR_IS_DEFAULT"] = cv2.hour_is_default(df["OCC_HOUR"])
chi2, p, dof = chi_square(pd.crosstab(df["HOUR_IS_DEFAULT"], df["RECOVERED"]))
rate = df.groupby("HOUR_IS_DEFAULT")["RECOVERED"].mean() * 100
print(f"\nRecovery rate: default hour {rate[1]:.2f}% vs other hours {rate[0]:.2f}% "
      f"(chi-square p = {p:.3f})")
summary["hour_default"] = {"excess_00": excess[0], "excess_12": excess[12],
                           "rows_flagged": int(df["HOUR_IS_DEFAULT"].sum()),
                           "recovery_pct_default": round(rate[1], 2),
                           "recovery_pct_other": round(rate[0], 2), "chi2_p": round(p, 4)}

fig, ax = plt.subplots(figsize=(12, 4.5))
colours = [ORANGE if h in cv2.DEFAULT_HOURS else GREEN for h in hour_counts.index]
ax.bar(hour_counts.index, hour_counts.values, color=colours)
for h in cv2.DEFAULT_HOURS:
    ax.hlines(expected[h], h - 0.4, h + 0.4, colors=RED, linestyles="--")
    ax.text(h, hour_counts[h] + 40, f"+{excess[h]:,}\nextra", ha="center", color=RED)
ax.set_xticks(range(24))
ax.set_xlabel("hour of the theft")
ax.set_ylabel("thefts")
ax.set_title("Thefts by hour - spikes at 00:00 and 12:00 (red dash = expected from neighbouring hours)")
ax.set_ylim(0, hour_counts.max() * 1.18)
save("v2_03_hour_spikes")
print("""
DECISION: keep the hour, and add HOUR_IS_DEFAULT (1 = 00:00 or 12:00) so the model can
tell an uncertain time from a real one.""")


# %% 7. Outliers in bike cost - the IQR rule
# =============================================================================
# SECTION 7 - OUTLIERS IN BIKE COST (boxplots and the 1.5 x IQR rule)
# QUESTION: Which costs are outliers, and is our $15,000 cap reasonable?
# IQR = Q3 - Q1. An outlier is below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR.
# =============================================================================
cost = pd.to_numeric(df["BIKE_COST"], errors="coerce").where(lambda c: c > 0).dropna()


def iqr_fences(values):
    q1, q3 = np.percentile(values, [25, 75])
    return q1, q3, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


q1, q3, low, high = iqr_fences(cost)
lq1, lq3, llow, lhigh = iqr_fences(np.log1p(cost))
iqr = {
    "raw_Q1": q1, "raw_Q3": q3, "raw_upper_fence": high,
    "raw_outliers": int((cost > high).sum()),
    "log_upper_fence_dollars": float(np.expm1(lhigh)),
    "log_outliers_high": int((np.log1p(cost) > lhigh).sum()),
    "log_outliers_low": int((np.log1p(cost) < llow).sum()),
    "log_lower_fence_dollars": float(np.expm1(llow)),
    "above_cap": int((cost > bf.COST_CAP).sum()),
}
print(f"\nRaw cost:  Q1 ${q1:,.0f}, Q3 ${q3:,.0f}, upper fence ${high:,.0f} "
      f"-> {iqr['raw_outliers']:,} 'outliers' ({iqr['raw_outliers'] / len(cost) * 100:.1f}% of bikes)")
print(f"Log cost:  fences ${iqr['log_lower_fence_dollars']:,.0f} to ${iqr['log_upper_fence_dollars']:,.0f} "
      f"-> {iqr['log_outliers_low']:,} low and {iqr['log_outliers_high']:,} high outliers")
print(f"Our cap:   ${bf.COST_CAP:,} -> {iqr['above_cap']:,} bikes capped")
summary["cost_iqr"] = {k: (round(v, 0) if isinstance(v, float) else v) for k, v in iqr.items()}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(x=cost, ax=axes[0], color="#f5b7b1")
axes[0].axvline(high, color=RED, ls="--", label=f"1.5 x IQR fence ${high:,.0f}")
axes[0].axvline(bf.COST_CAP, color=GREEN, ls="-", label=f"our cap ${bf.COST_CAP:,}")
axes[0].set_xscale("log")
axes[0].set_title("Bike cost (raw $, log axis): the raw IQR rule flags normal good bikes")
axes[0].set_xlabel("cost ($)")
axes[0].legend(loc="lower left", fontsize=8)
sns.boxplot(x=np.log1p(cost), ax=axes[1], color="#abebc6")
axes[1].axvline(lhigh, color=RED, ls="--", label=f"1.5 x IQR fence ${iqr['log_upper_fence_dollars']:,.0f}")
axes[1].axvline(np.log1p(bf.COST_CAP), color=GREEN, label=f"our cap ${bf.COST_CAP:,}")
axes[1].set_title("log(1 + cost): the IQR rule on the scale the model uses")
axes[1].set_xlabel("log(1 + cost)")
axes[1].legend(loc="lower left", fontsize=8)
save("v2_04_cost_iqr")
print("""
DECISION: the cost is very skewed, so the IQR rule on raw dollars marks thousands of
ordinary good bikes as "outliers" - deleting them would throw away real data. On the log
scale (the one the model uses) the IQR rule flags far fewer bikes. We keep every bike,
use log(1 + cost), and keep the $15,000 cap only for the few obvious typing mistakes.""")


# %% 8. Missing values: raw vs version 1 vs version 2
# =============================================================================
# SECTION 8 - MISSING VALUES (how missing values are generated; deletion vs imputation)
# QUESTION: How much is really missing once hidden "unknown" values are counted?
#   raw        -> only empty cells
#   version 1  -> plus hidden words (UNKNOWN, NSA, ?, ...), $0 cost, km/h in gears
#   version 2  -> plus the brand codes that mean unknown (UK, NO, ZZZ ...)
# =============================================================================
make_map_loaded = cv2.load_make_map(os.path.join(DATA_DIR, "v2_make_map.csv"))
X1 = bf.clean_features(df)
X2 = cv2.clean_features_v2(df, make_map_loaded)
raw_cols = {"PREMISES_TYPE": "PREMISES_TYPE", "LOCATION_TYPE": "LOCATION_TYPE",
            "NEIGHBOURHOOD_158": "NEIGHBOURHOOD_158", "BIKE_TYPE": "BIKE_TYPE",
            "BIKE_MAKE": "BIKE_MAKE", "BIKE_COLOUR": "BIKE_COLOUR",
            "LOG_BIKE_COST": "BIKE_COST", "BIKE_GEARS": "BIKE_SPEED"}
missing = pd.DataFrame({
    "raw (empty cells)": {f: df[c].isna().mean() * 100 for f, c in raw_cols.items()},
    "version 1": {f: X1[f].isna().mean() * 100 for f in raw_cols},
    "version 2": {f: X2[f].isna().mean() * 100 for f in raw_cols},
}).round(1).sort_values("version 2", ascending=False)
print("\nMissing values (% of rows):")
display(missing)
summary["missing_pct"] = missing.to_dict()

ax = missing.plot.barh(figsize=(11, 5.5), color=["#bdc3c7", ORANGE, RED])
ax.invert_yaxis()
ax.set_xlabel("% of rows missing")
ax.set_title("Hidden missing values found: raw file vs cleaning version 1 vs version 2")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=7, padding=2)
save("v2_05_missing_values")
print("""
DECISION (same as version 1, imputation): the model fills missing values inside
its pipeline, using the TRAINING data only - categories get the value "MISSING" (being
unknown can itself carry information), numbers get the median.""")


# %% 9. Save
# =============================================================================
# SECTION 9 - SAVE THE CLEAN DATA (same test bikes as version 1)
# =============================================================================
test_ids = set(pd.read_csv(os.path.join(DATA_DIR, "test_event_ids.csv"))["EVENT_UNIQUE_ID"])
out = X2.copy()
out["RECOVERED"] = df["RECOVERED"].values
out["EVENT_UNIQUE_ID"] = df["EVENT_UNIQUE_ID"].values
out["SPLIT"] = np.where(df["EVENT_UNIQUE_ID"].isin(test_ids), "test", "train")
out.to_csv(os.path.join(DATA_DIR, "clean_v2.csv"), index=False)

split_counts = out.groupby("SPLIT")["RECOVERED"].agg(["size", "sum"])
print("\nSaved data/clean_v2.csv")
display(split_counts)
# Same split as version 1: every test bike comes from a version-1 test report; only the
# police-initiated records removed above are missing from it.
v1_test = len(pd.read_csv(os.path.join(DATA_DIR, "test.csv"), usecols=[0]))
assert set(out.loc[out["SPLIT"] == "test", "EVENT_UNIQUE_ID"]) <= test_ids, "test reports changed"
print(f"Test set: {split_counts.loc['test', 'size']:,} bikes (version 1: {v1_test:,}; "
      f"{v1_test - split_counts.loc['test', 'size']} police-initiated records removed)")
summary["test_removed_vs_v1"] = int(v1_test - split_counts.loc["test", "size"])
summary["split"] = {s: {"rows": int(r["size"]), "recovered": int(r["sum"])}
                    for s, r in split_counts.iterrows()}

with open(os.path.join(DATA_DIR, "v2_cleaning_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=float)
print("Saved data/v2_cleaning_summary.json and data/v2_make_map.csv")
print(f"Figures saved in {FIG_DIR}")
