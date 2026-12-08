# -*- coding: utf-8 -*-
"""
STEP 2 - DATA CLEANING  (warehouse "silver" layer)
Professor's checklist: missing data, bad values, rows that cannot answer the question,
and rows that LEAK the answer.

QUESTION: "A victim has just reported a stolen bike. How likely is it to be recovered?"
-> keep VICTIM theft reports with a KNOWN outcome; use only facts known at report time.

Every raw row is KEPT in the silver table with an EXCLUSION_REASON, so nothing disappears
without a written reason (data lineage). The model only reads rows with IN_SCOPE = 1.

Input : raw CSV
Output: outputs/data/silver_thefts.csv   every raw row, cleaned columns, IN_SCOPE, EXCLUSION_REASON
        outputs/data/make_map.csv        raw brand spelling -> clean brand (+ rule used)
        outputs/tables/02_*, outputs/figures/02_*
"""
# %% Setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common as c

raw = c.load_raw()
findings = []

# %% 1. Rows: which records answer the question? (first matching reason wins)
c.section("1. ROW RULES")
rec_type = pd.Series(c.record_type(raw["PRIMARY_OFFENCE"]), index=raw.index)
reason = pd.Series("", index=raw.index, dtype=object)
reason[raw["OCC_YEAR"] < c.FIRST_YEAR] = "theft before 2014"
# the file ends part-way through its last month: late reports from that month are not in it yet,
# and its bikes had only days to be recovered -> keep whole months only
occ_month = pd.to_datetime(raw["OCC_DATE"], format=c.DATE_FORMAT, errors="coerce").dt.to_period("M")
LAST_MONTH = pd.to_datetime(raw["REPORT_DATE"], format=c.DATE_FORMAT, errors="coerce").max().to_period("M") - 1
reason[(reason == "") & (occ_month > LAST_MONTH)] = "incomplete last month"
print(f"Last complete month in the file: {LAST_MONTH} (the file ends during {LAST_MONTH + 1})")
reason[(reason == "") & (raw["STATUS"] == "UNKNOWN")] = "outcome UNKNOWN"
reason[(reason == "") & (rec_type == "found / seized")] = "LEAK: found / seized property"
reason[(reason == "") & (rec_type == "police-initiated")] = "LEAK: police-initiated record"
dup = raw.drop(columns=["OBJECTID"]).duplicated(keep="first")
reason[(reason == "") & dup] = "exact duplicate row"
in_scope = reason == ""

RULES = [("theft before 2014", "earlier years are only a few late reports"),
         ("incomplete last month", "file ends mid-month: late reports missing, too little time to be recovered"),
         ("outcome UNKNOWN", "no answer to learn from (mostly found property)"),
         ("LEAK: found / seized property", "police already had the bike: 57% 'recovered'"),
         ("LEAK: police-initiated record", "arrests, probation orders...: 11.5% 'recovered'"),
         ("exact duplicate row", "same bike entered twice")]
funnel, left = [{"step": "raw police file", "removed": 0, "rows_left": len(raw),
                 "recovered_left": int((raw["STATUS"] == "RECOVERED").sum()), "why": "as downloaded"}], len(raw)
for rule, why in RULES:
    n = int((reason == rule).sum())
    left -= n
    keep = ~reason.isin([r for r, _ in RULES[:RULES.index((rule, why)) + 1]])
    funnel.append({"step": f"remove: {rule}", "removed": n, "rows_left": left,
                   "recovered_left": int(((raw["STATUS"] == "RECOVERED") & keep).sum()), "why": why})
funnel = pd.DataFrame(funnel)
funnel["recovered_%"] = (funnel["recovered_left"] / funnel["rows_left"] * 100).round(2)
print(funnel.to_string(index=False))
c.save_table(funnel, "02_row_funnel", index=False)
assert left == in_scope.sum()
findings.append(f"Rows: {len(raw):,} raw -> {in_scope.sum():,} victim theft reports with a known outcome "
                f"({funnel['recovered_left'].iloc[-1]} recovered, {funnel['recovered_%'].iloc[-1]:.2f}%). "
                f"Leaky rows removed: {(reason == 'LEAK: found / seized property').sum()} found/seized + "
                f"{(reason == 'LEAK: police-initiated record').sum()} police-initiated.")

fig, ax = plt.subplots(figsize=(9.5, 3.8))
ax.barh(funnel["step"][::-1], funnel["rows_left"][::-1], color=c.BLUE, height=0.6)
for i, (n, r) in enumerate(zip(funnel["rows_left"][::-1], funnel["recovered_left"][::-1])):
    ax.text(n, i, f"  {n:,}  ({r} recovered)", va="center", color=c.INK)
ax.set_xlim(0, funnel["rows_left"].max() * 1.35)
ax.set_xlabel("rows left")
ax.set_title("Which rows answer the question, rule by rule")
c.save_fig("02_row_funnel")

# %% 2. Is removing UNKNOWN fair?
c.section("2. WHO ARE THE UNKNOWN ROWS?")
unk_types = rec_type[(raw["STATUS"] == "UNKNOWN") & (raw["OCC_YEAR"] >= c.FIRST_YEAR)].value_counts()
print(unk_types.to_string())
findings.append(f"UNKNOWN status: {unk_types.sum()} rows (2014+); {unk_types.get('found / seized', 0)} are found/seized "
                f"property and only {unk_types.get('theft report', 0)} are victim reports "
                f"({unk_types.get('theft report', 0) / in_scope.sum() * 100:.1f}% of kept rows) -> safe to remove. "
                "Labelling them 'not recovered' (as one team version did) would be wrong.")

# %% 3. Leakage check: a blank cost
c.section("3. LEAKAGE CHECK: A BLANK COST")
scope = raw[in_scope].assign(RECOVERED=lambda d: (d["STATUS"] == "RECOVERED").astype(int))
cost = pd.to_numeric(scope["BIKE_COST"], errors="coerce")
scope["COST_STATE"] = np.select([cost.isna(), cost <= 0], ["blank", "$0"], "cost given")
cost_state = c.rate_table(scope, "COST_STATE")
print(cost_state.to_string())
c.save_table(cost_state, "02_leakage_blank_cost")
findings.append(f"Blank cost: {cost_state.loc['blank', 'rate_%']:.2f}% recovered vs {cost_state.loc['cost given', 'rate_%']:.2f}% "
                "with a cost -> likely filled in after the bike was found. Blank and $0 both become 'unknown' "
                "(filled with the median); NO 'cost is missing' flag is created.")

# %% 4. Clean every column
c.section("4. COLUMN CLEANING")
make_map = c.build_make_map(raw.loc[in_scope, "BIKE_MAKE"])
make_map.to_csv(c.DATA / "make_map.csv", index=False)
feat = c.clean_features(raw, make_map)
f_in = feat[in_scope]
speed = pd.to_numeric(scope["BIKE_SPEED"], errors="coerce")
lat = pd.to_numeric(scope["LAT_WGS84"], errors="coerce")
merged = make_map[make_map["rule"].isin(["unique prefix", "manual abbreviation / typo", "only spaces differ"])]
log = pd.DataFrame([
    ("BIKE_MAKE", "same brand written many ways (GI / GIAN / GIANT); 'UNKNOWN' words",
     "unknown words -> missing; abbreviations merged (spelling rules only, never the outcome)",
     f"{scope['BIKE_MAKE'].nunique():,} spellings", f"{f_in['BIKE_MAKE'].nunique():,} brands", int(merged['bikes'].sum())),
    ("BIKE_COLOUR", "codes such as BLK, BLKRED, DBL", "main colour as a word + MULTI_COLOUR flag",
     f"{scope['BIKE_COLOUR'].nunique()} codes", f"{f_in['BIKE_COLOUR'].nunique()} colours", int(f_in['MULTI_COLOUR'].sum())),
    ("BIKE_COST", "$0 values, typos up to $1M+, very skewed", f"$0 -> missing, cap ${c.COST_CAP:,}, log(1 + cost)",
     f"{int((cost <= 0).sum()):,} at $0", f"{f_in['LOG_BIKE_COST'].isna().mean() * 100:.1f}% missing (filled in model)",
     int((cost <= 0).sum() + (cost > c.COST_CAP).sum())),
    ("BIKE_SPEED", "mixes number of gears with top speed in km/h", f"BIKE_GEARS (0-{c.MAX_GEARS}) + SPEED_IS_KMH flag",
     f"{int((speed > c.MAX_GEARS).sum()):,} values over {c.MAX_GEARS}", "two clean columns", int((speed > c.MAX_GEARS).sum())),
    ("OCC_HOUR", "23:00 and 00:00 are far apart as numbers", "HOUR_SIN + HOUR_COS", "0-23", "2 columns", int(in_scope.sum())),
    ("OCC_DATE / REPORT_DATE", "delay before reporting is not a column", "days between them, negative -> 0, log(1 + days)",
     "two dates", "LOG_REPORT_DELAY", int(in_scope.sum())),
    ("LAT / LONG", "0,0 and points outside Toronto", "outside the Toronto box -> missing; + KM_FROM_DOWNTOWN",
     f"{int((~lat.between(*c.TORONTO_BOX['lat'])).sum())} bad", f"{f_in['LATITUDE'].isna().sum()} missing", int(f_in['LATITUDE'].isna().sum())),
    ("NEIGHBOURHOOD / DIVISION", "'NSA' = not specified", "NSA -> missing", "NSA", "missing",
     int(f_in['NEIGHBOURHOOD'].isna().sum())),
    ("all text columns", "case, spaces, punctuation differ", "upper case, letters/digits only, single spaces", "-", "-",
     int(in_scope.sum())),
], columns=["column", "problem", "fix", "before", "after", "rows_affected"])
print(log.to_string(index=False))
c.save_table(log, "02_column_cleaning_log", index=False)
print("\nLargest brand merges:\n" + merged.sort_values("bikes", ascending=False).head(10).to_string(index=False))
findings.append(f"BIKE_MAKE: {scope['BIKE_MAKE'].nunique():,} spellings -> {f_in['BIKE_MAKE'].nunique():,} brands "
                f"({int(merged['bikes'].sum()):,} bikes merged, e.g. GI -> GIANT). BIKE_COLOUR: "
                f"{scope['BIKE_COLOUR'].nunique()} codes -> {f_in['BIKE_COLOUR'].nunique()} colours.")
findings.append(f"Location kept and cleaned: premises, location type, division, neighbourhood, latitude/longitude "
                f"(+ km from downtown); {f_in['LATITUDE'].isna().sum()} kept rows have no usable coordinates.")

# %% 5. Missing values after cleaning (filled later INSIDE the model pipeline)
c.section("5. MISSING VALUES AFTER CLEANING (kept rows)")
miss = (f_in.isna().mean() * 100).round(2).sort_values(ascending=False)
miss = miss[miss > 0]
print(miss.to_string())
c.save_table(miss.rename("missing_%").to_frame(), "02_missing_after_cleaning")
findings.append("Missing values are filled INSIDE the model pipeline from the training fold only (categories -> "
                f"'MISSING', numbers -> median). Most missing: {', '.join(f'{k} {v:.1f}%' for k, v in miss.head(3).items())}.")

# %% 6. Save the silver table (every raw row)
c.section("6. SAVE THE SILVER TABLE")
silver = pd.concat([
    raw[["OBJECTID", "EVENT_UNIQUE_ID", "OCC_DATE", "REPORT_DATE", "STATUS", "PRIMARY_OFFENCE",
         "HOOD_158", "BIKE_MODEL"]].rename(columns={"OBJECTID": "theft_id"}),
    pd.DataFrame({"RECORD_TYPE": rec_type, "IN_SCOPE": in_scope.astype(int), "EXCLUSION_REASON": reason.replace("", None),
                  "RECOVERED": np.where(raw["STATUS"] == "UNKNOWN", np.nan, (raw["STATUS"] == "RECOVERED").astype(int))}),
    feat], axis=1)
assert silver["theft_id"].is_unique
silver.to_csv(c.DATA / "silver_thefts.csv", index=False)
print(f"Saved outputs/data/silver_thefts.csv: {len(silver):,} rows ({in_scope.sum():,} in scope) x {silver.shape[1]} columns")

c.write_findings("02", findings)
c.log_run("02_cleaning", rows_raw=len(raw), rows_in_scope=int(in_scope.sum()),
          recovered_in_scope=int(scope["RECOVERED"].sum()))
