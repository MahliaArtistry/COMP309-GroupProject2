# -*- coding: utf-8 -*-
"""
STEP 1 - DATA EXPLORATION
Professor's checklist: load and describe the data elements (columns, types), statistical
assessment (means, averages, spread), missing-data evaluation, graphs and visualisations,
correlations.

Input : data/Bicycle_Thefts_Open_Data_...csv (raw, untouched)
Output: outputs/tables/01_*.csv, outputs/figures/01_*.png, outputs/tables/01_key_findings.txt
Run   : python pipeline/01_exploration.py   (or cell by cell with the # %% markers)
"""
# %% Setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common as c

raw = c.load_raw()
findings = []

# %% 1. Load and describe the data
c.section("1. LOAD AND DESCRIBE THE DATA")
print(f"Rows: {len(raw):,}   Columns: {raw.shape[1]}")
print(f"Police reports (EVENT_UNIQUE_ID): {raw['EVENT_UNIQUE_ID'].nunique():,} "
      f"-> some reports list more than one bike")
print(f"Theft years: {raw['OCC_YEAR'].min()} to {raw['OCC_YEAR'].max()}")

DESCRIPTIONS = {
    "OBJECTID": "row number (ID)", "EVENT_UNIQUE_ID": "police report number (one report can list several bikes)",
    "OCC_DATE": "date of the theft", "OCC_YEAR": "year of the theft", "OCC_MONTH": "month of the theft",
    "OCC_DOW": "weekday of the theft", "OCC_DAY": "day of month of the theft", "OCC_DOY": "day of year of the theft",
    "OCC_HOUR": "hour of the theft (0-23)", "REPORT_DATE": "date reported to police",
    "REPORT_YEAR": "year reported", "REPORT_MONTH": "month reported", "REPORT_DOW": "weekday reported",
    "REPORT_DAY": "day of month reported", "REPORT_DOY": "day of year reported", "REPORT_HOUR": "hour reported",
    "DIVISION": "police division", "LOCATION_TYPE": "detailed type of place", "PREMISES_TYPE": "type of place (7 groups)",
    "BIKE_MAKE": "brand (free text)", "BIKE_MODEL": "model (free text)", "BIKE_TYPE": "bike type code (MT, RG, EL...)",
    "BIKE_SPEED": "number of gears - or top speed for e-bikes", "BIKE_COLOUR": "colour code (BLK, BLKRED...)",
    "BIKE_COST": "value of the bike ($)", "STATUS": "TARGET: STOLEN / RECOVERED / UNKNOWN",
    "PRIMARY_OFFENCE": "offence on the police record", "HOOD_158": "neighbourhood number (158 model)",
    "NEIGHBOURHOOD_158": "neighbourhood name (158 model)", "HOOD_140": "neighbourhood number (old 140 model)",
    "NEIGHBOURHOOD_140": "neighbourhood name (old 140 model)", "LONG_WGS84": "longitude",
    "LAT_WGS84": "latitude", "x": "map x (web mercator)", "y": "map y (web mercator)"}

dictionary = pd.DataFrame({
    "type": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "missing_%": (raw.isna().mean() * 100).round(2),
    "unique_values": raw.nunique(),
    "example": raw.iloc[1],
    "meaning": pd.Series(DESCRIPTIONS)})
print(dictionary.to_string())
c.save_table(dictionary, "01_data_dictionary")
findings.append(f"{len(raw):,} rows (one per stolen bike), {raw.shape[1]} columns, "
                f"{raw['EVENT_UNIQUE_ID'].nunique():,} police reports, years {raw['OCC_YEAR'].min()}-{raw['OCC_YEAR'].max()}.")

# %% 2. Statistical assessment of the number columns
c.section("2. STATISTICS (numbers)")
num_cols = ["BIKE_COST", "BIKE_SPEED", "OCC_HOUR", "OCC_YEAR", "REPORT_HOUR"]
stats = raw[num_cols].describe().T
stats["median"] = raw[num_cols].median()
stats["skew"] = raw[num_cols].skew()
print(stats.round(2).to_string())
c.save_table(stats.round(2), "01_statistics_numbers")
findings.append(f"BIKE_COST: mean ${raw['BIKE_COST'].mean():,.0f} but median ${raw['BIKE_COST'].median():,.0f} "
                f"(skew {raw['BIKE_COST'].skew():.0f}) -> very skewed, use a log scale.")

cats = ["STATUS", "PREMISES_TYPE", "BIKE_TYPE", "OCC_DOW"]
for col in cats:
    print(f"\n{col}:\n{raw[col].value_counts().to_string()}")

# %% 3. The target: STATUS
c.section("3. THE TARGET (STATUS)")
status = raw["STATUS"].value_counts()
print(status.to_string())
rec_rate = status["RECOVERED"] / status.sum() * 100
findings.append(f"STATUS: {status['STOLEN']:,} stolen, {status['RECOVERED']:,} recovered ({rec_rate:.2f}%), "
                f"{status['UNKNOWN']:,} unknown -> extremely imbalanced classes.")

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(status.index[::-1], status.values[::-1], color=c.BLUE, height=0.6)
for i, v in enumerate(status.values[::-1]):
    ax.text(v, i, f"  {v:,} ({v / status.sum() * 100:.1f}%)", va="center", color=c.INK)
ax.set_xlim(0, status.max() * 1.25)
ax.set_title("STATUS of every stolen bike: recovery is rare")
ax.set_xlabel("bikes")
c.save_fig("01_target_status")

# %% 4. Kind of record - a leakage check
c.section("4. WHAT KIND OF RECORD IS EACH ROW?")
raw["RECORD_TYPE"] = c.record_type(raw["PRIMARY_OFFENCE"])
known = raw[raw["STATUS"] != "UNKNOWN"].assign(RECOVERED=lambda d: (d["STATUS"] == "RECOVERED").astype(int))
by_record = c.rate_table(known, "RECORD_TYPE")
print(by_record.to_string())
c.save_table(by_record, "01_recovery_by_record_type")
findings.append("Only victim THEFT / B&E / ROBBERY reports answer our question. 'Found / seized' records are "
                f"{by_record.loc['found / seized', 'rate_%']:.0f}% recovered and police-initiated records "
                f"{by_record.loc['police-initiated', 'rate_%']:.1f}%, against "
                f"{by_record.loc['theft report', 'rate_%']:.2f}% for theft reports -> they leak the answer and must be removed.")

fig, ax = plt.subplots(figsize=(7, 3))
order = ["theft report", "police-initiated", "found / seized"]
b = by_record.reindex(order)
ax.barh(order[::-1], b["rate_%"][::-1], color=c.BLUE, height=0.6)
for i, (r, n) in enumerate(zip(b["rate_%"][::-1], b["bikes"][::-1])):
    ax.text(r, i, f"  {r:.1f}%  ({n:,} bikes)", va="center", color=c.INK)
ax.set_xlim(0, b["rate_%"].max() * 1.35)
ax.set_xlabel("% recovered")
ax.set_title("Recovery rate by kind of police record")
c.save_fig("01_recovery_by_record_type")

# From here on: victim theft reports from 2014 with a known outcome (the rows our question is about)
victims = known[(known["RECORD_TYPE"] == "theft report") & (known["OCC_YEAR"] >= c.FIRST_YEAR)].copy()
print(f"\nVictim theft reports, 2014+, known outcome: {len(victims):,} "
      f"({victims['RECOVERED'].sum()} recovered, {victims['RECOVERED'].mean() * 100:.2f}%)")

# %% 5. Missing data - visible AND hidden
c.section("5. MISSING DATA (empty cells and hidden 'unknown' values)")
make_tidy = c.tidy_text(raw["BIKE_MAKE"])
hidden = pd.DataFrame({
    "empty_cells": raw.isna().sum(),
    "hidden_unknown": pd.Series({
        "BIKE_MAKE": int(make_tidy.isna().sum() - raw["BIKE_MAKE"].isna().sum()),
        "BIKE_COST": int((raw["BIKE_COST"] <= 0).sum()),
        "BIKE_SPEED": int((raw["BIKE_SPEED"] > c.MAX_GEARS).sum()),
        "NEIGHBOURHOOD_158": int(raw["NEIGHBOURHOOD_158"].astype(str).str.upper().str.startswith("NSA").sum()),
        "LAT_WGS84": int((raw["LAT_WGS84"].abs() < 1).sum())})}).fillna(0).astype(int)
hidden["total_%"] = ((hidden["empty_cells"] + hidden["hidden_unknown"]) / len(raw) * 100).round(2)
hidden = hidden[hidden["total_%"] > 0].sort_values("total_%", ascending=False)
print(hidden.to_string())
print("\nhidden_unknown means: make written as UNKNOWN/UK/UNK..., cost $0, 'speed' over 30 (km/h, not gears),\n"
      "neighbourhood 'NSA' (not specified), coordinates at 0,0.")
c.save_table(hidden, "01_missing_values")
findings.append(f"Missing: BIKE_MODEL {hidden.loc['BIKE_MODEL', 'total_%']:.0f}% empty; BIKE_COLOUR "
                f"{hidden.loc['BIKE_COLOUR', 'total_%']:.1f}%; BIKE_COST {hidden.loc['BIKE_COST', 'total_%']:.1f}% "
                f"(incl. {hidden.loc['BIKE_COST', 'hidden_unknown']:,} at $0); BIKE_MAKE "
                f"{hidden.loc['BIKE_MAKE', 'total_%']:.1f}% once 'UNKNOWN' spellings are counted.")

fig, ax = plt.subplots(figsize=(8, 4))
h = hidden.iloc[::-1]
ax.barh(h.index, h["empty_cells"] / len(raw) * 100, color=c.BLUE, height=0.6, label="empty cell")
ax.barh(h.index, h["hidden_unknown"] / len(raw) * 100, left=h["empty_cells"] / len(raw) * 100,
        color=c.ORANGE, height=0.6, label="hidden unknown ($0, 'UNKNOWN', km/h...)")
ax.set_xlabel("% of rows")
ax.set_title("Missing values, including hidden ones")
ax.legend(loc="lower right")
c.save_fig("01_missing_values")

# %% 6. When are bikes stolen?
c.section("6. WHEN ARE BIKES STOLEN?")
months = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
v = victims
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
yr = v["OCC_YEAR"].value_counts().sort_index()
axes[0, 0].plot(yr.index, yr.values, color=c.BLUE, marker="o", markersize=4)
axes[0, 0].set_title("Thefts per year")
mo = v["OCC_MONTH"].value_counts().reindex(months)
axes[0, 1].bar([m[:3] for m in months], mo.values, color=c.BLUE, width=0.7)
axes[0, 1].set_title("Thefts per month (all years)")
dw = v["OCC_DOW"].str.strip().value_counts().reindex(days)
axes[1, 0].bar([d[:3] for d in days], dw.values, color=c.BLUE, width=0.7)
axes[1, 0].set_title("Thefts per weekday")
hr = v["OCC_HOUR"].value_counts().sort_index()
axes[1, 1].bar(hr.index, hr.values, color=[c.ORANGE if x in (0, 12) else c.BLUE for x in hr.index], width=0.8)
axes[1, 1].set_title("Thefts per hour (orange: 00:00 and 12:00 spikes)")
for ax in axes.flat:
    ax.set_ylabel("bikes")
c.save_fig("01_when")
findings.append(f"Thefts peak in {mo.idxmax()} ({mo.max():,}) and are lowest in {mo.idxmin()} ({mo.min():,}). "
                f"Hours 00:00 and 12:00 have spikes ({hr.get(0, 0):,} and {hr.get(12, 0):,}): "
                "often a default when the owner does not know the time.")

# %% 7. Where are bikes stolen?
c.section("7. WHERE ARE BIKES STOLEN?")
prem = v["PREMISES_TYPE"].value_counts()
hood = v["NEIGHBOURHOOD_158"].value_counts().head(12)
print(prem.to_string(), "\n", hood.to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].barh(prem.index[::-1], prem.values[::-1], color=c.BLUE, height=0.6)
axes[0].set_title("Thefts by type of place")
axes[1].barh([c.short(x) for x in hood.index[::-1]], hood.values[::-1], color=c.BLUE, height=0.6)
axes[1].set_title("12 neighbourhoods with the most thefts")
for ax in axes:
    ax.set_xlabel("bikes")
c.save_fig("01_where")

loc = v[(v["LAT_WGS84"].abs() > 1) & (v["LONG_WGS84"].abs() > 1)]
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.scatter(loc["LONG_WGS84"], loc["LAT_WGS84"], s=2, alpha=0.15, color=c.BLUE, label="stolen")
r = loc[loc["RECOVERED"] == 1]
ax.scatter(r["LONG_WGS84"], r["LAT_WGS84"], s=14, color=c.ORANGE, edgecolor="white", linewidth=0.5,
           label=f"recovered ({len(r)})")
ax.set_title("Where victim-reported thefts happened (each dot is one bike)")
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.legend(loc="lower right", markerscale=2)
ax.set_aspect(1 / np.cos(np.radians(43.7)))
c.save_fig("01_map")
findings.append(f"Most thefts happen at '{prem.index[0]}' premises ({prem.iloc[0] / prem.sum() * 100:.0f}%); "
                f"top neighbourhood: {c.short(hood.index[0])}. {len(v) - len(loc):,} reports have no usable location.")

# %% 8. What bikes are stolen?
c.section("8. WHAT BIKES ARE STOLEN?")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
bt = v["BIKE_TYPE"].value_counts().head(10)
axes[0].barh(bt.index[::-1], bt.values[::-1], color=c.BLUE, height=0.6)
axes[0].set_title("Bike type (top 10)")
cost = v["BIKE_COST"][v["BIKE_COST"] > 0]
axes[1].hist(np.log10(cost.clip(upper=c.COST_CAP)), bins=40, color=c.BLUE, edgecolor="white", linewidth=0.5)
axes[1].set_xticks([1, 2, 3, 4], ["$10", "$100", "$1,000", "$10,000"])
axes[1].set_title("Bike cost (log scale)")
mk = make_tidy[v.index].value_counts().head(10)
axes[2].barh(mk.index[::-1], mk.values[::-1], color=c.BLUE, height=0.6)
axes[2].set_title("Brand as written (top 10)")
for ax in axes:
    ax.set_xlabel("bikes")
axes[1].set_xlabel("cost")
c.save_fig("01_bikes")
findings.append(f"Most stolen type: {bt.index[0]} ({bt.iloc[0] / len(v) * 100:.0f}%). Median cost "
                f"${cost.median():,.0f}. Brand text is messy (e.g. 'OT' and 'OTHER', 'GI' and 'GIANT').")

# %% 9. What goes with recovery? (rates with 95% intervals)
c.section("9. WHAT GOES WITH A BIKE BEING RECOVERED?")
v["COST_BAND"] = pd.cut(v["BIKE_COST"], [-1, 0, 300, 700, 1500, 1e9],
                        labels=["$0 / blank", "$1-300", "$301-700", "$701-1,500", "over $1,500"])
v.loc[v["BIKE_COST"].isna(), "COST_BAND"] = "$0 / blank"
delay_days = (pd.to_datetime(v["REPORT_DATE"], format=c.DATE_FORMAT)
              - pd.to_datetime(v["OCC_DATE"], format=c.DATE_FORMAT)).dt.days.clip(lower=0)
v["REPORT_DELAY"] = pd.cut(delay_days, [-1, 0, 1, 7, 30, 1e6],
                           labels=["same day", "1 day", "2-7 days", "8-30 days", "over 30 days"])
tables = {col: c.rate_table(v, col, min_bikes=200)
          for col in ["OCC_YEAR", "PREMISES_TYPE", "BIKE_TYPE", "COST_BAND", "REPORT_DELAY"]}
for col, t in tables.items():
    print(f"\n{col}:\n{t.to_string()}")
    c.save_table(t, f"01_recovery_by_{col.lower()}")

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, col, title in zip(axes.flat, ["OCC_YEAR", "REPORT_DELAY", "COST_BAND", "PREMISES_TYPE"],
                          ["by year of theft", "by days until reported", "by bike cost", "by type of place"]):
    t = tables[col]
    x = [str(i) for i in t.index]
    ax.errorbar(x, t["rate_%"], yerr=[t["rate_%"] - t["low_%"], t["high_%"] - t["rate_%"]],
                fmt="o", color=c.BLUE, ecolor=c.GREY, elinewidth=1.5, capsize=3, markersize=6)
    ax.axhline(v["RECOVERED"].mean() * 100, color=c.ORANGE, lw=1.2, ls="--", label="average")
    ax.set_title(f"Recovery rate {title}")
    ax.set_ylabel("% recovered (95% interval)")
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(bottom=0)
axes[0, 0].legend()
c.save_fig("01_recovery_rates")

yt = tables["OCC_YEAR"]
early, late = yt.loc[yt.index <= 2018], yt.loc[yt.index >= 2022]
findings.append(f"Recovery is falling: {early['recovered'].sum() / early['bikes'].sum() * 100:.2f}% for 2014-2018 "
                f"vs {late['recovered'].sum() / late['bikes'].sum() * 100:.2f}% for 2022+. This may be real, or recent "
                "cases may not have been updated yet -> OCC_YEAR is tested forward in time (steps 5 and 7).")
rd = tables["REPORT_DELAY"]
findings.append(f"Bikes reported the same day are recovered {rd.loc['same day', 'rate_%']:.2f}% of the time "
                f"vs {rd['rate_%'].iloc[-1]:.2f}% when reported {rd.index[-1]} later.")
cb = tables["COST_BAND"]
findings.append(f"Bikes with a $0 or BLANK cost are recovered {cb.loc['$0 / blank', 'rate_%']:.2f}% of the time, "
                "about double any priced band. A blank cost may be filled in AFTER the bike is found (brand read "
                "off the bike, price unknown) -> 'cost is missing' must NOT become a feature (step 2).")
findings.append(f"Recovery by type of place ranges only {tables['PREMISES_TYPE']['rate_%'].min():.2f}%-"
                f"{tables['PREMISES_TYPE']['rate_%'].max():.2f}%: location mostly tells us where bikes are STOLEN; "
                "how much it adds to predicting RECOVERY is measured in step 5.")

# %% 10. Correlations
c.section("10. CORRELATIONS")
corr_df = pd.DataFrame({
    "RECOVERED": v["RECOVERED"], "LOG_COST": np.log1p(v["BIKE_COST"].where(v["BIKE_COST"] > 0)),
    "GEARS": v["BIKE_SPEED"].where(v["BIKE_SPEED"] <= c.MAX_GEARS), "OCC_HOUR": v["OCC_HOUR"],
    "OCC_YEAR": v["OCC_YEAR"], "LOG_REPORT_DELAY": np.log1p(delay_days), "LATITUDE": loc["LAT_WGS84"],
    "LONGITUDE": loc["LONG_WGS84"]})
corr = corr_df.corr(method="spearman").round(3)
print(corr.to_string())
c.save_table(corr, "01_correlations")
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.iloc[i, j]) > 0.5 else c.INK)
plt.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
ax.set_title("Correlations (victim theft reports)")
c.save_fig("01_correlations")
strongest = corr["RECOVERED"].drop("RECOVERED").abs().max()
findings.append(f"No number column is strongly correlated with recovery (largest |r| = {strongest:.2f}): "
                "recovery is hard to predict, expect modest model scores.")

# %% 11. Folium map: where thefts happen and where bikes are recovered
c.section("11. FOLIUM MAP")
import folium                                   # noqa: E402
from folium.plugins import HeatMap, MarkerCluster  # noqa: E402

box = (loc["LAT_WGS84"].between(*c.TORONTO_BOX["lat"])) & (loc["LONG_WGS84"].between(*c.TORONTO_BOX["lon"]))
pts = loc[box]
m = folium.Map(location=list(c.DOWNTOWN), zoom_start=12, tiles="OpenStreetMap")
HeatMap(pts[["LAT_WGS84", "LONG_WGS84"]].values.tolist(), radius=9, blur=12, min_opacity=0.3,
        name=f"All thefts heatmap ({len(pts):,})").add_to(m)

hood_stats = pts.groupby("NEIGHBOURHOOD_158").agg(lat=("LAT_WGS84", "mean"), lon=("LONG_WGS84", "mean"),
                                                  thefts=("RECOVERED", "size"), recovered=("RECOVERED", "sum"))
hood_stats["rate"] = hood_stats["recovered"] / hood_stats["thefts"] * 100
hood_layer = folium.FeatureGroup(name="Neighbourhoods (size = thefts)", show=True)
for name, r in hood_stats.iterrows():
    folium.CircleMarker([r.lat, r.lon], radius=3 + 22 * np.sqrt(r.thefts / hood_stats["thefts"].max()),
                        color=c.BLUE, weight=1, fill=True, fill_opacity=0.25,
                        tooltip=f"{name}: {int(r.thefts):,} thefts, {int(r.recovered)} recovered ({r.rate:.2f}%)"
                        ).add_to(hood_layer)
hood_layer.add_to(m)

rec_layer = MarkerCluster(name=f"Recovered bikes ({int(pts['RECOVERED'].sum())})")
for _, r in pts[pts["RECOVERED"] == 1].iterrows():
    folium.CircleMarker([r.LAT_WGS84, r.LONG_WGS84], radius=5, color=c.ORANGE, fill=True, fill_opacity=0.9,
                        tooltip=f"{r.OCC_YEAR} {r.PREMISES_TYPE}, {r.BIKE_TYPE} bike").add_to(rec_layer)
rec_layer.add_to(m)
folium.LayerControl(collapsed=False).add_to(m)
m.save(c.MAPS / "01_thefts_and_recoveries.html")
print("  map saved: outputs/maps/01_thefts_and_recoveries.html (open in a browser; tiles need internet)")
top5 = hood_stats.sort_values("thefts", ascending=False).head(5)
findings.append("Folium map: thefts concentrate downtown - top 5 neighbourhoods: "
                + "; ".join(f"{c.short(n)} {int(r.thefts):,}" for n, r in top5.iterrows()) + ".")

# %% Key findings
c.write_findings("01", findings)
c.log_run("01_exploration", rows_raw=len(raw), victim_rows_2014=len(victims))
