# -*- coding: utf-8 -*-
"""
STEP 3 - DATA WAREHOUSE (SQLite star schema + data-quality checks)

Layers (a "medallion" layout, as a data-warehouse engineer would build it):
  bronze  bronze_thefts        the raw police file, untouched (one row per raw row)
  silver  silver_thefts        every raw row, cleaned, with IN_SCOPE and EXCLUSION_REASON (step 2)
  gold    star schema          fact_theft + dim_date, dim_location, dim_bike_make, dim_bike_type, dim_record_type
          vw_model_dataset     the ONLY thing the models read: in-scope rows, report-time features

Data-quality (DQ) checks run as SQL against the warehouse. A failed CRITICAL check stops the
pipeline, so a broken load can never reach the model.

Input : raw CSV, outputs/data/silver_thefts.csv, make_map.csv
Output: outputs/warehouse/bike_theft.db, outputs/tables/03_dq_results.csv, 03_warehouse_tables.csv
"""
# %% Setup
import numpy as np
import pandas as pd

import common as c

raw = c.load_raw()
silver = pd.read_csv(c.DATA / "silver_thefts.csv", low_memory=False)
make_map = pd.read_csv(c.DATA / "make_map.csv", keep_default_na=False, na_values=[""])
findings = []
if c.WAREHOUSE.exists():
    c.WAREHOUSE.unlink()                                  # full rebuild every run (idempotent)
con = c.warehouse()

# %% 1. Bronze: the raw file, untouched
c.section("1. BRONZE LAYER")
raw.to_sql("bronze_thefts", con, index=False)
print(f"bronze_thefts: {len(raw):,} rows x {raw.shape[1]} columns")

# %% 2. Silver: cleaned rows with lineage
c.section("2. SILVER LAYER")
silver.to_sql("silver_thefts", con, index=False)
print(f"silver_thefts: {len(silver):,} rows ({int(silver['IN_SCOPE'].sum()):,} in scope)")

# %% 3. Gold: dimensions
c.section("3. GOLD LAYER - DIMENSIONS")
occ = pd.to_datetime(raw["OCC_DATE"], format=c.DATE_FORMAT, errors="coerce").dt.normalize()
rep = pd.to_datetime(raw["REPORT_DATE"], format=c.DATE_FORMAT, errors="coerce").dt.normalize()
dates = pd.Series(pd.concat([occ, rep]).dropna().unique()).sort_values()
dim_date = pd.DataFrame({"date_key": dates.dt.strftime("%Y%m%d").astype(int), "date": dates.dt.strftime("%Y-%m-%d"),
                         "year": dates.dt.year, "quarter": dates.dt.quarter, "month": dates.dt.month,
                         "month_name": dates.dt.month_name(), "day": dates.dt.day, "weekday": dates.dt.day_name(),
                         "is_weekend": (dates.dt.dayofweek >= 5).astype(int)})

loc_cols = ["PREMISES_TYPE", "LOCATION_TYPE", "DIVISION", "NEIGHBOURHOOD"]
locs = silver[loc_cols].fillna("UNKNOWN").drop_duplicates().sort_values(loc_cols).reset_index(drop=True)
dim_location = locs.rename(columns=str.lower).assign(location_key=np.arange(1, len(locs) + 1))

dim_bike_make = (make_map[["raw", "clean", "rule"]].rename(columns={"raw": "make_raw", "clean": "make_clean"})
                 .reset_index(drop=True))
dim_bike_make.insert(0, "make_key", np.arange(1, len(dim_bike_make) + 1))

BIKE_TYPES = {"BM": "BMX", "EL": "Electric", "FO": "Folding", "MT": "Mountain", "OT": "Other", "RC": "Racer",
              "RE": "Recumbent", "RG": "Regular", "SC": "Scooter", "TA": "Tandem", "TO": "Touring",
              "TR": "Tricycle", "UN": "Unicycle"}
codes = sorted(silver["BIKE_TYPE"].dropna().unique())
dim_bike_type = pd.DataFrame({"bike_type_code": codes, "bike_type_name": [BIKE_TYPES.get(x, x) for x in codes]})

dim_record_type = pd.DataFrame({
    "record_type": ["theft report", "found / seized", "police-initiated"],
    "description": ["a victim reported a stolen bike (THEFT, B&E, ROBBERY)",
                    "the police already had the bike (PROPERTY - FOUND, POSSESSION)",
                    "any other offence (arrests, probation orders, mischief...)"],
    "used_for_model": [1, 0, 0]})

for name, df in {"dim_date": dim_date, "dim_location": dim_location, "dim_bike_make": dim_bike_make,
                 "dim_bike_type": dim_bike_type, "dim_record_type": dim_record_type}.items():
    df.to_sql(name, con, index=False)
    print(f"{name}: {len(df):,} rows")

# %% 4. Gold: the fact table (one row per stolen bike)
c.section("4. GOLD LAYER - FACT TABLE")
key = silver[loc_cols].fillna("UNKNOWN").rename(columns=str.lower).merge(dim_location, on=[x.lower() for x in loc_cols],
                                                                         how="left")["location_key"]
make_key = c.tidy_text(raw["BIKE_MAKE"]).map(dict(zip(dim_bike_make["make_raw"], dim_bike_make["make_key"])))
fact = pd.DataFrame({
    "theft_id": silver["theft_id"], "event_id": silver["EVENT_UNIQUE_ID"],
    "occ_date_key": occ.dt.strftime("%Y%m%d").astype("Int64"), "report_date_key": rep.dt.strftime("%Y%m%d").astype("Int64"),
    "location_key": key.values, "make_key": make_key.astype("Int64").values, "bike_type_code": silver["BIKE_TYPE"],
    "record_type": silver["RECORD_TYPE"], "status": silver["STATUS"], "recovered": silver["RECOVERED"],
    "in_scope": silver["IN_SCOPE"], "exclusion_reason": silver["EXCLUSION_REASON"],
    "bike_cost": pd.to_numeric(raw["BIKE_COST"], errors="coerce"), "report_delay_days": (rep - occ).dt.days,
    "latitude": silver["LATITUDE"], "longitude": silver["LONGITUDE"]})
fact.to_sql("fact_theft", con, index=False)
print(f"fact_theft: {len(fact):,} rows")

# %% 5. The modelling view: the ONLY thing the models read
c.section("5. MODELLING VIEW")
feature_cols = list(dict.fromkeys(col for g in c.GROUPS.values() for k in c.KINDS for col in g[k]))
con.execute(f"""
CREATE VIEW vw_model_dataset AS
SELECT s.theft_id, s.EVENT_UNIQUE_ID, CAST(s.RECOVERED AS INTEGER) AS RECOVERED, {", ".join("s." + x for x in feature_cols)}
FROM silver_thefts s
JOIN dim_record_type r ON r.record_type = s.RECORD_TYPE
WHERE s.IN_SCOPE = 1 AND r.used_for_model = 1
""")
model_rows = pd.read_sql("SELECT COUNT(*) n, SUM(RECOVERED) rec FROM vw_model_dataset", con).iloc[0]
print(f"vw_model_dataset: {int(model_rows.n):,} rows, {int(model_rows.rec)} recovered, {len(feature_cols)} candidate features")

# %% 6. Data-quality checks (SQL). CRITICAL failures stop the pipeline.
c.section("6. DATA-QUALITY CHECKS")
CHECKS = [
    ("critical", "bronze row count = raw file", "SELECT COUNT(*) FROM bronze_thefts", len(raw)),
    ("critical", "silver keeps every raw row (no silent loss)", "SELECT COUNT(*) FROM silver_thefts", len(raw)),
    ("critical", "fact_theft keeps every raw row", "SELECT COUNT(*) FROM fact_theft", len(raw)),
    ("critical", "theft_id is unique in fact_theft",
     "SELECT COUNT(*) - COUNT(DISTINCT theft_id) FROM fact_theft", 0),
    ("critical", "every excluded row has a reason",
     "SELECT COUNT(*) FROM silver_thefts WHERE IN_SCOPE = 0 AND EXCLUSION_REASON IS NULL", 0),
    ("critical", "no in-scope row has an exclusion reason",
     "SELECT COUNT(*) FROM silver_thefts WHERE IN_SCOPE = 1 AND EXCLUSION_REASON IS NOT NULL", 0),
    ("critical", "LEAK: no found/seized or police-initiated row in the model view",
     "SELECT COUNT(*) FROM vw_model_dataset v JOIN silver_thefts s USING(theft_id) WHERE s.RECORD_TYPE <> 'theft report'", 0),
    ("critical", "no UNKNOWN outcome in the model view",
     "SELECT COUNT(*) FROM vw_model_dataset v JOIN silver_thefts s USING(theft_id) WHERE s.STATUS = 'UNKNOWN'", 0),
    ("critical", "target is only 0 or 1",
     "SELECT COUNT(*) FROM vw_model_dataset WHERE RECOVERED NOT IN (0, 1) OR RECOVERED IS NULL", 0),
    ("critical", "no exact duplicate raw rows in the model view",
     "SELECT COUNT(*) FROM (SELECT b.* FROM vw_model_dataset v JOIN bronze_thefts b ON b.OBJECTID = v.theft_id) x "
     "GROUP BY " + ", ".join(f'"{col}"' for col in raw.columns if col != "OBJECTID") + " HAVING COUNT(*) > 1", None),
    # Same report + identical model features but a different raw value (mostly BIKE_MODEL, e.g. 'NITROUS' vs
    # 'NITROUS 24'): two real bikes in one report. Kept; the grouped split keeps them on the same side.
    ("info", "same-report bikes identical on model features (kept; split is grouped)",
     f"SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT EVENT_UNIQUE_ID, {', '.join(feature_cols)} "
     "FROM vw_model_dataset)) FROM vw_model_dataset", None),
    ("critical", "every fact location_key exists in dim_location",
     "SELECT COUNT(*) FROM fact_theft f LEFT JOIN dim_location d USING(location_key) WHERE d.location_key IS NULL", 0),
    ("critical", "every fact date exists in dim_date",
     "SELECT COUNT(*) FROM fact_theft f LEFT JOIN dim_date d ON d.date_key = f.occ_date_key "
     "WHERE f.occ_date_key IS NOT NULL AND d.date_key IS NULL", 0),
    ("critical", "LEAK: no outcome columns in the model view",
     "SELECT COUNT(*) FROM pragma_table_info('vw_model_dataset') WHERE name IN ('STATUS','PRIMARY_OFFENCE','EXCLUSION_REASON')", 0),
    ("warning", "model view: theft year >= 2014", "SELECT COUNT(*) FROM vw_model_dataset WHERE OCC_YEAR < 2014", 0),
    ("warning", "model view: report delay not negative", "SELECT COUNT(*) FROM vw_model_dataset WHERE LOG_REPORT_DELAY < 0", 0),
    ("warning", "model view: gears in 0-30", "SELECT COUNT(*) FROM vw_model_dataset WHERE BIKE_GEARS < 0 OR BIKE_GEARS > 30", 0),
    ("warning", "model view: coordinates inside Toronto",
     f"SELECT COUNT(*) FROM vw_model_dataset WHERE LATITUDE NOT BETWEEN {c.TORONTO_BOX['lat'][0]} AND {c.TORONTO_BOX['lat'][1]}", 0),
    ("warning", "model view: recovery rate between 0.3% and 2%",
     "SELECT CASE WHEN AVG(RECOVERED) BETWEEN 0.003 AND 0.02 THEN 0 ELSE 1 END FROM vw_model_dataset", 0),
]
results = []
for level, name, sql, expected in CHECKS:
    row = con.execute(sql).fetchone()
    got = 0 if row is None else row[0]
    ok = True if level == "info" else (got == 0) if expected is None else (got == expected)
    results.append({"level": level, "check": name, "expected": "-" if level == "info" else (0 if expected is None else expected),
                    "got": got, "result": "INFO" if level == "info" else "PASS" if ok else "FAIL"})
dq = pd.DataFrame(results)
print(dq.to_string(index=False))
dq.to_sql("dq_results", con, index=False)
c.save_table(dq, "03_dq_results", index=False)

tables = pd.read_sql("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') ORDER BY type, name", con)
tables["rows"] = [con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in tables["name"]]
tables["layer"] = tables["name"].map(lambda n: "bronze" if n.startswith("bronze") else "silver" if n.startswith("silver")
                                     else "quality" if n.startswith("dq") else "gold")
print("\n" + tables.to_string(index=False))
c.save_table(tables, "03_warehouse_tables", index=False)
con.commit()
con.close()

failed = dq[(dq["result"] == "FAIL") & (dq["level"] == "critical")]
if len(failed):
    raise SystemExit(f"STOP: {len(failed)} critical data-quality check(s) failed:\n{failed.to_string(index=False)}")
findings.append(f"Warehouse built: bronze ({len(raw):,} raw rows), silver (same rows + lineage), gold star schema "
                f"(fact_theft + {len(dim_location):,} locations, {len(dim_date):,} dates, {len(dim_bike_make):,} brand "
                f"spellings, {len(dim_bike_type)} bike types, 3 record types).")
findings.append(f"Model view vw_model_dataset: {int(model_rows.n):,} rows, {int(model_rows.rec)} recovered - the only "
                "input the models read.")
checked = dq[dq["level"] != "info"]
findings.append(f"Data-quality: {int((checked['result'] == 'PASS').sum())} of {len(checked)} checks passed "
                f"({int((checked['level'] == 'critical').sum())} critical, incl. 3 leak checks).")
info = dq[dq["level"] == "info"].iloc[0]
findings.append(f"{int(info['got'])} bikes share a report with an identical-looking bike (they differ only in raw text, "
                "mostly BIKE_MODEL, e.g. 'NITROUS' vs 'NITROUS 24'): real separate bikes, kept; the grouped split "
                "stops them from appearing on both sides of train/test.")
c.write_findings("03", findings)
c.log_run("03_warehouse", model_rows=int(model_rows.n), dq_passed=int((checked["result"] == "PASS").sum()),
          dq_total=len(checked))
