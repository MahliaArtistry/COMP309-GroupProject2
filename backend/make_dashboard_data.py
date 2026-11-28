# -*- coding: utf-8 -*-
"""
Builds data/dashboard_data.json: the cleaning, leakage, statistics and logistic-regression
summaries that backend/make_web_data.py turns into the React app's data.

Everything is CALCULATED from the project files - nothing is typed in by hand:
    raw police CSV            -> data dictionary, UNKNOWN status by year
    data/clean_v2.csv         -> feature explorer, hours, years, brands, colours, cost, split
    data/v2_cleaning_summary.json, data/v2_make_map.csv -> cleaning results
    data/modelling_config.json, data/model_comparison.csv -> features and model scores

Run again after re-running the cleaning or model scripts (then run backend/make_web_data.py):
    python backend/make_dashboard_data.py
"""
import ast
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
import bike_features as bf  # noqa: E402

MIN_BIKES = 30          # a group needs at least this many bikes before its recovery rate is shown


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n (good for small rates like ours)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_table(groups, y, label, order=None, top=None, note=""):
    """Recovery rate per group, with bike counts, 95% CI and a chi-square test."""
    g = pd.Series(groups, index=y.index).astype(object).where(pd.notna(groups), "MISSING").astype(str)
    counts = g.value_counts()
    keep = counts[counts >= MIN_BIKES].index
    if top:
        keep = counts[counts.index.isin(keep)].head(top).index
    g_small = g.where(g.isin(keep), "other (small groups)")
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(g_small, y))
    rows = []
    names = order if order else list(keep) + (["other (small groups)"] if (~g.isin(keep)).any() else [])
    for name in names:
        mask = g_small == name
        n, k = int(mask.sum()), int(y[mask].sum())
        if n == 0:
            continue
        lo, hi = wilson(k, n)
        rows.append({"group": name, "bikes": n, "recovered": k, "rate": k / n, "lo": lo, "hi": hi})
    return {"label": label, "rows": rows, "chi2": float(chi2), "p": float(p), "dof": int(dof), "note": note}


def bands(values, edges, labels):
    out = pd.cut(values, edges, labels=labels, right=False)
    return out.astype(object).where(pd.notna(values), np.nan)


NUM = r"(-?\d+(?:\.\d+)?)"


def parse_selection(path):
    """Feature-selection tests, feature-set comparison and imbalance strategies from the modelling run log."""
    lines = open(path, encoding="utf-8").read().splitlines()
    tests, combos, strategies, counts = [], [], [], {}
    test_re = re.compile(r"^\s*\d+\s+(\w+)\s+(category|number)\s+(chi-square|Mann-Whitney U)\s+" +
                         r"\s+".join([NUM] * 3) + r"\s+(True|False)\s*$")
    combo_re = re.compile(r"^(.+?)\s{2,}(\d+)\s+" + r"\s+".join([NUM] * 4) + r"\s*$")
    strat_re = re.compile(r"^(None|Class weights|Random oversampling|Random undersampling|SMOTE)\s+" +
                          r"\s+".join([NUM] * 4) + r"\s*$")
    count_re = re.compile(r"^(not recovered \(0\)|recovered \(1\))\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
    for ln in lines:
        m = test_re.match(ln)
        if m:
            tests.append({"feature": m[1], "type": m[2], "test": m[3], "p": float(m[4]), "effect": float(m[5]),
                          "mi": float(m[6]), "significant": m[7] == "True"})
            continue
        m = strat_re.match(ln)
        if m:
            strategies.append({"strategy": m[1], "roc_auc": float(m[2]), "ap": float(m[3]),
                               "recall": float(m[4]), "f1": float(m[5])})
            continue
        m = count_re.match(ln)
        if m:
            counts[m[1]] = [int(m[i]) for i in range(2, 6)]
            continue
        m = combo_re.match(ln)
        if m and not ln.lstrip()[0].isdigit():
            combos.append({"set": m[1].strip(), "n": int(m[2]), "roc_auc": float(m[3]), "ap": float(m[4]),
                           "recall": float(m[5]), "f1": float(m[6])})
    assert len(tests) == 16 and len(combos) == 6 and len(strategies) == 5 and len(counts) == 2, \
        (len(tests), len(combos), len(strategies), len(counts))
    return {"tests": tests, "combos": combos, "strategies": strategies,
            "class_counts": {"labels": ["Original", "Random oversampling", "Random undersampling", "SMOTE"],
                             "not_recovered": counts["not recovered (0)"], "recovered": counts["recovered (1)"]}}


def parse_tuning(path):
    """Cross-validation results and best settings per model from the model-building run log."""
    text = open(path, encoding="utf-8").read()
    out = {}
    for name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        m = re.search(r"Tuning " + name + r" \.\.\.\s+best CV AP = " + NUM + r", CV ROC-AUC = " + NUM +
                      r"\s+best settings: (\{.*?\})", text)
        settings = {k.replace("model__", ""): v for k, v in ast.literal_eval(m[3]).items() if k != "resample"}
        out[name] = {"cv_ap": float(m[1]), "cv_roc_auc": float(m[2]), "settings": settings}
    return out


def main():
    raw = pd.read_csv([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR)
                       if f.lower().endswith(".csv") and "bicycle" in f.lower()][0], low_memory=False)
    raw.columns = raw.columns.str.strip().str.upper()
    clean = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), low_memory=False)
    v2 = json.load(open(os.path.join(DATA_DIR, "v2_cleaning_summary.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(DATA_DIR, "modelling_config.json"), encoding="utf-8"))
    make_map = pd.read_csv(os.path.join(DATA_DIR, "v2_make_map.csv"), keep_default_na=False)
    cmp = pd.read_csv(os.path.join(DATA_DIR, "model_comparison.csv"))
    y = clean["RECOVERED"]
    out = {}

    # ---- KPIs ------------------------------------------------------------------
    out["kpi"] = {"raw_rows": len(raw), "raw_columns": raw.shape[1], "rows": len(clean),
                  "recovered": int(y.sum()), "rate": float(y.mean()),
                  "years": [int(clean["OCC_YEAR"].min()), int(clean["OCC_YEAR"].max())],
                  "brands_fixed": v2["bike_make"]["rows_merged"],
                  "features": len(cfg["selected_features"])}

    # ---- rows funnel + UNKNOWN -------------------------------------------------
    out["funnel"] = [
        {"step": "Raw police file", "rows": v2["rows_loaded"]},
        {"step": "Thefts from 2014", "rows": v2["rows_2014_on"]},
        {"step": "Known outcome", "rows": v2["rows_2014_on"] - v2["unknown_rows"]},
        {"step": "Not found or seized", "rows": v2["rows_without_found"]},
        {"step": "Victim theft reports", "rows": v2["rows_model"]},
        {"step": "Recovered", "rows": v2["recovered"]}]
    out["leakage"] = {"by_type": v2["leakage_check"]["by_type"], "top_police": v2["leakage_check"]["top_police"],
                      "cost_states": v2["cost_states"], "brand_known": v2["cost_blank_brand_known"],
                      "test_removed": v2.get("test_removed_vs_v1", 0)}
    d = raw[raw["OCC_YEAR"] >= 2014]
    theft = d["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")   # victim reports
    unk = d["STATUS"].astype(str).str.strip().str.upper() == "UNKNOWN"
    by_year = (unk[theft].groupby(d.loc[theft, "OCC_YEAR"]).mean() * 100)
    out["unknown"] = {"found": v2["unknown_found_or_possession"], "real": v2["unknown_real_thefts"],
                      "years": [int(v) for v in by_year.index], "pct": [round(v, 3) for v in by_year.values],
                      "tests": v2["unknown_tests"]}

    # ---- years / hours ---------------------------------------------------------
    yr = clean.groupby("OCC_YEAR")["RECOVERED"].agg(["size", "mean"])
    out["years"] = {"year": [int(v) for v in yr.index], "thefts": [int(v) for v in yr["size"]],
                    "rate": [float(v) for v in yr["mean"]]}
    hc = clean["OCC_HOUR"].value_counts().sort_index()
    out["hours"] = {"hour": [int(h) for h in hc.index], "thefts": [int(v) for v in hc.values],
                    "expected": {str(h): float((hc[(h - 1) % 24] + hc[(h + 1) % 24]) / 2) for h in (0, 12)}}

    # ---- cleaning --------------------------------------------------------------
    def outcome(rule):
        if rule in ("unique prefix", "manual abbreviation"):
            return "merged into its brand"
        if rule == "full brand name":
            return "already a clean name"
        if rule == "unknown word":
            return "unknown word -> missing"
        if rule.startswith("ambiguous"):
            return "ambiguous, not guessed"
        return "rare name, kept"
    oc = make_map.assign(o=make_map["rule"].map(outcome)).groupby("o")["rows"].sum().sort_values(ascending=False)
    top_make = clean["BIKE_MAKE"].value_counts().head(15)
    top_col = clean["BIKE_COLOUR"].value_counts().head(12)
    merges = make_map[make_map["rule"].isin(["unique prefix", "manual abbreviation"])] \
        .sort_values("rows", ascending=False).head(12)
    out["cleaning"] = {
        "make_outcome": {"labels": list(oc.index), "values": [int(v) for v in oc.values]},
        "top_makes": {"labels": list(top_make.index), "values": [int(v) for v in top_make.values]},
        "top_colours": {"labels": list(top_col.index), "values": [int(v) for v in top_col.values]},
        "merges": merges[["raw", "clean", "rows"]].to_dict("records"),
        "colour": v2["bike_colour"], "make": v2["bike_make"], "hour_default": v2["hour_default"],
        "duplicates": v2["duplicate_extra_copies"],
        "missing": v2["missing_pct"],
    }
    lc = clean["LOG_BIKE_COST"].dropna()
    counts, edges = np.histogram(lc, bins=45)
    iqr = v2["cost_iqr"]
    out["cost"] = {"centre_dollars": [float(np.expm1((a + b) / 2)) for a, b in zip(edges[:-1], edges[1:])],
                   "counts": [int(c) for c in counts],
                   "fence_raw": iqr["raw_upper_fence"], "fence_log_low": iqr["log_lower_fence_dollars"],
                   "fence_log_high": iqr["log_upper_fence_dollars"], "cap": bf.COST_CAP,
                   "raw_outliers": iqr["raw_outliers"], "above_cap": iqr["above_cap"]}

    # ---- split -----------------------------------------------------------------
    sp = clean.groupby("SPLIT")["RECOVERED"].agg(["size", "sum"])
    out["split"] = {s: {"bikes": int(r["size"]), "recovered": int(r["sum"])} for s, r in sp.iterrows()}
    out["kpi"]["train"] = out["split"]["train"]["bikes"]

    # ---- feature explorer (conditional probability: P(recovered | value)) ------
    cost = np.expm1(clean["LOG_BIKE_COST"])
    delay = np.expm1(clean["LOG_REPORT_DELAY"]).round()
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
              "October", "November", "December"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    cost_l = ["under $250", "$250-499", "$500-999", "$1,000-1,999", "$2,000-4,999", "$5,000+"]
    delay_l = ["same day", "1 day", "2-7 days", "8-30 days", "over 30 days"]
    ex = {
        "LOG_REPORT_DELAY": rate_table(bands(delay, [0, 1, 2, 8, 31, np.inf], delay_l), y,
                                       "Days until reported", order=delay_l + ["MISSING"]),
        "LOG_BIKE_COST": rate_table(bands(cost, [0, 250, 500, 1000, 2000, 5000, np.inf], cost_l), y,
                                    "Cost of the bike", order=cost_l + ["MISSING"]),
        "BIKE_TYPE": rate_table(clean["BIKE_TYPE"], y, "Type of bike",
                                note="MT mountain, RG regular, OT other, RC racer, EL electric, TO touring, "
                                     "SC scooter, BM BMX, FO folding"),
        "BIKE_MAKE": rate_table(clean["BIKE_MAKE"], y, "Brand (cleaned, top 20)", top=20),
        "BIKE_COLOUR": rate_table(clean["BIKE_COLOUR"], y, "Colour (cleaned)", top=15),
        "MULTI_COLOUR": rate_table(clean["MULTI_COLOUR"].map({0: "one colour", 1: "two colours"}), y,
                                   "One or two colours"),
        "OCC_HOUR": rate_table(clean["OCC_HOUR"].astype(int), y, "Hour of the theft",
                               order=[str(h) for h in range(24)]),
        "HOUR_IS_DEFAULT": rate_table(clean["HOUR_IS_DEFAULT"].map({0: "other hours", 1: "00:00 or 12:00"}), y,
                                      "Default-looking hour"),
        "OCC_DOW": rate_table(clean["OCC_DOW"], y, "Day of the week", order=days),
        "OCC_MONTH": rate_table(clean["OCC_MONTH"], y, "Month of the theft", order=months),
        "OCC_YEAR": rate_table(clean["OCC_YEAR"].astype(int), y, "Year of the theft",
                               order=[str(v) for v in sorted(clean["OCC_YEAR"].unique())]),
        "PREMISES_TYPE": rate_table(clean["PREMISES_TYPE"], y, "Type of place (not used by the model)"),
        "NEIGHBOURHOOD_158": rate_table(clean["NEIGHBOURHOOD_158"], y,
                                        "Neighbourhood, top 20 (not used by the model)", top=20),
    }
    out["explorer"] = ex

    # ---- models ----------------------------------------------------------------
    t = cmp[cmp["threshold"] == "tuned"]
    out["models"] = [{"name": r["model"], "roc_auc": float(r["roc_auc"]), "ap": float(r["average_precision"]),
                      "recall": float(r["recall"]), "precision": float(r["precision"]),
                      "accuracy": float(r["accuracy"]), "f1": float(r["f1"]), "threshold": float(r["threshold_value"]),
                      "tp": int(r["TP"]), "fp": int(r["FP"]), "fn": int(r["FN"]), "tn": int(r["TN"])}
                     for _, r in t.iterrows()]

    # ---- results of the modelling / model-building runs (read from their run logs) -------------
    out["selection"] = parse_selection(os.path.join(DATA_DIR, "modelling_run_log.txt"))
    out["tuning"] = parse_tuning(os.path.join(DATA_DIR, "model_building_run_log.txt"))
    v2_json = os.path.join(DATA_DIR, "model_comparison_v2.json")
    if os.path.exists(v2_json):
        # version 2 (clean data) replaces the version-1 comparison
        v2c = json.load(open(v2_json, encoding="utf-8"))
        t = pd.read_csv(os.path.join(DATA_DIR, "model_comparison_v2.csv"))
        out["models"] = [{"name": r["model"], "roc_auc": float(r["roc_auc"]), "ap": float(r["average_precision"]),
                          "recall": float(r["recall"]), "precision": float(r["precision"]), "accuracy": float(r["accuracy"]),
                          "f1": float(r["f1"]), "threshold": float(r["threshold"]), "roc_lo": float(r["roc_lo"]),
                          "roc_hi": float(r["roc_hi"]), "top10_found": int(r["top10_found"]),
                          "tp": int(r["TP"]), "fp": int(r["FP"]), "fn": int(r["FN"]), "tn": int(r["TN"])}
                         for _, r in t.iterrows()]
        out["tuning"] = {c["model"]: {"cv_ap": c["cv_ap"], "cv_roc_auc": c["cv_roc_auc"], "settings": c["settings"]}
                         for c in v2c["cv"]}
        out["v2_checks"] = {k: v2c[k] for k in ("best", "paired", "unknown_sensitivity", "cost_flag", "data")}
    for m in out["models"]:                               # attach cross-validation scores and settings
        m.update(out["tuning"].get(m["name"], {}))
    for name in ("improvement_v2", "full_evaluation_v2"):  # reliability and improvement (steps 5 and 6)
        p = os.path.join(DATA_DIR, name + ".json")
        out[name.replace("_v2", "")] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    # ---- statistical analysis (Bicycle_Theft_Statistics.py) ----------------------------------
    stats_path = os.path.join(DATA_DIR, "statistics_summary.json")
    out["stats"] = json.load(open(stats_path, encoding="utf-8")) if os.path.exists(stats_path) else None
    logit_path = os.path.join(DATA_DIR, "logit_summary.json")      # Bicycle_Theft_Logistic_Regression.py
    out["logit"] = json.load(open(logit_path, encoding="utf-8")) if os.path.exists(logit_path) else None

    # ---- summary statistics of the numeric features (training bikes only) ------------------
    tr = clean[clean["SPLIT"] == "train"]
    num = {"Cost of the bike ($)": np.expm1(tr["LOG_BIKE_COST"]), "Gears": tr["BIKE_GEARS"],
           "Days until reported": np.expm1(tr["LOG_REPORT_DELAY"]).round(), "Hour of the theft": tr["OCC_HOUR"],
           "Year of the theft": tr["OCC_YEAR"]}
    out["describe"] = [{"feature": k, "count": int(v.notna().sum()), "missing_pct": float(v.isna().mean() * 100),
                        "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                        "median": float(v.median()), "max": float(v.max()), "skew": float(v.skew())}
                       for k, v in num.items()]

    # ---- theft hotspot grid (for the interactive map; no outside map tiles) ---
    # Same rows as the model (2014+, real thefts, known outcome); points at ~0,0 have no location.
    st = d["STATUS"].astype(str).str.strip().str.upper()
    m = d[theft & (st != "UNKNOWN")].copy()
    m = m[(m["LAT_WGS84"].abs() > 1) & (m["LONG_WGS84"].abs() > 1)]
    step = 0.01                                           # about 1.1 km north-south
    m["gy"] = (m["LAT_WGS84"] / step).round().astype(int)
    m["gx"] = (m["LONG_WGS84"] / step).round().astype(int)
    m["rec"] = (st[m.index] == "RECOVERED").astype(int)
    grid = m.groupby(["gy", "gx"])["rec"].agg(["size", "sum"]).reset_index()
    ys = list(range(grid["gy"].min(), grid["gy"].max() + 1))
    xs = list(range(grid["gx"].min(), grid["gx"].max() + 1))
    z = [[None] * len(xs) for _ in ys]
    zr = [[0] * len(xs) for _ in ys]
    for r in grid.itertuples():
        z[r.gy - ys[0]][r.gx - xs[0]] = int(r.size)
        zr[r.gy - ys[0]][r.gx - xs[0]] = int(r.sum)
    top_hood = m["NEIGHBOURHOOD_158"].value_counts().head(10)
    out["map"] = {"lat": [round(y * step, 3) for y in ys], "lon": [round(x * step, 3) for x in xs],
                  "thefts": z, "recovered": zr, "located": len(m), "no_location": int(len(d[theft & (st != "UNKNOWN")]) - len(m)),
                  "top_hoods": {"labels": list(top_hood.index), "values": [int(v) for v in top_hood.values]}}

    # ---- data dictionary (every raw column) ------------------------------------
    used = set(cfg["selected_features"])
    role = {
        "OBJECTID": ("not used", "row number only"),
        "EVENT_UNIQUE_ID": ("split", "police report ID: keeps every report in train OR test"),
        "OCC_DATE": ("feature", "with REPORT_DATE -> days until reported"),
        "OCC_YEAR": ("feature", "year of the theft"),
        "OCC_MONTH": ("feature", "month of the theft"),
        "OCC_DOW": ("feature", "day of the week"),
        "OCC_DAY": ("not used", "day of the month: no clear meaning; month and weekday kept"),
        "OCC_DOY": ("not used", "day of the year: repeats the date"),
        "OCC_HOUR": ("feature", "hour -> clock-face sin/cos; v2 adds a 00:00/12:00 flag"),
        "REPORT_DATE": ("feature", "only used to calculate days until reported"),
        "REPORT_YEAR": ("not used", "repeats REPORT_DATE"), "REPORT_MONTH": ("not used", "repeats REPORT_DATE"),
        "REPORT_DOW": ("not used", "repeats REPORT_DATE"), "REPORT_DAY": ("not used", "repeats REPORT_DATE"),
        "REPORT_DOY": ("not used", "repeats REPORT_DATE"), "REPORT_HOUR": ("not used", "repeats REPORT_DATE"),
        "DIVISION": ("tested", "place: predicted recovery no better than guessing"),
        "LOCATION_TYPE": ("tested", "place: predicted recovery no better than guessing"),
        "PREMISES_TYPE": ("tested", "place: predicted recovery no better than guessing"),
        "BIKE_MAKE": ("feature", "brand; v2 merges 18,000+ codes into one name per brand"),
        "BIKE_MODEL": ("not used", "about 41% missing and thousands of free-text values"),
        "BIKE_TYPE": ("feature", "type of bike"),
        "BIKE_SPEED": ("feature", "split into gears (0-30) and an e-bike km/h flag"),
        "BIKE_COLOUR": ("feature", "colour; v2 turns 262 codes into 24 colours + two-colour flag"),
        "BIKE_COST": ("feature", "blank and $0 filled with the median, capped at $15,000, log(1 + cost); no 'missing' flag (possible leakage)"),
        "STATUS": ("target", "the answer: RECOVERED = 1, STOLEN = 0, UNKNOWN removed"),
        "PRIMARY_OFFENCE": ("leakage", "only used to keep victim reports (theft, B&E, robbery); never a feature"),
        "HOOD_158": ("not used", "code for NEIGHBOURHOOD_158"),
        "NEIGHBOURHOOD_158": ("tested", "place: predicted recovery no better than guessing"),
        "HOOD_140": ("not used", "old neighbourhood boundaries (duplicate)"),
        "NEIGHBOURHOOD_140": ("not used", "old neighbourhood boundaries (duplicate)"),
        "LONG_WGS84": ("map only", "used for the map; the public cannot type coordinates"),
        "LAT_WGS84": ("map only", "used for the map; the public cannot type coordinates"),
        "X": ("not used", "map projection of the same location"), "Y": ("not used", "map projection of the same location"),
    }
    dic = []
    for col in raw.columns:
        s = raw[col]
        txt = s.astype(str).str.strip().str.upper()
        hidden = int((s.notna() & txt.isin(bf.UNKNOWN_WORDS)).sum())
        r, why = role.get(col, ("not used", ""))
        top = s.astype(str).value_counts().head(3).index.tolist()
        dic.append({"column": col, "type": "number" if pd.api.types.is_numeric_dtype(s) else "text",
                    "empty_pct": round(float(s.isna().mean() * 100), 1),
                    "hidden_pct": round(hidden / len(s) * 100, 1), "distinct": int(s.nunique()),
                    "examples": ", ".join(t[:24] for t in top), "role": r, "why": why})
    out["dictionary"] = dic
    out["selected_features"] = cfg["selected_features"]
    out["selected_set"] = cfg["feature_set"]
    out["imbalance_strategy"] = cfg["imbalance_strategy"]

    path = os.path.join(DATA_DIR, "dashboard_data.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, default=float, allow_nan=False)   # browsers cannot read NaN: fail loudly instead
    print(f"Saved {path} ({os.path.getsize(path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
