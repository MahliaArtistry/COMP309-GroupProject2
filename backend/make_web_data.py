# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - data for the React web app (client/, Sahil's front end).

The React screens calculate nothing: every number comes from the JSON files this script
writes to backend/web_data/, built ONLY from our saved results:

    data/clean_v2.csv              the 40,270 cleaned victim theft reports (same rows as the model)
    raw police CSV                 display values (neighbourhood, premises, map location) for those rows
    data/dashboard_data.json       cleaning, leakage, statistics, logistic regression (backend/make_dashboard_data.py)
    data/model_comparison_v2.json  main model comparison (src/Bicycle_Theft_Model_Comparison_v2.py)
    data/improvement_v2.json       improvement round 1 + time validation + calibration
    data/improvement_v3.json       improvement round 2 + priority tiers
    data/full_evaluation_v2.json   out-of-fold scores on all 40,270 bikes

Run:   python backend/make_web_data.py        (after the analysis scripts and make_dashboard_data.py)
"""
import glob
import json
import os

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(BACKEND_DIR, "web_data")

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BIKE_TYPE_NAMES = {"BM": "BMX", "EL": "Electric", "FO": "Folding", "MT": "Mountain", "OT": "Other",
                   "RC": "Racer", "RE": "Recumbent", "RG": "Regular", "SC": "Scooter", "TA": "Tandem",
                   "TO": "Touring", "TR": "Tricycle", "UN": "Unicycle"}
VICTIM_OFFENCE = r"^(?:THEFT|B&E|ROBBERY)"
MIN_GROUP = 20          # recovery rates are only shown for groups with at least this many thefts


def load(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def save(name, obj):
    with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))   # strict JSON: browsers reject NaN
    print(f"saved backend/web_data/{name}  ({os.path.getsize(os.path.join(OUT_DIR, name)) / 1024:,.0f} KB)")


def no_nan(o):
    """Replace NaN / infinity (not valid JSON) with null, everywhere in a nested object."""
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [no_nan(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def bars(counts, names=None):
    """pandas Series -> [{name, value}] for the bar charts."""
    return [{"name": str(names.get(k, k) if names else k), "value": int(v)} for k, v in counts.items()]


def rate_bars(groups, y, order=None, names=None):
    """Recovery rate (%) per group, groups with fewer than MIN_GROUP thefts left out."""
    t = y.groupby(groups).agg(["size", "sum"])
    t = t[t["size"] >= MIN_GROUP]
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    else:
        t = t.sort_values("size", ascending=False)
    return [{"name": str(names.get(k, k) if names else k), "value": round(100 * r["sum"] / r["size"], 2),
             "count": int(r["size"]), "recovered": int(r["sum"])} for k, r in t.iterrows()]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- the modelling rows: the raw rows behind data/clean_v2.csv ------------------------------
    raw_path = [f for f in glob.glob(os.path.join(DATA_DIR, "*.csv")) if "bicycle" in os.path.basename(f).lower()][0]
    raw = pd.read_csv(raw_path, low_memory=False)
    raw.columns = raw.columns.str.strip().str.upper()
    clean = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), low_memory=False)
    d = raw[raw["OCC_YEAR"] >= 2014]
    status = d["STATUS"].astype(str).str.strip().str.upper()
    offence = d["PRIMARY_OFFENCE"].astype(str).str.upper()
    rows = d[(status != "UNKNOWN") & offence.str.contains(VICTIM_OFFENCE)
             & ~offence.str.contains("FOUND|POSSESSION")].reset_index(drop=True)
    # Same rule, same order as the cleaning script - check it instead of assuming it
    assert len(rows) == len(clean) and (rows["EVENT_UNIQUE_ID"].to_numpy() == clean["EVENT_UNIQUE_ID"].to_numpy()).all(), \
        "raw rows no longer line up with data/clean_v2.csv - re-run Bicycle_Theft_Cleaning_v2.py"
    y = clean["RECOVERED"].astype(int)
    cost = np.expm1(clean["LOG_BIKE_COST"])            # cleaned cost: $0 / blank -> missing, capped at $15,000
    dash = load("dashboard_data.json")

    # ---- exploration (Overview, When, Where, Bikes, Recovery tabs) ------------------------------
    months_per_year = rows.groupby("OCC_YEAR")["OCC_MONTH"].nunique()
    full_years = [yr for yr, n in months_per_year.items() if n == 12]
    hour_counts = rows["OCC_HOUR"].value_counts().sort_index()
    top_hood = rows["NEIGHBOURHOOD_158"].value_counts()
    prem = rows["PREMISES_TYPE"].value_counts()
    cost_edges = [0, 100, 250, 500, 1000, 2000, 5000, 15000.01]
    cost_labels = ["$1-100", "$101-250", "$251-500", "$501-1,000", "$1,001-2,000", "$2,001-5,000", "$5,001-15,000"]
    cost_band = pd.cut(cost, cost_edges, labels=cost_labels).astype(object).where(cost.notna(), "Unknown / $0")
    makes = clean["BIKE_MAKE"].dropna()
    makes = makes[~makes.isin(["OTHER", "MISSING"])]
    colours = clean["BIKE_COLOUR"].dropna()
    colours = colours[colours != "MISSING"]
    funnel = dash["funnel"]
    leak = dash["leakage"]
    exploration = {
        "summary": {
            "raw_rows": funnel[0]["rows"], "rows": int(len(clean)),
            "year_min": int(clean["OCC_YEAR"].min()), "year_max": int(clean["OCC_YEAR"].max()),
            "recovered": int(y.sum()), "recovery_rate": float(100 * y.mean()),
            "median_cost": float(cost.median()), "missing_cost_pct": float(100 * cost.isna().mean()),
            "peak_month": rows["OCC_MONTH"].value_counts().idxmax(),
            "peak_hour": int(hour_counts.drop([0, 12], errors="ignore").idxmax()),   # 00:00 / 12:00 are default times
            "top_hood": top_hood.index[0], "top_premises": prem.index[0],
            "top_premises_pct": float(100 * prem.iloc[0] / len(rows)),
            "removed_leaky": leak["by_type"]["police-initiated record"]["bikes"]
                             + leak["by_type"]["found / possession record"]["bikes"],
        },
        "funnel": [{"name": f["step"], "value": f["rows"]} for f in funnel],
        "status": [{"name": "Not recovered", "value": int((y == 0).sum())}, {"name": "Recovered", "value": int(y.sum())}],
        "correlation_with_recovered": [{"name": r["feature"], "value": round(r["r"], 3)}
                                       for r in dash["stats"]["target_correlation"]],
        "by_year": bars(rows[rows["OCC_YEAR"].isin(full_years)]["OCC_YEAR"].value_counts().sort_index()),
        "by_month": bars(rows["OCC_MONTH"].value_counts().reindex(MONTHS).fillna(0)),
        "by_dow": bars(rows["OCC_DOW"].value_counts().reindex(DAYS).fillna(0)),
        "by_hour": bars(hour_counts),
        "top_hoods": bars(top_hood.head(15)),
        "premises": bars(prem),
        "bike_types": bars(rows["BIKE_TYPE"].value_counts().head(10), BIKE_TYPE_NAMES),
        "cost_hist": bars(pd.Series(cost_band).value_counts().reindex(cost_labels + ["Unknown / $0"]).fillna(0)),
        "top_makes": bars(makes.value_counts().head(12)),
        "top_colours": bars(colours.value_counts().head(12)),
        "recovery": {
            "overall": round(100 * float(y.mean()), 2),
            "premises": rate_bars(rows["PREMISES_TYPE"], y),
            "bike_type": rate_bars(rows["BIKE_TYPE"], y, names=BIKE_TYPE_NAMES),
            "cost_band": rate_bars(pd.Series(cost_band), y, order=cost_labels + ["Unknown / $0"]),
            "year": rate_bars(clean["OCC_YEAR"], y, order=sorted(clean["OCC_YEAR"].unique())),
            "same_day": rate_bars(np.where(np.expm1(clean["LOG_REPORT_DELAY"]) < 1, "Reported the same day",
                                           "Reported later"), y),
        },
    }
    save("exploration.json", no_nan(exploration))

    # ---- cleaning (Cleaning tab) ----------------------------------------------------------------
    cl = dash["cleaning"]
    save("cleaning.json", no_nan({
        "funnel": exploration["funnel"],
        "by_type": [{"name": k, **v} for k, v in leak["by_type"].items()],
        "top_police": leak["top_police"], "cost_states": leak["cost_states"],
        "test_removed": leak["test_removed"],
        "make_outcome": [{"name": n, "value": v} for n, v in zip(cl["make_outcome"]["labels"], cl["make_outcome"]["values"])],
        "merges": cl.get("merges", [])[:12],
        "unknown": dash["unknown"],
        "describe": dash["describe"],
    }))

    # ---- statistics (Statistics tab) ------------------------------------------------------------
    st, lg = dash["stats"], dash["logit"]
    save("statistics.json", no_nan({
        "n": st["n"], "recovered": st["recovered"],
        "target_correlation": st["target_correlation"], "ttests": st["ttests"], "ztests": st["ztests"],
        "chisquare": st["chisquare"], "entropy": st["entropy"],
        "bootstrap": {k: v for k, v in st["bootstrap"].items()},
        "logit": {"full": lg["full"], "lr_groups": lg["lr_groups"], "coefficients": lg["coefficients"],
                  "cv": lg["cv"], "backward_kept": lg["final"] if isinstance(lg["final"], list) else lg.get("final")},
    }))

    # ---- every model we tested (Models + Experiments tabs) --------------------------------------
    mc, imp2, imp3 = load("model_comparison_v2.json"), load("improvement_v2.json"), load("improvement_v3.json")
    full = load("full_evaluation_v2.json")
    save("models.json", no_nan({
        "data": mc["data"], "best": mc["best"], "cv": mc["cv"], "test": mc["test"], "paired": mc["paired"],
        "checks": {"unknown_sensitivity": mc["unknown_sensitivity"], "cost_flag": mc["cost_flag"]},
        "logit_cv": lg["cv"],
        "round1": {"cv": imp2["cv"], "note": imp2["cv_note"], "selection": imp2["selection"]},
        "time_validation": imp2["time_validation"],
        "calibration": {k: imp2["final_test"][k] for k in ("brier_raw", "brier_cal", "brier_base_rate",
                                                           "mean_pred_raw", "actual_rate", "calibration")},
        "permutation_importance": imp2["permutation_importance"],
        "by_period": imp2["by_period"],
        "round2": {"cv": imp3["cv"], "selection": imp3["selection"]},
        "full_evaluation": {k: full[k] for k in ("bikes", "recovered", "repeats", "results", "held_out")},
        "tiers": imp3["tiers"],
    }))

    # ---- typical values, shown as hints in the prediction form (training rows only) ---------------
    train = clean["SPLIT"] == "train"
    speed = pd.to_numeric(rows.loc[train, "BIKE_SPEED"], errors="coerce")
    save("form_hints.json", {
        "BIKE_COST": float(cost[train].median()),
        "BIKE_SPEED": float(speed[(speed > 0) & (speed <= 30)].median()),
        "OCC_HOUR": int(rows.loc[train, "OCC_HOUR"].median()),
        "OCC_YEAR": int(clean.loc[train, "OCC_YEAR"].median()),
        "REPORT_DELAY_DAYS": float(np.round(np.expm1(clean.loc[train, "LOG_REPORT_DELAY"]).median())),
    })

    # ---- map (every located theft) ---------------------------------------------------------------
    ok = (rows["LAT_WGS84"].abs() > 1) & (rows["LONG_WGS84"].abs() > 1)
    m = rows[ok]
    order = np.argsort(y[ok].to_numpy(), kind="stable")          # recovered bikes drawn last (on top)
    m, mc_cost, my = m.iloc[order], cost[ok].iloc[order], y[ok].iloc[order]
    save("map_points.json", no_nan({
        "lat": [round(v, 5) for v in m["LAT_WGS84"]], "lon": [round(v, 5) for v in m["LONG_WGS84"]],
        "recovered": [int(v) for v in my], "hood": m["NEIGHBOURHOOD_158"].astype(str).tolist(),
        "premises": m["PREMISES_TYPE"].astype(str).tolist(),
        "bike_type": [BIKE_TYPE_NAMES.get(v, v) for v in m["BIKE_TYPE"].astype(str)],
        "cost": [None if pd.isna(v) else round(float(v)) for v in mc_cost],
        "year": [int(v) for v in m["OCC_YEAR"]], "hour": [int(v) for v in m["OCC_HOUR"]],
        "no_location": int((~ok).sum()),
    }))


if __name__ == "__main__":
    main()
