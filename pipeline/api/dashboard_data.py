# -*- coding: utf-8 -*-
"""
Numbers for the web dashboard, built ONCE when the API starts, from the clean pipeline's own outputs:
the warehouse view (39,559 victim theft reports, leaky rows already removed), the raw file (outcome
counts, hour), and the result tables of steps 1-8. Nothing here trains or re-scores a model.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import common as c

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BIKE_TYPES = {"MT": "Mountain", "RG": "Regular", "RC": "Racer", "OT": "Other", "EL": "Electric", "BM": "BMX",
              "FO": "Folding", "TO": "Touring", "SC": "Scooter", "TR": "Tricycle", "TA": "Tandem", "UN": "Unicycle",
              "RE": "Recumbent"}

# police colour codes the cleaning step keeps as codes (display names only; the model's inputs are unchanged)
SCREEN_COLOURS = {"DGR": "DARK GREY", "LGR": "LIGHT GREY"}


def _bars(series, n=None, label_map=None):
    s = series.dropna()
    vc = s.value_counts().head(n) if n else s.value_counts()
    return [{"label": label_map.get(k, k) if label_map else str(k), "value": int(v)} for k, v in vc.items()]


def _ordered(series, order):
    vc = series.value_counts()
    return [{"label": k, "value": int(vc.get(k, 0))} for k in order]


def _rates(name, col):
    t = pd.read_csv(c.TAB / f"01_recovery_by_{name}.csv")
    label_map = BIKE_TYPES if col == "BIKE_TYPE" else {}
    t[col] = t[col].astype(str).str.replace(r"\.0$", "", regex=True)    # iterrows turns 2014 into 2014.0
    return [{"label": label_map.get(r[col], r[col]), "value": r["rate_%"], "low": r["low_%"],
             "high": r["high_%"], "n": int(r["bikes"]), "k": int(r["recovered"])} for _, r in t.iterrows()]


def build():
    df = c.load_model_dataset()                                  # in-scope victim theft reports
    raw = c.load_raw()
    extra = raw.set_index("OBJECTID").loc[df["theft_id"], ["OCC_HOUR", "BIKE_COST"]].reset_index(drop=True)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)
    cost = pd.to_numeric(df["BIKE_COST"], errors="coerce")
    funnel = pd.read_csv(c.TAB / "02_row_funnel.csv")
    last_month = c.load_json(c.DATA / "hotspot_frozen.json")["periods"]["test"].split("..")[1]

    # ---------------------------------------------------------------- overview
    by_month = df["OCC_MONTH"].value_counts()
    by_hour = df["OCC_HOUR"].value_counts()
    hood = df["NEIGHBOURHOOD"].value_counts()
    prem = df["PREMISES_TYPE"].value_counts(normalize=True)
    overview = {
        "kpis": {"raw_records": int(len(raw)), "theft_reports": int(len(df)), "recovered": int(df["RECOVERED"].sum()),
                 "recovery_rate_%": round(df["RECOVERED"].mean() * 100, 2), "median_cost": float(cost[cost > 0].median()),
                 "peak_month": by_month.idxmax(), "quietest_month": by_month.idxmin(), "peak_hour": int(by_hour.idxmax()),
                 "top_neighbourhood": hood.index[0], "top_neighbourhood_thefts": int(hood.iloc[0]),
                 "top_premises": prem.index[0].title(), "top_premises_%": round(prem.iloc[0] * 100, 1),
                 "first_month": "2014-01", "last_month": last_month},
        "status_raw": _bars(raw["STATUS"].str.title()),
        "funnel": [{"label": r.step.replace("remove: ", "removed: "), "value": int(r.rows_left), "removed": int(r.removed),
                    "recovered": int(r.recovered_left), "why": r.why} for r in funnel.itertuples()],
    }

    # ---------------------------------------------------------------- when
    years = df["OCC_YEAR"].value_counts().sort_index()
    hd = df.dropna(subset=["OCC_HOUR"]).groupby(["OCC_DOW", "OCC_HOUR"]).size().unstack(fill_value=0)
    hd = hd.reindex(index=DAYS, columns=range(24), fill_value=0)
    when = {
        "by_year": [{"label": str(y), "value": int(v), "partial": bool(y == years.index.max())} for y, v in years.items()],
        "by_month": _ordered(df["OCC_MONTH"], MONTHS),
        "by_dow": _ordered(df["OCC_DOW"], DAYS),
        "by_hour": [{"label": f"{h:02d}", "value": int(by_hour.get(h, 0))} for h in range(24)],
        "hour_day": {"days": DAYS, "hours": list(range(24)), "values": hd.to_numpy().tolist()},
    }

    # ---------------------------------------------------------------- where
    where = {"top_neighbourhoods": [{"label": k, "value": int(v)} for k, v in hood.head(15).items()],
             "premises": _bars(df["PREMISES_TYPE"].str.title()),
             "location_types": _bars(df["LOCATION_TYPE"].str.title(), 12)}

    # ---------------------------------------------------------------- bikes
    edges = [1, 100, 300, 500, 700, 1000, 1500, 2500, 5000, 15001]
    band = pd.cut(cost[cost > 0].clip(upper=15000), edges, right=False)
    bikes = {"types": _bars(df["BIKE_TYPE"], 10, BIKE_TYPES),
             "cost_bands": [{"label": f"${int(i.left):,}–{int(i.right) - 1:,}", "value": int(v)}
                            for i, v in band.value_counts().sort_index().items()],
             "cost_unknown": int((~(cost > 0)).sum()),
             "makes": _bars(df["BIKE_MAKE"], 12), "colours": _bars(df["BIKE_COLOUR"].replace(SCREEN_COLOURS).str.title(), 12)}

    # ---------------------------------------------------------------- recovery rates (step 1 tables, 95% intervals)
    recovery = {"overall_%": overview["kpis"]["recovery_rate_%"],
                "by_report_delay": _rates("report_delay", "REPORT_DELAY"),
                "by_cost": _rates("cost_band", "COST_BAND"),
                "by_premises": _rates("premises_type", "PREMISES_TYPE"),
                "by_bike_type": _rates("bike_type", "BIKE_TYPE"),
                "by_year": _rates("occ_year", "OCC_YEAR"),
                "by_record_type": _rates("record_type", "RECORD_TYPE")}

    # ---------------------------------------------------------------- models (steps 6-7 + learning curve)
    frozen = c.load_json(c.FROZEN)
    chosen = frozen["chosen"]["model"]
    scores = pd.read_csv(c.TAB / "07_test_scores.csv")
    final = scores[scores.feature_set.isin(["final", "baseline"])]
    pred = pd.read_csv(c.DATA / "test_predictions.csv")
    roc = {}
    for m in ["Logistic Regression", "Random Forest", "Decision Tree"]:
        fpr, tpr, _ = roc_curve(pred["RECOVERED"], pred[f"score | final | {m}"])
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 160)).astype(int))
        roc[m] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}
    cv = pd.read_csv(c.TAB / "06_model_comparison_cv.csv")
    cv = cv[cv.feature_set == "final"]
    fwd = pd.read_csv(c.TAB / "07_forward_in_time.csv")
    fwd_final = fwd[fwd.feature_set == "final"]
    imb = pd.read_csv(c.TAB / "06_imbalance_strategies.csv")
    lc = pd.read_csv(c.TAB / "extra_learning_curve.csv") if (c.TAB / "extra_learning_curve.csv").exists() else None
    calib = pd.read_csv(c.TAB / "07_calibration.csv")
    tiers = pd.read_csv(c.TAB / "07_tiers_test.csv")
    imp = pd.read_csv(c.TAB / "07_feature_importance.csv").head(10)
    models = {
        "chosen": chosen, "rule": frozen["rule"], "imbalance": frozen["imbalance_strategy"],
        "split": {"train": int((df.SPLIT == "train").sum()), "train_recovered": int(df.loc[df.SPLIT == "train", "RECOVERED"].sum()),
                  "test": int((df.SPLIT == "test").sum()), "test_recovered": int(df.loc[df.SPLIT == "test", "RECOVERED"].sum())},
        "test": [{"model": r.model, "roc_auc": r.roc_auc, "low": r.roc_auc_low, "high": r.roc_auc_high,
                  "avg_precision": r.avg_precision, "top10": r.top10_capture, "accuracy": r.accuracy,
                  "precision": r.precision, "recall": r.recall, "f1": r.f1,
                  "cm": {"tn": int(r.TN), "fp": int(r.FP), "fn": int(r.FN), "tp": int(r.TP)}} for r in final.itertuples()],
        "roc": roc,
        "cv": [{"label": r.model, "value": r.cv_roc_auc, "low": r.cv_roc_auc - r.cv_roc_auc_se,
                "high": r.cv_roc_auc + r.cv_roc_auc_se} for r in cv.itertuples()],
        "forward": fwd_final.round(4).to_dict(orient="records"),
        "tiers": tiers.round(3).to_dict(orient="records"),
        "calibration": [{"predicted": r.predicted_chance_pct, "actual": r.actual_rate_pct, "n": int(r.bikes)}
                        for r in calib.itertuples()],
        "importance": [{"label": r.feature, "value": r.auc_drop, "sd": r.sd} for r in imp.itertuples()],
        "imbalance_table": imb.round(4).to_dict(orient="records"),
        "learning_curve": None if lc is None else lc.round(4).to_dict(orient="records"),
    }

    # ---------------------------------------------------------------- map points (rounded; recovered drawn last)
    pts = df.dropna(subset=["LATITUDE", "LONGITUDE"]).sort_values("RECOVERED")
    map_points = {"lat": pts["LATITUDE"].round(5).tolist(), "lon": pts["LONGITUDE"].round(5).tolist(),
                  "recovered": pts["RECOVERED"].astype(int).tolist(),
                  "hood": pts["NEIGHBOURHOOD"].fillna("unknown").tolist(),
                  "premises": pts["PREMISES_TYPE"].fillna("unknown").str.title().tolist(),
                  "type": pts["BIKE_TYPE"].map(lambda v: BIKE_TYPES.get(v, v)).fillna("unknown").tolist(),
                  "year": pts["OCC_YEAR"].astype(int).tolist()}

    # ---------------------------------------------------------------- team comparison and leakage
    team = json.loads((Path(__file__).with_name("team_results.json")).read_text(encoding="utf-8"))
    status = raw["STATUS"].astype(str).str.strip().str.upper()
    rtype = pd.Series(c.record_type(raw["PRIMARY_OFFENCE"]), index=raw.index)
    y = (status == "RECOVERED").astype(int)

    def pipeline_rows(name, keep):
        t = pd.DataFrame({"type": rtype[keep], "y": y[keep]}).groupby("type")["y"].agg(rows="size", recovered="sum")
        g = lambda k, col: int(t[col].get(k, 0))
        return {"pipeline": name, "rows": int(keep.sum()), "recovered": int(y[keep].sum()),
                "rate_%": round(float(y[keep].mean()) * 100, 2),
                "found_rows": g("found / seized", "rows"), "found_recovered": g("found / seized", "recovered"),
                "police_rows": g("police-initiated", "rows"), "police_recovered": g("police-initiated", "recovered")}

    team["pipelines"] = [
        pipeline_rows("Team pipeline (keeps STOLEN / RECOVERED only)", status.isin(["STOLEN", "RECOVERED"])),
        pipeline_rows("Mahlia pipeline/ (theft reports only, before duplicates)",
                      (status != "UNKNOWN") & (rtype == "theft report"))]
    leak = pd.read_csv(c.TAB / "extra_leak_check.csv")
    team["our_leak_test"] = [{"model": r.model, "clean": r.A_clean_auc, "with_leak": r.B_with_leak_auc,
                              "with_leak_real_thefts": r.C_with_leak_scored_on_real_thefts} for r in leak.itertuples()]

    return {"overview": overview, "when": when, "where": where, "bikes": bikes, "recovery": recovery,
            "models": models, "map": map_points, "team": team}
