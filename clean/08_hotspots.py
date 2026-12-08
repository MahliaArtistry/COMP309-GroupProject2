# -*- coding: utf-8 -*-
"""
STEP 8 - THEFT HOTSPOT FORECAST (model B: helps users BEFORE a theft)
Question: how many bikes will be stolen in each neighbourhood NEXT MONTH?

Why a second model: recovery (model A) has only 290 positive cases and no recovery facts in the data,
so it can only rank cases into tiers. WHERE and WHEN thefts happen is learned from every theft
(~40,000 bikes) and is far more predictable.

Data   : warehouse - every real theft report (found/seized and police-initiated rows are not thefts
         and are left out; exact duplicates and pre-2014 rows too). Bikes whose OUTCOME is unknown
         are kept: the theft itself is known. The month the data ends in is left out because thefts
         from its last days are reported later (not in the file yet).
Unit   : one row = one neighbourhood x one month; target = bikes stolen there that month.
No leak: every feature uses ONLY months before the target month (lags, averages).
Honesty (same discipline as model A):
         train 2015-2020 -> choose on 2021-2022 (validation) -> FREEZE the choice ->
         open the sealed 2023+ test ONCE (logged in hotspot_test_log.json).
Rule   : lowest Poisson deviance on validation months; a simpler candidate wins if it is within
         one standard error (paired by month). Simple rules ("same as last month" ...) are candidates
         too, so the model must BEAT them to be chosen.

    python 08_hotspots.py                  full run (opens the test)
    python 08_hotspots.py --validate-only  stop after freezing (test stays sealed)

Output : outputs/model/hotspot_model.pkl (+ .sha256), outputs/data/hotspot_*.{csv,json},
         outputs/tables/08_*, outputs/figures/08_*, outputs/maps/08_hotspot_forecast.html
"""
# %% Setup
from datetime import datetime
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import common as c

TRAIN_END, VALID_END = pd.Period("2020-12", "M"), pd.Period("2022-12", "M")
TOP_SHARE = 0.10                                     # "hotspot" = top 10% of neighbourhoods in a month
HOT_FROZEN = c.DATA / "hotspot_frozen.json"
HOT_TEST_LOG = c.DATA / "hotspot_test_log.json"
HOT_COUNTS = c.DATA / "hotspot_counts.csv"
VALIDATE_ONLY = "--validate-only" in sys.argv
findings = []
if HOT_FROZEN.exists():
    HOT_FROZEN.unlink()                              # a new run must freeze again before any test

# %% 1. Thefts per neighbourhood per month
c.section("1. THEFTS PER NEIGHBOURHOOD PER MONTH (warehouse)")
with c.warehouse() as con:
    t = pd.read_sql("SELECT f.theft_id, f.occ_date_key, f.exclusion_reason, s.NEIGHBOURHOOD, s.LATITUDE, s.LONGITUDE "
                    "FROM fact_theft f JOIN silver_thefts s USING(theft_id) WHERE f.record_type = 'theft report'", con)
    last_report = con.execute("SELECT MAX(report_date_key) FROM fact_theft").fetchone()[0]
LAST_MONTH = pd.Period(pd.to_datetime(str(int(last_report)), format="%Y%m%d"), "M") - 1
t["date"] = pd.to_datetime(t["occ_date_key"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
t["month"] = t["date"].dt.to_period("M")
usable = t["exclusion_reason"].isna() | (t["exclusion_reason"] == "outcome UNKNOWN")
in_range = (t["month"] >= pd.Period(f"{c.FIRST_YEAR}-01", "M")) & (t["month"] <= LAST_MONTH)
no_hood = usable & in_range & t["NEIGHBOURHOOD"].isna()
t = t[usable & in_range & t["NEIGHBOURHOOD"].notna()].copy()
print(f"Theft reports used: {len(t):,} bikes, {c.FIRST_YEAR}-01 to {LAST_MONTH} "
      f"({no_hood.sum()} without a neighbourhood left out; data ends {pd.Period(LAST_MONTH + 1)}, an incomplete month)")

hoods = sorted(t["NEIGHBOURHOOD"].unique())
months = pd.period_range(f"{c.FIRST_YEAR}-01", LAST_MONTH, freq="M")
counts = (t.groupby(["NEIGHBOURHOOD", "month"]).size().unstack(fill_value=0)
          .reindex(index=hoods, columns=months, fill_value=0))
counts.to_csv(HOT_COUNTS)
print(f"Grid: {len(hoods)} neighbourhoods x {len(months)} months; a neighbourhood-month has "
      f"{counts.to_numpy().mean():.2f} thefts on average (max {counts.to_numpy().max()})")
findings.append(f"Hotspot data: {len(t):,} real theft reports, {len(hoods)} neighbourhoods x {len(months)} months "
                f"({c.FIRST_YEAR}-01 to {LAST_MONTH}); {LAST_MONTH + 1} left out as incomplete.")

# neighbourhood centre (median theft location) from TRAINING months only -> distance from downtown
train_pts = t[t["month"] <= TRAIN_END]
centre = train_pts.groupby("NEIGHBOURHOOD")[["LATITUDE", "LONGITUDE"]].median().reindex(hoods)
centre = centre.fillna(centre.median())
lat0, lon0 = np.radians(c.DOWNTOWN[0]), np.radians(c.DOWNTOWN[1])
lat, lon = np.radians(centre["LATITUDE"]), np.radians(centre["LONGITUDE"])
centre["km_from_downtown"] = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat - lat0) / 2) ** 2
                                                          + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2))

# %% 2. Features: only months BEFORE the target month
c.section("2. FEATURES (past months only)")
COUNT_FEATS = ["lag1", "lag2", "lag3", "lag12", "avg3", "avg12", "avg_all", "same_month_avg", "city_lag1", "city_lag12"]
FEATS = COUNT_FEATS + ["cal_month", "km_from_downtown"]


def features_for(counts, next_month=False):
    """One row per neighbourhood x month (from the 13th month on). Column j's features use columns < j only.
    next_month=True adds one row per neighbourhood for the month AFTER the data (target unknown)."""
    C = counts.to_numpy(float)
    cols = list(counts.columns)
    if next_month:
        C = np.column_stack([C, np.full(len(C), np.nan)])
        cols.append(cols[-1] + 1)
    city = np.nansum(C, axis=0)
    cum = np.cumsum(np.nan_to_num(C), axis=1)
    parts = []
    for j in range(12, C.shape[1]):
        parts.append(pd.DataFrame({
            "NEIGHBOURHOOD": counts.index, "month": cols[j], "thefts": C[:, j],
            "lag1": C[:, j - 1], "lag2": C[:, j - 2], "lag3": C[:, j - 3], "lag12": C[:, j - 12],
            "avg3": C[:, j - 3:j].mean(1), "avg12": C[:, j - 12:j].mean(1), "avg_all": cum[:, j - 1] / j,
            "same_month_avg": C[:, j - 12::-12].mean(1),          # same calendar month, every earlier year
            "city_lag1": city[j - 1], "city_lag12": city[j - 12], "cal_month": cols[j].month}))
    out = pd.concat(parts, ignore_index=True)
    return out.merge(centre[["km_from_downtown"]], left_on="NEIGHBOURHOOD", right_index=True, how="left")


rows = features_for(counts)
train = rows[rows["month"] <= TRAIN_END]
valid = rows[(rows["month"] > TRAIN_END) & (rows["month"] <= VALID_END)]
print(f"Rows: train {len(train):,} ({train.month.min()} to {train.month.max()}), "
      f"validation {len(valid):,} ({valid.month.min()} to {valid.month.max()}); test months stay sealed.")
feat_table = pd.DataFrame([
    ("lag1 / lag2 / lag3", "thefts there 1, 2 and 3 months before"),
    ("lag12", "thefts there in the same month last year"),
    ("avg3 / avg12 / avg_all", "average monthly thefts there over the last 3 months / 12 months / all earlier months"),
    ("same_month_avg", "average for this calendar month in all earlier years (seasonality of the place)"),
    ("city_lag1 / city_lag12", "thefts in the whole city last month / same month last year"),
    ("cal_month", "calendar month (summer vs winter)"),
    ("km_from_downtown", "distance of the neighbourhood centre from Yonge & Queen (centre from training months)"),
], columns=["feature", "meaning (all from months BEFORE the target month)"])
print(feat_table.to_string(index=False))
c.save_table(feat_table, "08_hotspot_features", index=False)


# %% 3. Candidates
def poisson_glm():
    prep = ColumnTransformer([
        ("counts", Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]), COUNT_FEATS),
        ("month", OneHotEncoder(handle_unknown="ignore"), ["cal_month"]),
        ("km", StandardScaler(), ["km_from_downtown"])])
    return Pipeline([("prep", prep), ("model", PoissonRegressor(alpha=1e-3, max_iter=3000))])


# fixed, sensible settings (not tuned); listed from simplest to most complex
CANDIDATES = {
    "Rule: same as last month": ("rule", "lag1"),
    "Rule: same month last year": ("rule", "lag12"),
    "Rule: 12-month average": ("rule", "avg12"),
    "Poisson regression": ("model", poisson_glm),
    "Random Forest": ("model", lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5,
                                                             n_jobs=-1, random_state=c.SEED)),
    "Gradient Boosting (Poisson)": ("model", lambda: HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=400, min_samples_leaf=40, l2_regularization=1.0,
        random_state=c.SEED)),
}


def fit_predict(name, fit_rows, pred_rows):
    kind, what = CANDIDATES[name]
    if kind == "rule":
        return None, pred_rows[what].to_numpy(float)
    model = what().fit(fit_rows[FEATS], fit_rows["thefts"])
    return model, model.predict(pred_rows[FEATS])


def monthly_scores(rows_, pred):
    """Per month: error (MAE, Poisson deviance) and HOTSPOT CAPTURE = share of that month's thefts that
    happened in the top 10% of neighbourhoods the forecast picked (random picking ~10%)."""
    y, p = rows_["thefts"].to_numpy(float), np.clip(pred, 0.05, None)   # deviance needs a forecast > 0
    out = []
    for m, idx in rows_.groupby("month").indices.items():
        yy, pp = y[idx], p[idx]
        k = int(round(TOP_SHARE * len(yy)))
        out.append({"month": m, "mae": np.abs(yy - pp).mean(), "deviance": mean_poisson_deviance(yy, pp),
                    "capture": yy[np.argsort(-pp, kind="stable")[:k]].sum() / yy.sum(),
                    "best_capture": np.sort(yy)[::-1][:k].sum() / yy.sum(),
                    "spearman": spearmanr(yy, pp).statistic})
    return pd.DataFrame(out)


def summary(ms):
    return {"MAE": ms.mae.mean(), "Poisson deviance": ms.deviance.mean(), "hotspot capture": ms.capture.mean(),
            "best possible capture": ms.best_capture.mean(), "rank correlation": ms.spearman.mean()}


# %% 4. Choose on the validation months, then FREEZE
c.section("4. CHOOSE ON VALIDATION MONTHS (2021-2022)")
val_ms = {}
for name in CANDIDATES:
    _, pred = fit_predict(name, train, valid)
    val_ms[name] = monthly_scores(valid, pred)
val = pd.DataFrame({n: summary(ms) for n, ms in val_ms.items()}).T
best = val["Poisson deviance"].idxmin()
gap = {n: val_ms[n].deviance.to_numpy() - val_ms[best].deviance.to_numpy() for n in CANDIDATES}
val["dev_minus_best"] = [gap[n].mean() for n in val.index]
val["paired_se"] = [gap[n].std(ddof=1) / np.sqrt(len(gap[n])) for n in val.index]
eligible = [n for n in CANDIDATES if gap[n].mean() <= val.loc[n, "paired_se"]]
chosen = next(n for n in CANDIDATES if n in eligible)        # simplest eligible
print(val.round(4).to_string())
print(f"\nBest: {best}; within one SE: {eligible} -> CHOSEN: {chosen}")
c.save_table(val.round(4).rename_axis("candidate"), "08_hotspot_validation")
findings.append("Validation (2021-2022) Poisson deviance: " + "; ".join(
    f"{n} {r['Poisson deviance']:.3f}" for n, r in val.iterrows()) + f". Chosen (one-SE rule): {chosen}.")

frozen = {"frozen_at": datetime.now().isoformat(timespec="seconds"), "chosen": chosen,
          "rule": "lowest mean Poisson deviance on validation months 2021-2022; simplest candidate within one "
                  "paired standard error wins", "candidates": list(CANDIDATES), "features": FEATS,
          "periods": {"train": f"2015-01..{TRAIN_END}", "validation": f"{TRAIN_END + 1}..{VALID_END}",
                      "test": f"{VALID_END + 1}..{LAST_MONTH}"},
          "validation": val.round(5).reset_index(names="candidate").to_dict(orient="records"),
          "counts_sha256": c.sha256(HOT_COUNTS)}
c.save_json(frozen, HOT_FROZEN)
frozen_sha = c.sha256(HOT_FROZEN)
print(f"Frozen -> outputs/data/hotspot_frozen.json ({frozen_sha[:12]}...)")
if VALIDATE_ONLY:
    print("--validate-only: stopping here; the test months were not used.")
    sys.exit(0)

# %% 5. Open the sealed test ONCE (2023 to the last complete month)
c.section("5. TEST: 2023 ON (sealed until now)")
frozen = c.load_json(HOT_FROZEN)
assert c.sha256(HOT_COUNTS) == frozen["counts_sha256"], "data changed after the choice was frozen"
CHOSEN = frozen["chosen"]
fit_rows = rows[rows["month"] <= VALID_END]
test = rows[rows["month"] > VALID_END]
test_ms, test_pred = {}, {}
for name in CANDIDATES:                                       # all reported; only the frozen one was chosen
    _, test_pred[name] = fit_predict(name, fit_rows, test)
    test_ms[name] = monthly_scores(test, test_pred[name])
res = pd.DataFrame({n: summary(ms) for n, ms in test_ms.items()}).T
res["chosen"] = res.index == CHOSEN
print(res.round(4).to_string())
c.save_table(res.round(4).rename_axis("candidate"), "08_hotspot_test")

rng = np.random.default_rng(c.SEED)
n_m = len(test_ms[CHOSEN])
boot = [rng.integers(0, n_m, n_m) for _ in range(2000)]
pairs = []
for other in [n for n in CANDIDATES if n != CHOSEN]:
    for metric, better in (("capture", "higher"), ("deviance", "lower")):
        d = test_ms[CHOSEN][metric].to_numpy() - test_ms[other][metric].to_numpy()
        bs = [d[i].mean() for i in boot]
        pairs.append({"chosen_minus": other, "metric": metric, "better_if": better, "difference": d.mean(),
                      "low_95": np.percentile(bs, 2.5), "high_95": np.percentile(bs, 97.5)})
pairs = pd.DataFrame(pairs).round(4)
print("\nChosen minus each other candidate (bootstrap over test months):\n" + pairs.to_string(index=False))
c.save_table(pairs, "08_hotspot_paired", index=False)

ch = res.loc[CHOSEN]
hot_k = int(round(TOP_SHARE * len(hoods)))
findings.append(f"TEST ({VALID_END + 1} to {LAST_MONTH}, {n_m} months, opened once): {CHOSEN} - the {hot_k} neighbourhoods "
                f"it flags each month ({TOP_SHARE:.0%} of {len(hoods)}) hold {ch['hotspot capture']:.0%} of that month's "
                f"thefts (random ~{TOP_SHARE:.0%}, best possible {ch['best possible capture']:.0%}); "
                f"MAE {ch['MAE']:.2f} thefts per neighbourhood-month; rank correlation {ch['rank correlation']:.2f}.")
for other in [n for n in CANDIDATES if n.startswith("Rule") and n != CHOSEN]:
    r = pairs[(pairs.chosen_minus == other) & (pairs.metric == "capture")].iloc[0]
    findings.append(f"vs '{other}': capture {r.difference:+.3f} (95% {r.low_95:+.3f} to {r.high_95:+.3f}).")

# city totals over the test months (sum of neighbourhood forecasts)
city = test.assign(pred=test_pred[CHOSEN]).groupby("month")[["thefts", "pred"]].sum()
fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.6, 1]})
x = city.index.to_timestamp()
axes[0].plot(x, city["thefts"], color=c.INK_2, label="actual thefts")
axes[0].plot(x, city["pred"], color=c.BLUE, label=f"forecast ({CHOSEN})")
axes[0].set_title("Whole city, test months: forecast vs actual")
axes[0].set_ylabel("bikes stolen per month")
axes[0].legend()
order = res.sort_values("hotspot capture").index
axes[1].barh([c.short(n, 30) for n in order], res.loc[order, "hotspot capture"] * 100, height=0.6,
             color=[c.BLUE if n == CHOSEN else c.GREY for n in order])
axes[1].axvline(TOP_SHARE * 100, color=c.INK_2, lw=1, ls="--")
axes[1].axvline(res["best possible capture"].mean() * 100, color=c.ORANGE, lw=1, ls="--")
axes[1].set_xlabel("% of thefts inside the flagged top 10% (dashed: random / best possible)")
axes[1].set_title("Hotspot capture on the test months")
c.save_fig("08_hotspot_test")

# %% 6. WHEN: hour x weekday (learned 2014-2022, checked on 2023+)
c.section("6. WHEN DO THEFTS HAPPEN (hour x weekday)")
raw = c.load_raw()[["OBJECTID", "OCC_HOUR", "OCC_DOW"]].rename(columns={"OBJECTID": "theft_id"})
w = t.merge(raw, on="theft_id", how="left").dropna(subset=["OCC_HOUR", "OCC_DOW"])
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
w["OCC_DOW"] = w["OCC_DOW"].astype(str).str.strip().str.title()


def hour_day(frame):
    g = frame.groupby(["OCC_DOW", "OCC_HOUR"]).size().unstack(fill_value=0).reindex(index=DAYS, columns=range(24),
                                                                                   fill_value=0)
    return g / g.to_numpy().sum() * 100


past_hd = hour_day(w[w["month"] <= VALID_END])
future_hd = hour_day(w[w["month"] > VALID_END])
stable = np.corrcoef(past_hd.to_numpy().ravel(), future_hd.to_numpy().ravel())[0, 1]
risk = (past_hd / past_hd.to_numpy().mean()).stack().rename("times_average").reset_index()
risk = risk.sort_values("times_average", ascending=False)
risk["share_of_week_%"] = [past_hd.loc[d, h] for d, h in zip(risk.OCC_DOW, risk.OCC_HOUR)]
print("Riskiest hours (2014-2022):\n" + risk.head(10).round(2).to_string(index=False))
print(f"Same pattern in 2023+? correlation of the 168 hour-weekday shares = {stable:.2f}")
c.save_table(risk.round(3), "08_when_risk", index=False)
top = risk.head(3)
findings.append("Riskiest hours (2014-2022): " + "; ".join(f"{r.OCC_DOW} {int(r.OCC_HOUR):02d}:00 "
                f"({r.times_average:.1f}x the average hour)" for r in top.itertuples())
                + f". The hour-weekday pattern held in 2023+ (correlation {stable:.2f}).")

fig, ax = plt.subplots(figsize=(12, 3.6))
im = ax.imshow(past_hd.to_numpy(), cmap="Blues", aspect="auto")
ax.set_yticks(range(7), DAYS)
ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
ax.grid(False)
ax.set_title("When bikes are stolen, 2014-2022 (% of all thefts; darker = more)")
fig.colorbar(im, ax=ax, label="% of thefts")
c.save_fig("08_when_heatmap")

# %% 7. FINAL forecast for users: refit on every month, forecast the next month
c.section("7. FINAL FORECAST FOR USERS")
model, _ = fit_predict(CHOSEN, rows, rows.head(1))
nxt = features_for(counts, next_month=True)
nxt = nxt[nxt["month"] == LAST_MONTH + 1].copy()
kind, what = CANDIDATES[CHOSEN]
nxt["forecast"] = nxt[what].to_numpy(float) if kind == "rule" else model.predict(nxt[FEATS])
nxt["rank"] = nxt["forecast"].rank(ascending=False, method="first").astype(int)
n_h = len(nxt)
nxt["risk_level"] = np.select([nxt["rank"] <= round(0.10 * n_h), nxt["rank"] <= round(0.30 * n_h)],
                              ["Hotspot (top 10%)", "Above average (next 20%)"], "Lower")
forecast = (nxt[["NEIGHBOURHOOD", "forecast", "avg12", "lag12", "rank", "risk_level"]]
            .rename(columns={"avg12": "avg_last_12_months", "lag12": "same_month_last_year"})
            .sort_values("rank").round(2))
print(f"Forecast for {LAST_MONTH + 1} (top 15):\n" + forecast.head(15).to_string(index=False))
c.save_table(forecast, "08_hotspot_forecast", index=False)
findings.append(f"Forecast for {LAST_MONTH + 1}: top hotspots " + ", ".join(forecast.head(5)["NEIGHBOURHOOD"]) + ".")

bundle = {"model": model, "chosen": CHOSEN, "rule_column": what if kind == "rule" else None, "features": FEATS,
          "last_month": str(LAST_MONTH), "forecast_month": str(LAST_MONTH + 1), "forecast": forecast,
          "when_risk": risk, "frozen_sha256": frozen_sha,
          "test_scores": {k: float(v) for k, v in ch.drop("chosen").items()},
          "created": datetime.now().isoformat(timespec="seconds")}
with open(c.MODEL_DIR / "hotspot_model.pkl", "wb") as f:
    pickle.dump(bundle, f)
(c.MODEL_DIR / "hotspot_model.sha256").write_text(c.sha256(c.MODEL_DIR / "hotspot_model.pkl") + "  hotspot_model.pkl\n",
                                                  encoding="utf-8")
print("Saved outputs/model/hotspot_model.pkl + .sha256")

# %% 8. Folium map: next month's forecast + last 12 months of thefts
c.section("8. FOLIUM HOTSPOT MAP")
import folium  # noqa: E402
from folium.plugins import HeatMap  # noqa: E402

geo = forecast.merge(centre, left_on="NEIGHBOURHOOD", right_index=True)
ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
m = folium.Map(location=list(c.DOWNTOWN), zoom_start=12, tiles="OpenStreetMap")
layer = folium.FeatureGroup(name=f"Forecast thefts, {LAST_MONTH + 1} (darker/bigger = more)")
fmax = geo["forecast"].max()
for r in geo.itertuples():
    k = min(int((1 - (r.rank - 1) / n_h) * len(ramp)), len(ramp) - 1)
    folium.CircleMarker([r.LATITUDE, r.LONGITUDE], radius=4 + 16 * np.sqrt(max(r.forecast, 0) / fmax), color=ramp[k],
                        weight=1, fill=True, fill_color=ramp[k], fill_opacity=0.85,
                        tooltip=f"{r.NEIGHBOURHOOD}: forecast {r.forecast:.1f} thefts in {LAST_MONTH + 1} "
                                f"(rank {r.rank} of {n_h}, {r.risk_level}); last 12 months averaged "
                                f"{r.avg_last_12_months:.1f}/month").add_to(layer)
layer.add_to(m)
recent = t[t["month"] > LAST_MONTH - 12].dropna(subset=["LATITUDE", "LONGITUDE"])
heat = folium.FeatureGroup(name=f"Actual thefts, last 12 months ({len(recent):,} bikes)", show=False)
HeatMap(recent[["LATITUDE", "LONGITUDE"]].to_numpy().tolist(), radius=9, blur=12, min_opacity=0.25).add_to(heat)
heat.add_to(m)
folium.LayerControl(collapsed=False).add_to(m)
m.save(c.MAPS / "08_hotspot_forecast.html")
print("  map saved: outputs/maps/08_hotspot_forecast.html")

# %% Log the test opening, findings, run log
log = c.load_json(HOT_TEST_LOG) if HOT_TEST_LOG.exists() else []
log.append({"opened": datetime.now().isoformat(timespec="seconds"), "frozen_sha256": frozen_sha,
            "frozen_at": frozen["frozen_at"], "chosen": CHOSEN, "test_capture": float(ch["hotspot capture"])})
c.save_json(log, HOT_TEST_LOG)
c.write_findings("08", findings)
c.log_run("08_hotspots", chosen=CHOSEN, test_capture=float(ch["hotspot capture"]), test_mae=float(ch["MAE"]),
          forecast_month=str(LAST_MONTH + 1))
