# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
MODEL IMPROVEMENT AND RELIABILITY (step 5 of the version-2 analysis)

Goal: make the results MORE TRUSTWORTHY and test real improvements. Nothing is kept unless a
fair test shows it helps; results that do not help are reported too.

    1. Repeated grouped cross-validation (5 folds x 3 repeats, training bikes only) for every
       model x feature variant, with a paired comparison against the step-4 model
    2. Selection rule, fixed BEFORE seeing results: highest mean CV average precision; if its gain
       over the step-4 model is not clearly above zero, keep the simpler step-4 model
    3. Time-based validation: train on 2014-2022, predict 2023-2026 (how it would work in real use)
    4. Probability calibration (Platt scaling) - Brier score and a calibration table
    5. Explanation: partial dependence, permutation importance, performance by period, error analysis
    6. The test bikes are used ONCE, for the final model

Feature variants (all fitted inside the pipeline, so nothing leaks from the validation fold):
    Base              - the step-4 features (one-hot categories, standardised numbers)
    Delay bands       - + report-delay band (same day / 1 day / 2-7 / 8-30 / 30+) and a same-day flag
    Brand encoding    - brand as a smoothed target encoding instead of ~100 one-hot columns
    Neighbourhood     - + neighbourhood theft count (from the training fold)
    All               - all three together
"""
import datetime
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore")
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
sys.path.insert(0, os.path.join(FOLDER, "src"))
import bike_cleaning_v2 as cv2     # noqa: E402
import bike_model_v2 as bm         # noqa: E402

DATA_DIR = os.path.join(FOLDER, "data")
FIG_DIR = os.path.join(FOLDER, "figures", "v2")
API_DIR = os.path.join(FOLDER, "backend", "model")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
SEED = 42
RNG = np.random.default_rng(SEED)
out = {}
T0 = time.time()


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


# %% 1. Data (same rows and split as step 4)
csv = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv") and "bicycle" in f.lower()][0]
raw = pd.read_csv(os.path.join(FOLDER, "data", csv), low_memory=False)
raw.columns = raw.columns.str.strip().str.upper()
raw = raw[raw["OCC_YEAR"] >= 2014].copy()
raw["STATUS"] = raw["STATUS"].astype(str).str.strip().str.upper()
victim = raw["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")
rows = raw[victim & (raw["STATUS"] != "UNKNOWN")].copy()
make_map = cv2.load_make_map(os.path.join(DATA_DIR, "v2_make_map.csv"))
X_all = bm.add_derived(cv2.clean_features_v2(rows, make_map))
y_all = (rows["STATUS"] == "RECOVERED").astype(int).to_numpy()
groups = rows["EVENT_UNIQUE_ID"].to_numpy()
test_ids = set(pd.read_csv(os.path.join(DATA_DIR, "test_event_ids.csv"))["EVENT_UNIQUE_ID"])
is_test = rows["EVENT_UNIQUE_ID"].isin(test_ids).to_numpy()
X_tr, y_tr, g_tr = X_all[~is_test], y_all[~is_test], groups[~is_test]
X_te, y_te = X_all[is_test], y_all[is_test]
print(f"Train {len(y_tr):,} ({y_tr.sum()} recovered) | Test {len(y_te):,} ({y_te.sum()} recovered)")

CAT = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "OCC_MONTH", "OCC_DOW"]
NUM = ["LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH", "OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_YEAR",
       "LOG_REPORT_DELAY", "MULTI_COLOUR", "HOUR_IS_DEFAULT"]
NO_MAKE = [c for c in CAT if c != "BIKE_MAKE"]
VARIANTS = {
    "Base": dict(onehot=CAT, numeric=NUM),
    "Delay bands": dict(onehot=CAT + ["DELAY_BAND"], numeric=NUM + ["SAME_DAY"]),
    "Brand encoding": dict(onehot=NO_MAKE, numeric=NUM, target_enc=["BIKE_MAKE"]),
    "Neighbourhood": dict(onehot=CAT, numeric=NUM, frequency=["NEIGHBOURHOOD_158"]),
    "All": dict(onehot=NO_MAKE + ["DELAY_BAND"], numeric=NUM + ["SAME_DAY"], target_enc=["BIKE_MAKE"],
                frequency=["NEIGHBOURHOOD_158"]),
}
# Fixed settings (no tuning against the results): RF = the step-4 winner's settings
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(C=0.1, max_iter=4000),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=50,
                                                    n_jobs=-1, random_state=SEED),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                                min_samples_leaf=50, l2_regularization=1.0,
                                                                early_stopping=False, random_state=SEED),
}
REFERENCE = ("Random Forest", "Base")          # the step-4 model


def make_pipe(model, variant):
    return Pipeline([("prep", bm.build_preprocessor_v2(**VARIANTS[variant])), ("model", MODELS[model]())])


def top10_share(y, p):
    k = int(round(len(y) * 0.10))
    return y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1)


# %% 2. Repeated grouped cross-validation (training bikes only)
splits = []
for r in range(3):
    splits += list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r).split(X_tr, y_tr, g_tr))
scores = {}
for model in MODELS:
    for variant in VARIANTS:
        rec = []
        for a, b in splits:
            pipe = make_pipe(model, variant).fit(X_tr.iloc[a], y_tr[a])
            p = pipe.predict_proba(X_tr.iloc[b])[:, 1]
            rec.append((roc_auc_score(y_tr[b], p), average_precision_score(y_tr[b], p), top10_share(y_tr[b], p)))
        scores[(model, variant)] = np.array(rec)
        m = scores[(model, variant)].mean(axis=0)
        print(f"{model:20} {variant:15} ROC-AUC {m[0]:.4f}  AP {m[1]:.4f}  top-10% {m[2] * 100:.1f}%   [{time.time() - T0:.0f}s]")

ref = scores[REFERENCE]
cv_rows = []
for (model, variant), s in scores.items():
    d = s[:, 1] - ref[:, 1]                        # paired difference in average precision, split by split
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if (model, variant) != REFERENCE else 0.0
    dr = s[:, 0] - ref[:, 0]
    cv_rows.append({"model": model, "variant": variant, "roc_auc": float(s[:, 0].mean()), "roc_auc_sd": float(s[:, 0].std(ddof=1)),
                    "ap": float(s[:, 1].mean()), "ap_sd": float(s[:, 1].std(ddof=1)), "top10": float(s[:, 2].mean()),
                    "ap_diff": float(d.mean()), "ap_diff_lo": float(d.mean() - half), "ap_diff_hi": float(d.mean() + half),
                    "auc_diff": float(dr.mean()), "wins": int((d > 0).sum()), "splits": len(d)})
cvt = pd.DataFrame(cv_rows).sort_values("ap", ascending=False)
display(cvt.round(4))
out["cv"] = cvt.to_dict("records")
out["cv_note"] = ("15 splits share training bikes, so the paired interval is approximate; "
                  "differences whose interval includes 0 are treated as 'no clear gain'.")

# Selection rule (decided before running): best mean AP; keep the step-4 model unless the gain is clear
top = cvt.iloc[0]
clear_gain = (top["model"], top["variant"]) != REFERENCE and top["ap_diff_lo"] > 0
FINAL = (top["model"], top["variant"]) if clear_gain else REFERENCE
out["selection"] = {"top": [top["model"], top["variant"]], "clear_gain": bool(clear_gain), "final": list(FINAL)}
print(f"\nTop by CV average precision: {top['model']} + {top['variant']} "
      f"(AP gain vs step 4 {top['ap_diff']:+.4f}, 95% CI {top['ap_diff_lo']:+.4f} to {top['ap_diff_hi']:+.4f})")
print(f"FINAL MODEL: {FINAL[0]} + {FINAL[1]}" + ("" if clear_gain else "  (gain not clear -> keep the step-4 model)"))


# %% 3. Time-based validation: train 2014-2022, predict 2023-2026 (all victim reports)
past, future = X_all["OCC_YEAR"] <= 2022, X_all["OCC_YEAR"] >= 2023
time_rows = []
for key in dict.fromkeys([REFERENCE, FINAL, ("Logistic Regression", "Base"), ("Gradient Boosting", "Base")]):
    pipe = make_pipe(*key).fit(X_all[past], y_all[past])
    p = pipe.predict_proba(X_all[future])[:, 1]
    yf = y_all[future]
    boots = [roc_auc_score(yf[i], p[i]) for i in RNG.integers(0, len(yf), size=(1000, len(yf))) if yf[i].sum() > 0]
    time_rows.append({"model": key[0], "variant": key[1], "roc_auc": float(roc_auc_score(yf, p)),
                      "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
                      "ap": float(average_precision_score(yf, p)), "top10": float(top10_share(yf, p))})
out["time_validation"] = {"train_rows": int(past.sum()), "train_recovered": int(y_all[past].sum()),
                          "test_rows": int(future.sum()), "test_recovered": int(y_all[future].sum()),
                          "train_rate": float(y_all[past].mean()), "test_rate": float(y_all[future].mean()), "rows": time_rows}
print("\nTime-based validation (train 2014-2022, test 2023-2026):")
display(pd.DataFrame(time_rows).round(4))


# %% 4. Final model: fit on all training bikes, calibrate, evaluate ONCE on the test bikes
final = make_pipe(*FINAL).fit(X_tr, y_tr)
p_raw = final.predict_proba(X_te)[:, 1]
cal = CalibratedClassifierCV(make_pipe(*FINAL), method="sigmoid",
                             cv=list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_tr, y_tr, g_tr)))
cal.fit(X_tr, y_tr)
p_cal = cal.predict_proba(X_te)[:, 1]
boots = [roc_auc_score(y_te[i], p_raw[i]) for i in RNG.integers(0, len(y_te), size=(2000, len(y_te))) if y_te[i].sum() > 0]
bins = pd.qcut(p_cal, 5, duplicates="drop")
calib = pd.DataFrame({"p": p_cal, "y": y_te}).groupby(bins, observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
out["final_test"] = {"model": FINAL[0], "variant": FINAL[1], "roc_auc": float(roc_auc_score(y_te, p_raw)),
                     "roc_lo": float(np.percentile(boots, 2.5)), "roc_hi": float(np.percentile(boots, 97.5)),
                     "ap": float(average_precision_score(y_te, p_raw)), "top10": float(top10_share(y_te, p_raw)),
                     "brier_raw": float(brier_score_loss(y_te, p_raw)), "brier_cal": float(brier_score_loss(y_te, p_cal)),
                     "brier_base_rate": float(brier_score_loss(y_te, np.full(len(y_te), y_tr.mean()))),
                     "mean_pred_raw": float(p_raw.mean()), "mean_pred_cal": float(p_cal.mean()), "actual_rate": float(y_te.mean()),
                     "calibration": [{"predicted": float(r.predicted), "observed": float(r.observed), "n": int(r.n)}
                                     for r in calib.itertuples()]}
print(f"\nFINAL on the test bikes: ROC-AUC {out['final_test']['roc_auc']:.3f} "
      f"(95% CI {out['final_test']['roc_lo']:.3f}-{out['final_test']['roc_hi']:.3f}), AP {out['final_test']['ap']:.4f}, "
      f"top-10% finds {out['final_test']['top10'] * 100:.0f}% of recovered bikes")
print(f"Brier score: raw {out['final_test']['brier_raw']:.5f}, calibrated {out['final_test']['brier_cal']:.5f}, "
      f"always-the-average {out['final_test']['brier_base_rate']:.5f}")
display(calib.round(4))


# %% 5. Explanation
# 5a. Partial dependence: how the predicted chance changes with one feature, the others held as they are
pd_out = {}
for col, back, label in (("LOG_REPORT_DELAY", lambda v: np.expm1(v), "Days until reported"),
                         ("LOG_BIKE_COST", lambda v: np.expm1(v), "Cost of the bike ($)"),
                         ("OCC_YEAR", lambda v: v, "Year of the theft")):
    sample = X_tr[X_tr[col].notna()].sample(4000, random_state=SEED)   # grid from KNOWN values only (blank cost -> NaN grid)
    r = partial_dependence(final, sample, [col], kind="average", grid_resolution=25, percentiles=(0.02, 0.98))
    pd_out[label] = {"x": [float(back(v)) for v in r["grid_values"][0]], "y": [float(v) for v in r["average"][0]]}
out["partial_dependence"] = pd_out

# 5b. Permutation importance on the test bikes (how much ROC-AUC drops when a column is shuffled)
used = sorted(set(sum([list(v) for k, v in VARIANTS[FINAL[1]].items()], [])))
pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
cols = list(X_te.columns)
imp = sorted([{"feature": c, "drop": float(pi.importances_mean[cols.index(c)]), "sd": float(pi.importances_std[cols.index(c)])}
              for c in used], key=lambda d: -d["drop"])
out["permutation_importance"] = imp

# 5c. Performance by period (is the model drifting?)
period = pd.cut(X_te["OCC_YEAR"], [2013, 2017, 2021, 2026], labels=["2014-2017", "2018-2021", "2022-2026"])
per = []
for lab in period.cat.categories:
    m = (period == lab).to_numpy()
    per.append({"period": lab, "bikes": int(m.sum()), "recovered": int(y_te[m].sum()),
                "roc_auc": float(roc_auc_score(y_te[m], p_raw[m])) if 0 < y_te[m].sum() < m.sum() else None})
out["by_period"] = per

# 5d. Error analysis: recovered test bikes the model ranks in its top 10% vs the ones it misses
cut = np.sort(p_raw)[::-1][int(round(len(p_raw) * 0.10)) - 1]
rec = X_te[y_te == 1].assign(p=p_raw[y_te == 1])
rec["group"] = np.where(rec["p"] >= cut, "found in top 10%", "missed")
ea = rec.groupby("group").agg(bikes=("p", "size"),
                              median_delay_days=("LOG_REPORT_DELAY", lambda s: float(np.expm1(s).median())),
                              median_cost=("LOG_BIKE_COST", lambda s: float(np.expm1(s.dropna()).median())),
                              median_year=("OCC_YEAR", "median"),
                              brand_known_pct=("BIKE_MAKE", lambda s: float(s.notna().mean() * 100)))
out["error_analysis"] = [dict(group=k, **{c: float(v) for c, v in r.items()}) for k, r in ea.iterrows()]
display(ea.round(1))


# %% 6. Figures for the report
cvp = cvt.copy()
cvp["label"] = cvp["model"] + " · " + cvp["variant"]
cvp = cvp.sort_values("ap")
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(cvp["label"], cvp["ap"], xerr=cvp["ap_sd"] / np.sqrt(15), color=["#27ae60" if (m, v) == FINAL else "#2c6fbb"
                                                                            for m, v in zip(cvp["model"], cvp["variant"])])
ax.axvline(y_tr.mean(), color="red", ls="--", label="random (= recovery rate)")
ax.set_xlabel("mean cross-validated average precision (5 folds x 3 repeats)")
ax.set_title("Model x feature variant, training bikes only (green = final model)")
ax.legend()
save("v2_16_cv_comparison")

fig, ax = plt.subplots(figsize=(6.5, 6))
cb = out["final_test"]["calibration"]
ax.plot([0, max(c["predicted"] for c in cb) * 1.1], [0, max(c["predicted"] for c in cb) * 1.1], "k--", label="perfect calibration")
ax.plot([c["predicted"] for c in cb], [c["observed"] for c in cb], "o-", color="#27ae60", label="calibrated model")
ax.set_xlabel("predicted chance of recovery")
ax.set_ylabel("observed share recovered")
ax.set_title("Calibration on the test bikes (5 equal-size groups)")
ax.legend()
save("v2_18_calibration")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (label, d) in zip(axes, pd_out.items()):
    ax.plot(d["x"], np.array(d["y"]) * 100, color="#2c6fbb", lw=2.5)
    ax.set_title(label)
    ax.set_ylabel("predicted chance (%)")
    if "Cost" in label or "Days" in label:
        ax.set_xscale("symlog")
save("v2_19_partial_dependence")


# %% 7. Save
bundle = {"model_name": f"{FINAL[0]} ({FINAL[1]} features)", "pipeline": final, "calibrated": cal,
          "threshold": None, "variant": FINAL[1], "variant_spec": VARIANTS[FINAL[1]], "derived": True,
          "cleaning": "v2", "make_map": make_map.to_dict("list"), "test_scores": out["final_test"],
          "trained_on": datetime.date.today().isoformat(), "sklearn_version": sklearn.__version__}
with open(os.path.join(API_DIR, "model_v2_final.pkl"), "wb") as f:
    pickle.dump(bundle, f)
def no_nan(o):
    """NaN is not valid JSON (browsers reject it): store it as null and say where it was."""
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [no_nan(v) for v in o]
    if isinstance(o, (float, np.floating)) and not np.isfinite(o):
        return None
    return o.item() if hasattr(o, "item") else o


with open(os.path.join(DATA_DIR, "improvement_v2.json"), "w", encoding="utf-8") as f:
    json.dump(no_nan(out), f, indent=1, allow_nan=False, default=str)
print(f"\nSaved data/improvement_v2.json and the candidate backend/model/model_v2_final.pkl  [{time.time() - T0:.0f}s]")
