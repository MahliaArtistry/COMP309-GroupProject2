# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
MORE IMPROVEMENT TESTS (step 7) - new information and smarter framing

The step-5 tests (gradient boosting, brand encoding, delay bands, neighbourhood counts) did not
clearly beat the Random Forest, so this round looks for NEW INFORMATION and a better framing:
    1. Open cases:      are recent thefts still "stolen" only because the case is not closed yet?
                        Test: train without 2025-2026.
    2. Bike model text: never used before. Leakage check first (like blank cost), then keyword flags.
    3. Location:        distance to downtown + theft density of the ~1 km square (learned in each fold).
    4. Ensemble:        average of Logistic Regression, Random Forest and Gradient Boosting.
    5. Time weighting:  recent years count more when training.
    7. Priority tiers:  high / medium / low follow-up priority from the final model, measured on ALL bikes.

Same rules as step 5: repeated grouped CV on the TRAINING bikes (5 folds x 3 repeats), the same
pre-set selection rule (best mean average precision, and the gain over the current model must be
clearly above zero), the test bikes used once at the end. Results that do not help are reported.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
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
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
SEED = 42
RNG = np.random.default_rng(SEED)
T0 = time.time()
out = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


# %% 0. Data (same rows and split as steps 4-6) + the raw columns the new features need
csv = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv") and "bicycle" in f.lower()][0]
raw = pd.read_csv(os.path.join(FOLDER, "data", csv), low_memory=False)
raw.columns = raw.columns.str.strip().str.upper()
raw = raw[raw["OCC_YEAR"] >= 2014].copy()
raw["STATUS"] = raw["STATUS"].astype(str).str.strip().str.upper()
victim = raw["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")
rows = raw[victim & (raw["STATUS"] != "UNKNOWN")].copy()
make_map = cv2.load_make_map(os.path.join(DATA_DIR, "v2_make_map.csv"))
X = bm.add_derived(cv2.clean_features_v2(rows, make_map))
y = (rows["STATUS"] == "RECOVERED").astype(int).to_numpy()
groups = rows["EVENT_UNIQUE_ID"].to_numpy()
test_ids = set(pd.read_csv(os.path.join(DATA_DIR, "test_event_ids.csv"))["EVENT_UNIQUE_ID"])
is_test = rows["EVENT_UNIQUE_ID"].isin(test_ids).to_numpy()

# ---- new feature: bike model text --------------------------------------------------------------
model_txt = rows["BIKE_MODEL"].astype("string").str.upper().str.strip()
model_blank = model_txt.isna() | model_txt.isin(["", "NAN", "UNKNOWN", "UNK", "UK", "N/A", "NONE", "?"])
KEYWORDS = {"MODEL_EBIKE": r"E-?BIKE|ELECTRIC|\bE ?BIKE\b|PEDELEC",
            "MODEL_CARBON": r"CARBON",
            "MODEL_KIDS": r"\bKID|JUNIOR|\bJR\b|YOUTH|CHILD|\bBOYS?\b|\bGIRLS?\b",
            "MODEL_ROAD": r"\bROAD|\bRACE|RACING|TRIATH|AERO",
            "MODEL_FIXIE": r"FIXIE|FIXED|SINGLE ?SPEED|\bTRACK\b",
            "MODEL_FOLDING": r"FOLD",
            "MODEL_CRUISER": r"CRUIS|BEACH"}
for name, pattern in KEYWORDS.items():
    X[name] = model_txt.fillna("").str.contains(pattern, regex=True).astype(float).to_numpy()
TEXT = list(KEYWORDS)

# ---- new feature: location ---------------------------------------------------------------------
lat = pd.to_numeric(rows["LAT_WGS84"], errors="coerce").where(lambda v: v.abs() > 1)
lon = pd.to_numeric(rows["LONG_WGS84"], errors="coerce").where(lambda v: v.abs() > 1)
R = 6371.0
dlat, dlon = np.radians(lat - 43.6532), np.radians(lon + 79.3832)      # Toronto City Hall
a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(43.6532)) * np.cos(np.radians(lat)) * np.sin(dlon / 2) ** 2
X["DIST_DOWNTOWN_KM"] = (2 * R * np.arcsin(np.sqrt(a))).to_numpy()
X["GRID_CELL"] = np.where(lat.notna(), (lat / 0.01).round().astype("Int64").astype(str) + "_" +
                          (lon / 0.01).round().astype("Int64").astype(str), np.nan)

X_tr, y_tr, g_tr = X[~is_test], y[~is_test], groups[~is_test]
X_te, y_te = X[is_test], y[is_test]
yr_tr = X_tr["OCC_YEAR"].to_numpy()
print(f"Train {len(y_tr):,} ({y_tr.sum()} recovered) | Test {len(y_te):,} ({y_te.sum()} recovered)")


# %% 1. Open-case check (descriptive): does recovery collapse in the most recent years?
yr = pd.DataFrame({"year": X["OCC_YEAR"].astype(int), "y": y}).groupby("year")["y"].agg(["size", "sum", "mean"])
yr_rows = [{"year": int(k), "bikes": int(r["size"]), "recovered": int(r["sum"]), "rate": float(r["mean"]),
            "lo": wilson(r["sum"], r["size"])[0], "hi": wilson(r["sum"], r["size"])[1]} for k, r in yr.iterrows()]
out["by_year"] = yr_rows
print("\nRecovery rate by year (with 95% Wilson interval):")
display(pd.DataFrame(yr_rows).round(4))


# %% 2. Bike model text: leakage check BEFORE using it
state = np.where(model_blank, "blank", "given")
lt = pd.DataFrame({"state": state, "y": y}).groupby("state")["y"].agg(["size", "sum", "mean"])
chi2, p_blank, _, _ = chi2_contingency(pd.crosstab(state, y))
out["model_text_check"] = {"blank": {"bikes": int(lt.loc["blank", "size"]), "rate": float(lt.loc["blank", "mean"])},
                           "given": {"bikes": int(lt.loc["given", "size"]), "rate": float(lt.loc["given", "mean"])},
                           "chi2_p": float(p_blank)}
kw = []
for name, pattern in KEYWORDS.items():
    m = X[name].to_numpy() == 1
    kw.append({"keyword": name.replace("MODEL_", "").title(), "bikes": int(m.sum()), "recovered": int(y[m].sum()),
               "rate": float(y[m].mean()) if m.sum() else 0.0})
out["keywords"] = kw
print(f"\nBike model text blank: {lt.loc['blank', 'mean'] * 100:.2f}% recovered of {int(lt.loc['blank', 'size']):,}; "
      f"given: {lt.loc['given', 'mean'] * 100:.2f}% of {int(lt.loc['given', 'size']):,} (chi-square p {p_blank:.3g})")
display(pd.DataFrame(kw))
print("DECISION: a 'model text blank' flag is NOT used (same risk as blank cost: details filled in after recovery).\n"
      "Only keyword flags from the text that IS there are tested.")


# %% 3-5. Candidates, repeated grouped CV on the training bikes
CAT = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "OCC_MONTH", "OCC_DOW"]
NUM = ["LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH", "OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_YEAR",
       "LOG_REPORT_DELAY", "MULTI_COLOUR", "HOUR_IS_DEFAULT"]
SPEC = {"Base": dict(onehot=CAT, numeric=NUM),
        "+ model text": dict(onehot=CAT, numeric=NUM + TEXT),
        "+ location": dict(onehot=CAT, numeric=NUM + ["DIST_DOWNTOWN_KM"], frequency=["GRID_CELL"]),
        "+ text + location": dict(onehot=CAT, numeric=NUM + TEXT + ["DIST_DOWNTOWN_KM"], frequency=["GRID_CELL"])}


def rf():
    return RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=50, n_jobs=-1, random_state=SEED)


def lr():
    return LogisticRegression(C=0.1, max_iter=4000)


def gb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=SEED)


def pipe(model_fn, spec):
    return Pipeline([("prep", bm.build_preprocessor_v2(**SPEC[spec])), ("model", model_fn())])


def ensemble(spec):
    return VotingClassifier([("lr", pipe(lr, spec)), ("rf", pipe(rf, spec)), ("gb", pipe(gb, spec))], voting="soft")


def time_weight(years):
    w = 0.9 ** (2026 - years)              # each year back counts 10% less
    return w / w.mean()


# (name, builder, fit mode)
CANDIDATES = [
    ("Random Forest · Base (current)", lambda: pipe(rf, "Base"), "plain"),
    ("Random Forest · + model text", lambda: pipe(rf, "+ model text"), "plain"),
    ("Random Forest · + location", lambda: pipe(rf, "+ location"), "plain"),
    ("Random Forest · + text + location", lambda: pipe(rf, "+ text + location"), "plain"),
    ("Random Forest · without 2025-26 in training", lambda: pipe(rf, "Base"), "drop_recent"),
    ("Random Forest · time-weighted", lambda: pipe(rf, "Base"), "weighted"),
    ("Logistic Regression · time-weighted", lambda: pipe(lr, "Base"), "weighted"),
    ("Gradient Boosting · + location", lambda: pipe(gb, "+ location"), "plain"),
    ("Ensemble (LR+RF+GB) · Base", lambda: ensemble("Base"), "plain"),
    ("Ensemble (LR+RF+GB) · + text + location", lambda: ensemble("+ text + location"), "plain"),
]


def fit(builder, mode, Xa, ya, years):
    m = builder()
    if mode == "drop_recent":
        keep = years <= 2024
        return m.fit(Xa[keep], ya[keep])
    if mode == "weighted":
        return m.fit(Xa, ya, model__sample_weight=time_weight(years))
    return m.fit(Xa, ya)


def top_share(yv, p, share=0.10):
    k = int(round(len(yv) * share))
    return yv[np.argsort(-p)[:k]].sum() / max(yv.sum(), 1)


splits = []
for r in range(3):
    splits += list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r).split(X_tr, y_tr, g_tr))
scores = {}
for name, builder, mode in CANDIDATES:
    rec = []
    for a, b in splits:
        m = fit(builder, mode, X_tr.iloc[a], y_tr[a], yr_tr[a])
        p = m.predict_proba(X_tr.iloc[b])[:, 1]
        rec.append((roc_auc_score(y_tr[b], p), average_precision_score(y_tr[b], p), top_share(y_tr[b], p)))
    scores[name] = np.array(rec)
    mu = scores[name].mean(axis=0)
    print(f"{name:46} ROC-AUC {mu[0]:.4f}  AP {mu[1]:.4f}  top-10% {mu[2] * 100:.1f}%   [{time.time() - T0:.0f}s]")

REF = CANDIDATES[0][0]
cv_rows = []
for name, s in scores.items():
    d = s[:, 1] - scores[REF][:, 1]
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if name != REF else 0.0
    cv_rows.append({"candidate": name, "roc_auc": float(s[:, 0].mean()), "ap": float(s[:, 1].mean()),
                    "ap_sd": float(s[:, 1].std(ddof=1)), "top10": float(s[:, 2].mean()),
                    "ap_diff": float(d.mean()), "ap_diff_lo": float(d.mean() - half), "ap_diff_hi": float(d.mean() + half),
                    "auc_diff": float((s[:, 0] - scores[REF][:, 0]).mean()), "wins": int((d > 0).sum()), "splits": len(d)})
cvt = pd.DataFrame(cv_rows).sort_values("ap", ascending=False)
display(cvt.round(4))
out["cv"] = cvt.to_dict("records")

top = cvt.iloc[0]
clear = top["candidate"] != REF and top["ap_diff_lo"] > 0
FINAL = top["candidate"] if clear else REF
out["selection"] = {"top": top["candidate"], "clear_gain": bool(clear), "final": FINAL}
print(f"\nTop: {top['candidate']} (AP gain {top['ap_diff']:+.4f}, 95% CI {top['ap_diff_lo']:+.4f} to {top['ap_diff_hi']:+.4f})")
print(f"FINAL: {FINAL}" + ("" if clear else "  (no clear gain -> keep the current model)"))
builder, mode = next((b, m) for n, b, m in CANDIDATES if n == FINAL)


# %% 6. Final model on the test bikes (used once)
final = fit(builder, mode, X_tr, y_tr, yr_tr)
p_te = final.predict_proba(X_te)[:, 1]
boots = [roc_auc_score(y_te[i], p_te[i]) for i in RNG.integers(0, len(y_te), size=(2000, len(y_te))) if y_te[i].sum() > 0]
out["final_test"] = {"candidate": FINAL, "roc_auc": float(roc_auc_score(y_te, p_te)), "lo": float(np.percentile(boots, 2.5)),
                     "hi": float(np.percentile(boots, 97.5)), "ap": float(average_precision_score(y_te, p_te)),
                     "top10": float(top_share(y_te, p_te))}
print(f"Final on the test bikes: ROC-AUC {out['final_test']['roc_auc']:.3f} "
      f"({out['final_test']['lo']:.3f}-{out['final_test']['hi']:.3f}), top-10% finds {out['final_test']['top10'] * 100:.0f}%")


# %% 7. Priority tiers, measured on ALL bikes (out-of-fold: every bike scored by a model that never saw it)
oof = np.zeros(len(y))
for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups):
    oof[b] = fit(builder, mode, X.iloc[a], y[a], X["OCC_YEAR"].to_numpy()[a]).predict_proba(X.iloc[b])[:, 1]
rank = pd.Series(oof).rank(ascending=False, method="first").to_numpy() / len(oof)
TIERS = [("High priority", 0.0, 0.10), ("Medium priority", 0.10, 0.30), ("Low priority", 0.30, 1.0)]
base = y.mean()
tiers = []
for name, lo_q, hi_q in TIERS:
    m = (rank > lo_q) & (rank <= hi_q)
    k, n = int(y[m].sum()), int(m.sum())
    lo, hi = wilson(k, n)
    tiers.append({"tier": name, "share": hi_q - lo_q, "reports": n, "recovered": k, "found_share": k / y.sum(),
                  "rate": k / n, "rate_lo": lo, "rate_hi": hi, "lift": (k / n) / base})
out["tiers"] = {"base_rate": float(base), "rows": tiers, "oof_roc_auc": float(roc_auc_score(y, oof))}
# score cut-offs for deployment: quantiles of the out-of-fold scores
out["tiers"]["cutoffs"] = {"high": float(np.quantile(oof, 0.90)), "medium": float(np.quantile(oof, 0.70))}
print("\nPriority tiers on all bikes (out-of-fold):")
display(pd.DataFrame(tiers).round(4))


# %% Figures
cv_plot = cvt.sort_values("ap")
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(cv_plot["candidate"], cv_plot["ap"], xerr=cv_plot["ap_sd"] / np.sqrt(15),
        color=["#27ae60" if c == FINAL else "#2c6fbb" for c in cv_plot["candidate"]])
ax.axvline(y_tr.mean(), color="red", ls="--", label="random")
ax.set_xlabel("mean cross-validated average precision")
ax.set_title("Improvement round 2 (green = final)")
ax.legend()
save("v2_21_improvement_round2")

td = pd.DataFrame(tiers)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(td["tier"], td["rate"] * 100, yerr=[(td["rate"] - td["rate_lo"]) * 100, (td["rate_hi"] - td["rate"]) * 100],
       color=["#27ae60", "#e67e22", "#7f8c8d"], capsize=6)
ax.axhline(base * 100, color="red", ls="--", label=f"average {base * 100:.2f}%")
for i, r in td.iterrows():
    ax.text(i, r["rate_hi"] * 100 + 0.05, f"{r['recovered']} of {r['reports']:,}\n({r['found_share'] * 100:.0f}% of recovered)", ha="center", fontsize=9)
ax.set_ylabel("% recovered (95% CI)")
ax.set_title("Follow-up priority tiers, all bikes (out-of-fold)")
ax.legend()
save("v2_22_priority_tiers")

with open(os.path.join(DATA_DIR, "improvement_v3.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"\nSaved data/improvement_v3.json, figures v2_21, v2_22  [{time.time() - T0:.0f}s]")
