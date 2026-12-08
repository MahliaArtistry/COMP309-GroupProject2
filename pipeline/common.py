# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Toronto Bicycle Theft
QUESTION: "A victim has just reported a stolen bike. How likely is it to be recovered?"

CLEAN PIPELINE - shared settings and functions (every step script imports this file)

Design: leak removal from the src/ pipeline + Reinaldo's process discipline + the team's
location features and Folium maps + a data-warehouse layer (SQLite star schema).

Only the raw Toronto Police CSV in data/ is used. Nothing is simulated.
"""

from datetime import datetime
from pathlib import Path
import hashlib
import json
import platform
import re
import sqlite3

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")                       # charts are saved to files, no pop-up windows
import matplotlib.pyplot as plt             # noqa: E402
import sklearn                              # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin           # noqa: E402
from sklearn.compose import ColumnTransformer                       # noqa: E402
from sklearn.impute import SimpleImputer                            # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold            # noqa: E402
from sklearn.pipeline import Pipeline                               # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder  # noqa: E402

# =============================================================================
# PATHS
# =============================================================================
HERE = Path(__file__).resolve().parent                 # .../pipeline
PROJECT = HERE.parent
RAW_CSV = PROJECT / "data" / "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"

OUT = HERE / "outputs"
FIG = OUT / "figures"          # charts (PNG)
MAPS = OUT / "maps"            # Folium maps (HTML, open in a browser)
TAB = OUT / "tables"           # result tables (CSV) + key findings (TXT)
DATA = OUT / "data"            # cleaned data, split, frozen choices, predictions
WH_DIR = OUT / "warehouse"     # SQLite data warehouse
MODEL_DIR = OUT / "model"      # final model (pickle) + fingerprint
WAREHOUSE = WH_DIR / "bike_theft.db"
RUN_LOG = OUT / "run_log.json"
FROZEN = DATA / "frozen_selection.json"     # written by step 6 BEFORE the test set is used
for _d in (FIG, MAPS, TAB, DATA, WH_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FIXED SETTINGS
# =============================================================================
SEED = 42
FIRST_YEAR = 2014                              # the open data is complete from 2014
VICTIM_OFFENCE = r"^(?:THEFT|B&E|ROBBERY)"     # offences where a victim LOST a bike
FOUND_OFFENCE = r"FOUND|POSSESSION"            # the police already HAD the bike
COST_CAP = 15000                               # costs above this are typing errors -> capped
MAX_GEARS = 30                                 # BIKE_SPEED above this is km/h, not gears
MIN_CATEGORY = 30                              # rarer categories -> one "infrequent" column
CV_FOLDS, CV_REPEATS = 5, 3
TEST_FOLDS = 5                                 # 1 of 5 grouped folds = 20% test set
TORONTO_BOX = {"lat": (43.55, 43.90), "lon": (-79.65, -79.10)}
DOWNTOWN = (43.6525, -79.3795)                 # Yonge & Queen
FUTURE_FROM = 2023                             # forward-in-time test: train <= 2022, test 2023+
DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"

# How the final model is chosen (frozen by step 6 before step 7 may run):
#   rank models by mean cross-validated ROC-AUC (5 folds x 3 repeats, training bikes only);
#   a simpler model wins if it is within ONE standard error of the best.
SIMPLICITY_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]

UNKNOWN_WORDS = {"", "NAN", "NONE", "UK", "UNK", "UNKNOWN", "UNKNOWN MAKE", "UNKNOWN BRAND",
                 "NO", "N A", "NA", "NOT KNOWN", "ZZZ", "?", "NSA"}

# =============================================================================
# CHART STYLE (one look for every figure)
# =============================================================================
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK_2 = "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#cfcfcf", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 10, "legend.frameon": False,
    "lines.linewidth": 2})


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close()
    print(f"  chart saved: outputs/figures/{name}.png")


def save_table(df, name, index=True):
    df.to_csv(TAB / f"{name}.csv", index=index)
    print(f"  table saved: outputs/tables/{name}.csv")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def write_findings(step, findings):
    section(f"KEY FINDINGS - STEP {step}")
    text = "\n".join(f"{i}. {f}" for i, f in enumerate(findings, 1))
    print(text)
    (TAB / f"{step}_key_findings.txt").write_text(text, encoding="utf-8")


# =============================================================================
# REPRODUCIBILITY: fingerprints and the run log (Reinaldo's discipline)
# =============================================================================
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log_run(step, **facts):
    """Append one entry per step run: when, which data (fingerprint), versions, seed, key counts."""
    log = load_json(RUN_LOG) if RUN_LOG.exists() else []
    log.append({"step": step, "finished": datetime.now().isoformat(timespec="seconds"),
                "dataset_sha256": sha256(RAW_CSV), "python": platform.python_version(),
                "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                "seed": SEED, **facts})
    save_json(log, RUN_LOG)


# =============================================================================
# LOADING
# =============================================================================
def load_raw():
    return pd.read_csv(RAW_CSV, low_memory=False)


def record_type(offence):
    """theft report     - a victim reported a stolen bike (THEFT..., B&E..., ROBBERY...)
       found / seized   - the police already HAD the bike (PROPERTY - FOUND, POSSESSION...)
       police-initiated - any other offence (arrests, probation orders, mischief...)"""
    off = offence.astype(str).str.upper().str.strip()
    return np.select([off.str.contains(VICTIM_OFFENCE, regex=True), off.str.contains(FOUND_OFFENCE, regex=True)],
                     ["theft report", "found / seized"], "police-initiated")


def warehouse():
    return sqlite3.connect(WAREHOUSE)


def load_model_dataset():
    """The modelling rows, read from the warehouse view (step 3), with the train/test split (step 4)."""
    with warehouse() as con:
        df = pd.read_sql("SELECT * FROM vw_model_dataset ORDER BY theft_id", con)
    split = DATA / "split.csv"
    if split.exists():
        s = pd.read_csv(split)
        df = df.merge(s[["theft_id", "SPLIT"]], on="theft_id", how="left", validate="one_to_one")
    return df


# =============================================================================
# COLUMN CLEANING (used for training AND for any new report sent to an API)
# =============================================================================
def tidy_text(s):
    """Upper case, letters/digits/spaces only, single spaces; 'unknown' words -> NaN."""
    s = s.astype("string").fillna("").str.upper()
    s = s.str.replace(r"[^A-Z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    s = s.mask(s.isin(UNKNOWN_WORDS))
    return s.astype(object).where(s.notna(), np.nan)


MAKE_MANUAL = {"OT": "OTHER", "OTH": "OTHER", "OTHE": "OTHER", "RM": "ROCKY MOUNTAIN",
               "DB": "DIAMONDBACK", "FJ": "FUJI", "GF": "GARY FISHER",
               # clear typos found by a similarity scan (step 2). Look-alike but DIFFERENT brands are
               # deliberately NOT merged: MINELLI / CINELLI, EVO / ENVO, DEVINCI / DAVINCI, ZOOM / ZOOMO.
               "DAYMARK": "DAYMAK", "BTWI": "BTWIN", "DAHO": "DAHON"}


def build_make_map(raw_make, min_count=20):
    """Raw BIKE_MAKE spelling -> one clean brand, from SPELLINGS only (never the outcome).
      manual abbreviation       -> MAKE_MANUAL
      full brand name           -> itself (3+ letters, >= min_count bikes, not the start of a longer brand)
      2-4 letter unique prefix  -> that brand (GI -> GIANT, CANN -> CANNONDALE)
      only spaces differ        -> the more common spelling (DIAMOND BACK -> DIAMONDBACK)
      ambiguous / rare          -> kept as written (rare names are grouped later by the encoder)"""
    tidy = tidy_text(raw_make)
    counts = tidy.value_counts()
    frequent = [v for v, n in counts.items() if len(v) >= 3 and n >= min_count and v not in MAKE_MANUAL]
    full = [v for v in frequent if not any(o != v and o.startswith(v) for o in frequent)]
    # spelling without spaces -> the most common way it is written
    nospace = {}
    for v, n in counts.items():
        k = v.replace(" ", "")
        if k not in nospace or n > counts[nospace[k]]:
            nospace[k] = v
    rows = []
    for value, n in counts.items():
        matches = [f for f in full if f.startswith(value)] if 2 <= len(value) <= 4 else []
        same = nospace[value.replace(" ", "")]
        if value in MAKE_MANUAL:
            clean, rule = MAKE_MANUAL[value], "manual abbreviation / typo"
        elif same != value:
            clean, rule = same, "only spaces differ"
        elif value in full:
            clean, rule = value, "full brand name"
        elif len(matches) == 1:
            clean, rule = matches[0], "unique prefix"
        elif len(matches) > 1:
            clean, rule = value, "ambiguous prefix (kept)"
        else:
            clean, rule = value, "kept as written"
        rows.append({"raw": value, "clean": clean, "rule": rule, "bikes": int(n)})
    return pd.DataFrame(rows)


COLOUR_NAMES = {"BLK": "BLACK", "GRY": "GREY", "BLU": "BLUE", "WHI": "WHITE", "RED": "RED",
                "SIL": "SILVER", "ONG": "ORANGE", "GRN": "GREEN", "PLE": "PURPLE", "YEL": "YELLOW",
                "TRQ": "TURQUOISE", "BRN": "BROWN", "MRN": "MAROON", "PNK": "PINK", "BGE": "BEIGE",
                "GLD": "GOLD", "CRM": "CREAM", "BRZ": "BRONZE", "CPR": "COPPER", "TAN": "TAN",
                "MUL": "MULTI", "OTH": "OTHER", "DBL": "BLUE", "LBL": "BLUE"}


def _obj(s):
    return s.astype(object).where(s.notna(), np.nan)


def clean_features(raw, make_map):
    """Raw police columns (or one new report) -> every candidate feature.
    Every feature is a fact known WHEN THE THEFT IS REPORTED."""
    d = pd.DataFrame(index=raw.index)

    # --- the bike
    lookup = dict(zip(make_map["raw"], make_map["clean"]))
    d["BIKE_MAKE"] = _obj(tidy_text(raw["BIKE_MAKE"]).map(lambda v: lookup.get(v, v) if isinstance(v, str) else np.nan))
    d["BIKE_TYPE"] = tidy_text(raw["BIKE_TYPE"])
    code = raw["BIKE_COLOUR"].astype("string").fillna("").str.upper().str.replace(r"[^A-Z]", "", regex=True)
    first, second = code.str[:3], code.str[3:6]
    d["BIKE_COLOUR"] = _obj(first.map(lambda c: COLOUR_NAMES.get(c, c) if c and c != "UNK" else np.nan))
    d["MULTI_COLOUR"] = second.isin(list(COLOUR_NAMES)).astype(int)
    cost = pd.to_numeric(raw["BIKE_COST"], errors="coerce")
    d["LOG_BIKE_COST"] = np.log1p(cost.where(cost > 0).clip(upper=COST_CAP))     # $0 / blank -> missing
    speed = pd.to_numeric(raw["BIKE_SPEED"], errors="coerce")
    d["BIKE_GEARS"] = speed.where((speed >= 0) & (speed <= MAX_GEARS))
    d["SPEED_IS_KMH"] = (speed > MAX_GEARS).astype(int)                         # e-bikes / scooters

    # --- when
    d["OCC_MONTH"] = _obj(raw["OCC_MONTH"].astype("string").str.strip().str.title())
    d["OCC_DOW"] = _obj(raw["OCC_DOW"].astype("string").str.strip().str.title())
    hour = pd.to_numeric(raw["OCC_HOUR"], errors="coerce")
    d["HOUR_SIN"], d["HOUR_COS"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    d["OCC_YEAR"] = pd.to_numeric(raw["OCC_YEAR"], errors="coerce")

    # --- where
    d["PREMISES_TYPE"] = tidy_text(raw["PREMISES_TYPE"])
    d["LOCATION_TYPE"] = tidy_text(raw["LOCATION_TYPE"])
    d["DIVISION"] = tidy_text(raw["DIVISION"])
    hood = raw["NEIGHBOURHOOD_158"].astype("string").str.strip()
    d["NEIGHBOURHOOD"] = _obj(hood.mask(hood.str.upper().str.startswith("NSA")))
    lat = pd.to_numeric(raw["LAT_WGS84"], errors="coerce")
    lon = pd.to_numeric(raw["LONG_WGS84"], errors="coerce")
    ok = lat.between(*TORONTO_BOX["lat"]) & lon.between(*TORONTO_BOX["lon"])    # 0,0 and strays -> missing
    d["LATITUDE"], d["LONGITUDE"] = lat.where(ok), lon.where(ok)
    km_lat, km_lon = 111.0, 111.0 * np.cos(np.radians(DOWNTOWN[0]))
    d["KM_FROM_DOWNTOWN"] = np.hypot((d["LATITUDE"] - DOWNTOWN[0]) * km_lat, (d["LONGITUDE"] - DOWNTOWN[1]) * km_lon)

    # --- the report (a new report from a user may give the delay in days directly)
    if "REPORT_DELAY_DAYS" in raw:
        delay = pd.to_numeric(raw["REPORT_DELAY_DAYS"], errors="coerce")
    else:
        occ = pd.to_datetime(raw["OCC_DATE"], format=DATE_FORMAT, errors="coerce")
        rep = pd.to_datetime(raw["REPORT_DATE"], format=DATE_FORMAT, errors="coerce")
        delay = (rep - occ).dt.days
    d["LOG_REPORT_DELAY"] = np.log1p(delay.clip(lower=0))
    return d


# Fields a user can give for a new report (police column names). Missing fields are allowed.
INPUT_FIELDS = ["BIKE_MAKE", "BIKE_TYPE", "BIKE_COLOUR", "BIKE_COST", "BIKE_SPEED", "OCC_YEAR", "OCC_MONTH", "OCC_DOW",
                "OCC_HOUR", "REPORT_DELAY_DAYS", "PREMISES_TYPE", "LOCATION_TYPE", "DIVISION", "NEIGHBOURHOOD_158",
                "LAT_WGS84", "LONG_WGS84"]


def report_to_frame(report):
    """One report (dict) -> a one-row raw frame with every input field (missing -> NaN)."""
    unknown = set(report) - set(INPUT_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {sorted(unknown)}; allowed: {INPUT_FIELDS}")
    return pd.DataFrame([{f: report.get(f, np.nan) for f in INPUT_FIELDS}])


# =============================================================================
# FEATURE GROUPS
#   cat = one-hot encoded       num = median-filled + standardised
#   te  = target-encoded (many-valued categories). TargetEncoder is fitted INSIDE the pipeline
#         and cross-fits on the training fold, so a bike never sees its own answer.
# =============================================================================
#   freq = frequency-encoded: a neighbourhood -> log(1 + thefts there in the TRAINING fold).
#          Uses only counts of thefts, never whether a bike was recovered.
GROUPS = {
    "bike":   {"cat": ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR"], "te": [], "freq": [],
               "num": ["LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH", "MULTI_COLOUR"]},
    "time":   {"cat": ["OCC_MONTH", "OCC_DOW"], "te": [], "freq": [], "num": ["HOUR_SIN", "HOUR_COS"]},
    "year":   {"cat": [], "te": [], "freq": [], "num": ["OCC_YEAR"]},
    "report": {"cat": [], "te": [], "freq": [], "num": ["LOG_REPORT_DELAY"]},
    # compact location (~9 model columns), chosen for having enough recovered bikes per value:
    #   theft density of the neighbourhood, distance from downtown, premises type (7 values)
    "area":   {"cat": ["PREMISES_TYPE"], "te": [], "freq": ["NEIGHBOURHOOD"], "num": ["KM_FROM_DOWNTOWN"]},
    # detailed location: the thin, many-valued place columns (~45 model columns)
    "place":  {"cat": ["LOCATION_TYPE", "DIVISION"], "te": ["NEIGHBOURHOOD"], "freq": [],
               "num": ["LATITUDE", "LONGITUDE"]},
}
ALL_GROUPS = list(GROUPS)
CORE_GROUPS = [g for g in ALL_GROUPS if g != "place"]   # detailed place is tested as an add-on
KINDS = ("cat", "te", "freq", "num")


def columns_for(groups):
    return {k: [c for g in groups for c in GROUPS[g][k]] for k in KINDS}


def all_columns(cols):
    """Every raw column the pipeline needs, each once (NEIGHBOURHOOD can feed two encoders)."""
    return list(dict.fromkeys(cols["cat"] + cols["te"] + cols.get("freq", []) + cols["num"]))


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Category -> log(1 + how many TRAINING rows have it). Unseen or missing -> 0.
    Learns only counts (never the target), inside the pipeline, so each CV fold counts its own rows."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.counts_ = [X.iloc[:, j].value_counts() for j in range(X.shape[1])]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([np.log1p(X.iloc[:, j].map(cnt).astype(float).fillna(0.0))
                                for j, cnt in enumerate(self.counts_)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{f}_THEFT_DENSITY" for f in (input_features if input_features is not None else [])], dtype=object)


def make_preprocessor(cols):
    """Learned from the training fold only (it lives inside the pipeline):
      categories      : missing -> 'MISSING', one-hot (rare -> 'infrequent', unseen -> ignored)
      neighbourhood   : missing -> 'MISSING', smoothed target encoding (cross-fitted)
      numbers         : missing -> median, standardised (mean 0, sd 1)"""
    parts = []
    if cols["cat"]:
        parts.append(("cat", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY,
                                     sparse_output=False))]), cols["cat"]))
    if cols["te"]:
        parts.append(("te", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("target", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=SEED))]), cols["te"]))
    if cols.get("freq"):
        parts.append(("freq", Pipeline([("count", FrequencyEncoder()), ("scale", StandardScaler())]), cols["freq"]))
    if cols["num"]:
        parts.append(("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), cols["num"]))
    return ColumnTransformer(parts)


def sampler_for(strategy):
    """Imbalance strategy name (frozen in step 6) -> (resampler or None, class_weight or None)."""
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    return {"nothing": (None, None), "class weights": (None, "balanced"),
            "random under-sampling": (RandomUnderSampler(random_state=SEED), None),
            "random over-sampling": (RandomOverSampler(random_state=SEED), None),
            "SMOTE": (SMOTE(random_state=SEED), None)}[strategy]


def make_model(name, params, class_weight):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    base = {"Logistic Regression": LogisticRegression(max_iter=5000),
            "Decision Tree": DecisionTreeClassifier(random_state=SEED),
            "Random Forest": RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=SEED)}[name]
    return base.set_params(class_weight=class_weight, **params)


def build_pipeline(model, cols, sampler=None):
    """preprocessing -> (resampling, training only) -> model, as one object."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    steps = [("prep", make_preprocessor(cols))] + ([("sample", sampler)] if sampler is not None else [])
    return ImbPipeline(steps + [("model", model)])


def frozen_pipeline(frozen, feature_set, model_name):
    """Rebuild exactly the pipeline that step 6 froze."""
    sampler, weight = sampler_for(frozen["imbalance_strategy"])
    fs = frozen["feature_sets"][feature_set]
    cols = {k: fs.get(k, []) for k in KINDS}
    return build_pipeline(make_model(model_name, frozen["tuned_settings"][f"{feature_set} | {model_name}"], weight),
                          cols, sampler), cols


# =============================================================================
# SPLITTING AND SCORING
# =============================================================================
def grouped_folds(y, groups, seed=SEED, n_splits=CV_FOLDS):
    """Stratified folds that keep every bike of one police report in the SAME fold."""
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups))


def repeated_grouped_folds(y, groups):
    return [f for r in range(CV_REPEATS) for f in grouped_folds(y, groups, seed=SEED + r)]


def forward_folds(years, splits=((2017, 2019), (2019, 2021), (2021, 2026))):
    """Time-ordered folds: learn from thefts up to year A, predict the years after A up to B."""
    years = np.asarray(years)
    return [(np.where(years <= a)[0], np.where((years > a) & (years <= b))[0]) for a, b in splits]


def cv_scores(pipeline, X, y, folds):
    """Fit a fresh copy on each training fold, score its validation fold.
    Returns per-fold average precision, per-fold ROC-AUC, and out-of-fold predictions."""
    from sklearn.base import clone
    y = np.asarray(y)
    ap, auc, oof = [], [], np.full(len(y), np.nan)
    for tr, va in folds:
        p = clone(pipeline).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        ap.append(average_precision_score(y[va], p))
        auc.append(roc_auc_score(y[va], p))
    return np.array(ap), np.array(auc), oof


def top_share(y, p, share=0.10):
    """Share of ALL recovered bikes found in the top `share` of scores."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(round(len(p) * share)))
    return y[np.argsort(-p, kind="stable")[:k]].sum() / max(1, y.sum())


def bootstrap_ci(y, p, metric=roc_auc_score, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = [metric(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if 0 < y[i].sum() < len(i)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    mid, half = (p + z ** 2 / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def rate_table(df, col, target="RECOVERED", min_bikes=1):
    t = df.groupby(col, observed=True)[target].agg(bikes="size", recovered="sum")
    t = t[t["bikes"] >= min_bikes]
    t["rate_%"] = t["recovered"] / t["bikes"] * 100
    ci = [wilson(k, n) for k, n in zip(t["recovered"], t["bikes"])]
    t["low_%"], t["high_%"] = [c_[0] * 100 for c_ in ci], [c_[1] * 100 for c_ in ci]
    return t.round(3)


def short(s, n=28):
    s = re.sub(r"\s*\(\d+\)$", "", str(s))
    return s if len(s) <= n else s[: n - 1] + "…"


def brier(y, p):
    return brier_score_loss(y, p)
