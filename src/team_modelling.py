# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - shared data-modelling steps (the team's final version).

Used by Bicycle_Theft_Model_Building.py, Bicycle_Theft_Feature_and_Balancing_Tests.py
and api.py (the saved model calls clean_inputs(), so the API must be able to import this file).

Where each idea came from
    * Cleaning rules, report delay feature, SMOTE + rounding ............ Anthony
    * Train / validation / test split that keeps each theft event together,
      choosing the model on the validation set ........................... Reinaldo
    * Leakage exclusions (PRIMARY_OFFENCE, STATUS) ........................ whole team
    * Web-app export format (model_results.json, model.pkl) ............... Sahil
"""
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# ---------------------------------------------------------------------------------------------
# FEATURES
# Only information known when the theft is reported. Group decision (see README, "Assumptions"):
# REPORT_DELAY_DAYS (days between the theft and the report) is the strongest single signal.
# Reinaldo left report dates out to be extra careful; set USE_REPORT_DELAY = False to do the same.
# ---------------------------------------------------------------------------------------------
USE_REPORT_DELAY = True

NUMERIC = ["OCC_YEAR", "OCC_HOUR", "BIKE_SPEED", "LAT_WGS84", "LONG_WGS84"]
SKEWED = ["BIKE_COST"] + (["REPORT_DELAY_DAYS"] if USE_REPORT_DELAY else [])     # log-transformed
CATEGORICAL = ["PREMISES_TYPE", "BIKE_TYPE", "DIVISION", "OCC_MONTH", "OCC_DOW", "BIKE_COLOUR", "BIKE_MAKE"]
FEATURES = NUMERIC + SKEWED + CATEGORICAL

DROPPED = [
    ("PRIMARY_OFFENCE", "Target leakage - codes like 'PROPERTY - FOUND' are recorded when the bike is found"),
    ("STATUS", "The answer itself (RECOVERED is made from it); UNKNOWN rows are removed"),
    ("LOCATION_TYPE", "Same information as PREMISES_TYPE (Cramer's V = 1.0)"),
    ("REPORT_YEAR/MONTH/DAY/DOY/DOW/HOUR", "Repeat the theft-date columns"),
    ("OCC_DATE / REPORT_DATE", "Only used to calculate REPORT_DELAY_DAYS"),
    ("OCC_DAY / OCC_DOY", "Covered by OCC_MONTH"),
    ("HOOD_158/140, NEIGHBOURHOOD_158/140", "158 values; location covered by DIVISION + latitude/longitude"),
    ("BIKE_MODEL", "40% missing and 12,000+ free-text values"),
    ("OBJECTID / EVENT_UNIQUE_ID", "Identifiers - EVENT_UNIQUE_ID is only used to keep each theft together in the split"),
]

UNKNOWN_MAKES = {"UK", "UNKNOWN", "UNKNOWN MAKE", "NO NAME", "MISSING"}


def find_csv(folder):
    """The dataset CSV in the project's data/ folder."""
    data_dir = os.path.join(folder, "data")
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(".csv")] if os.path.isdir(data_dir) else []
    if not files:
        raise FileNotFoundError(f"No CSV file in {data_dir} - put the downloaded dataset in the \"data\" folder.")
    bike = [f for f in files if "bicycle" in f.lower() or "bike" in f.lower()]
    return os.path.join(data_dir, (bike or files)[0])


def clean_inputs(X):
    """
    Fix "hidden" missing and impossible values. Runs inside the saved model too, so the Flask API
    cleans what a user types in exactly the same way as the training data.
      $0 or negative cost, 0 or > 60 speeds, 0 coordinates, unknown makes -> missing
      text is stripped and upper-cased so "Trek" and "TREK " are the same make
    """
    X = X.copy()
    if "BIKE_COST" in X:
        X["BIKE_COST"] = pd.to_numeric(X["BIKE_COST"], errors="coerce")
        X.loc[X["BIKE_COST"] <= 0, "BIKE_COST"] = np.nan
    if "BIKE_SPEED" in X:
        X["BIKE_SPEED"] = pd.to_numeric(X["BIKE_SPEED"], errors="coerce")
        X.loc[(X["BIKE_SPEED"] <= 0) | (X["BIKE_SPEED"] > 60), "BIKE_SPEED"] = np.nan
    for c in ["LAT_WGS84", "LONG_WGS84"]:
        if c in X:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    if "LAT_WGS84" in X and "LONG_WGS84" in X:
        bad = ~(X["LAT_WGS84"].between(43.5, 44.0) & X["LONG_WGS84"].between(-79.7, -79.0))
        X.loc[bad, ["LAT_WGS84", "LONG_WGS84"]] = np.nan
    for c in X.columns:
        if c in CATEGORICAL:
            v = X[c].astype("string").str.strip().str.upper()
            v = v.mask(v.isin(["", "MISSING", "NAN", "NONE"]))
            if c == "BIKE_MAKE":
                v = v.mask(v.isin(UNKNOWN_MAKES))
            if c == "DIVISION":
                v = v.mask(v == "NSA")
            X[c] = v.astype(object).where(v.notna(), np.nan)
        elif c in NUMERIC + SKEWED:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def load_binary(csv_path):
    """Load the data, keep STOLEN / RECOVERED, add the target and REPORT_DELAY_DAYS."""
    raw = pd.read_csv(csv_path, low_memory=False)
    raw.columns = raw.columns.str.strip().str.upper()
    status = raw["STATUS"].astype(str).str.strip().str.upper()
    df = raw.loc[status.isin(["STOLEN", "RECOVERED"])].copy()
    df["RECOVERED"] = (status.loc[df.index] == "RECOVERED").astype(int)
    occ = pd.to_datetime(df["OCC_DATE"], format="mixed", errors="coerce")
    rep = pd.to_datetime(df["REPORT_DATE"], format="mixed", errors="coerce")
    df["REPORT_DELAY_DAYS"] = ((rep - occ).dt.total_seconds() / 86400).clip(lower=0)
    return raw, df


def event_split(df):
    """
    Reinaldo's split: 60% train / 20% validation / 20% test, done on THEFT EVENTS, not rows.
    18% of rows share an EVENT_UNIQUE_ID (several bikes stolen together). Keeping each event in one
    part stops the model being tested on a bike whose "twin" it trained on. Events are stratified by
    whether any bike in them was recovered, so every part keeps the ~1% recovered rate.
    """
    events = df.groupby("EVENT_UNIQUE_ID")["RECOVERED"].max()
    train_val, test_ids = train_test_split(events.index, test_size=0.20, random_state=RANDOM_STATE,
                                           stratify=events)
    train_ids, val_ids = train_test_split(train_val, test_size=0.25, random_state=RANDOM_STATE,
                                          stratify=events.loc[train_val])
    part = pd.Series("", index=df.index)
    for name, ids in [("train", train_ids), ("validation", val_ids), ("test", test_ids)]:
        part[df["EVENT_UNIQUE_ID"].isin(ids)] = name
    assert (part != "").all() and df.groupby("EVENT_UNIQUE_ID").apply(
        lambda g: part[g.index].nunique(), include_groups=False).max() == 1
    return part


def clean_training_rows(train, raw_columns):
    """Training data only: drop thefts before 2014 (late reports) and exact duplicate rows.
    The validation and test sets are left untouched, so every model is scored on the same bikes."""
    before = len(train)
    train = train[train["OCC_YEAR"] >= 2014]
    train = train.drop_duplicates(subset=[c for c in raw_columns if c != "OBJECTID"])
    return train, before - len(train)


def make_preprocessor(numeric=None, skewed=None, categorical=None):
    """
    numbers        : fill missing with the median -> scale (mean 0, std 1)
    skewed numbers : fill missing with the median -> log(1 + x) -> scale
    categories     : fill missing with "MISSING" -> one-hot encode (max 15 values per column, rare ones
                     grouped as "infrequent", values never seen in training are ignored)
    Output columns are always in this order: numbers, skewed numbers, then one-hot columns.
    """
    numeric = NUMERIC if numeric is None else numeric
    skewed = SKEWED if skewed is None else skewed
    categorical = CATEGORICAL if categorical is None else categorical
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), numeric))
    if skewed:
        parts.append(("skew", Pipeline([("impute", SimpleImputer(strategy="median")),
                                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                        ("scale", StandardScaler())]), skewed))
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                max_categories=15, sparse_output=False))]),
                      categorical))
    return ColumnTransformer(parts)


def smote_balance(X, y, n_numeric, random_state=RANDOM_STATE):
    """
    Balance the classes with SMOTE (new recovered examples made by blending real ones), then round the
    one-hot category columns back to 0/1. Without rounding a fake bike could be "30% Trek, 70% Giant",
    and tree models learn to spot the fake rows instead of real patterns.
    n_numeric = how many columns at the start are numbers (everything after them is one-hot).
    """
    from imblearn.over_sampling import SMOTE
    X_bal, y_bal = SMOTE(random_state=random_state).fit_resample(X, y)
    X_bal = np.asarray(X_bal, dtype=float).copy()
    X_bal[:, n_numeric:] = np.round(X_bal[:, n_numeric:])
    return X_bal, np.asarray(y_bal)


def top10_capture(y_true, score):
    """Share of all recovered bikes found if police check the 10% of thefts the model ranks highest."""
    y_true = np.asarray(y_true)
    k = int(np.ceil(0.10 * len(score)))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(y_true[top].sum() / max(y_true.sum(), 1))


FLAG_SHARE = 0.10   # the model says "likely recovered" for the 10% of thefts it ranks highest


def top_share_threshold(score, share=FLAG_SHARE):
    """
    The cut-off that flags the top `share` of thefts on the VALIDATION set. After SMOTE the default
    0.5 cut-off is arbitrary (a Random Forest would almost never say "recovered"), and a best-F1 cut-off
    flags almost nothing when only 1% of bikes are recovered. Flagging the 10% most promising thefts
    matches how police could use the tool: follow up on the cases with the best chance of recovery.
    """
    return float(np.quantile(np.asarray(score), 1 - share))


class ThresholdModel:
    """The saved model: the full pipeline (cleaning -> preprocessing -> classifier) plus its cut-off.
    predict_proba() gives the model score; predict() says 1 ("likely recovered") when score >= threshold."""

    def __init__(self, pipeline, threshold):
        self.pipeline, self.threshold = pipeline, float(threshold)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
