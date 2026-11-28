# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
SHARED FEATURE CODE (used by the modelling script, the model-building script AND the Flask API)

WHY A SEPARATE FILE?
    The model must clean a new bike from the web form EXACTLY the same way it
    cleaned the training data. Keeping the cleaning steps in one file means the
    training scripts and the API import the same functions, so they can never
    drift apart. (pickle also needs these functions to be importable when the
    saved model is loaded inside the API.)

WHAT IS IN HERE
    clean_features(raw)      -> turns raw police columns (or web-form values) into model features
    build_preprocessor(...)  -> scikit-learn ColumnTransformer: fill missing values,
                                one-hot encode categories, standardise numbers
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# The features the model can use.
# Every one of them is something a member of the public or a police officer
# KNOWS when a bike is reported stolen - nothing that is only known afterwards.
# ---------------------------------------------------------------------------
CATEGORICAL = ["PREMISES_TYPE",       # Outside, Apartment, House, ...
               "LOCATION_TYPE",       # detailed place (street, parking lot, ...)
               "NEIGHBOURHOOD_158",   # Toronto neighbourhood
               "BIKE_TYPE",           # MT, RG, EL, ...
               "BIKE_MAKE",           # brand
               "BIKE_COLOUR",         # colour code
               "OCC_MONTH",           # month of the theft
               "OCC_DOW"]             # day of the week of the theft

NUMERIC = ["LOG_BIKE_COST",           # log(1 + cost) - cost is very skewed
           "BIKE_GEARS",              # number of gears (km/h values removed)
           "SPEED_IS_KMH",            # 1 = BIKE_SPEED was a top speed, not gears (e-bikes)
           "OCC_HOUR",                # hour of the theft (0-23)
           "HOUR_SIN", "HOUR_COS",    # hour as a circle, so 23:00 is close to 00:00
           "OCC_YEAR",                # year of the theft
           "LOG_REPORT_DELAY"]        # log(1 + days between theft and report)

ALL_FEATURES = CATEGORICAL + NUMERIC

# Text values that really mean "we don't know"
UNKNOWN_WORDS = {"", "NAN", "NONE", "UNKNOWN", "UNKNOWN MAKE", "UNK", "UK", "?", "NSA", "NO", "N/A"}

# Some cost values are typing mistakes (e.g. $1,000,000). Anything above this is capped.
COST_CAP = 15000
# BIKE_SPEED above this is a speed in km/h, not a number of gears
MAX_GEARS = 30

DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"   # e.g. 1/1/2014 5:00:00 AM


def _clean_text(s):
    """Upper-case, trim spaces, and turn 'unknown' words into a real missing value (NaN)."""
    s = s.astype("string").str.strip().str.upper()
    s = s.mask(s.isin(UNKNOWN_WORDS)).astype(object)
    return s.where(s.notna(), np.nan)        # scikit-learn needs np.nan, not pandas' pd.NA


def clean_features(raw):
    """Turn raw police columns (or web-form values) into the model feature table.

    Works for the whole CSV and for a single bike sent to the API.
    Only uses columns that are known at the time of the report.
    """
    d = pd.DataFrame(index=raw.index)

    # --- categories: tidy the text, unknown -> NaN (filled later by the imputer)
    for col in CATEGORICAL:
        d[col] = _clean_text(raw[col]) if col in raw else np.nan
    d["OCC_MONTH"] = d["OCC_MONTH"].str.title()
    d["OCC_DOW"] = d["OCC_DOW"].str.title()

    # --- bike cost: $0 and negative = unknown, very large = capped, then log
    cost = pd.to_numeric(raw.get("BIKE_COST"), errors="coerce")
    cost = cost.where(cost > 0).clip(upper=COST_CAP)
    d["LOG_BIKE_COST"] = np.log1p(cost)

    # --- BIKE_SPEED mixes gears and km/h -> split into two clean features
    speed = pd.to_numeric(raw.get("BIKE_SPEED"), errors="coerce")
    d["SPEED_IS_KMH"] = (speed > MAX_GEARS).astype(int)
    d["BIKE_GEARS"] = speed.where((speed >= 0) & (speed <= MAX_GEARS))

    # --- time of the theft
    hour = pd.to_numeric(raw.get("OCC_HOUR"), errors="coerce")
    d["OCC_HOUR"] = hour
    d["HOUR_SIN"] = np.sin(2 * np.pi * hour / 24)
    d["HOUR_COS"] = np.cos(2 * np.pi * hour / 24)
    d["OCC_YEAR"] = pd.to_numeric(raw.get("OCC_YEAR"), errors="coerce")

    # --- report delay: days between the theft and the report to police
    if "REPORT_DELAY_DAYS" in raw:                       # the API can send it directly
        delay = pd.to_numeric(raw["REPORT_DELAY_DAYS"], errors="coerce")
    elif "OCC_DATE" in raw and "REPORT_DATE" in raw:     # the CSV has both dates
        occ = pd.to_datetime(raw["OCC_DATE"], format=DATE_FORMAT, errors="coerce")
        rep = pd.to_datetime(raw["REPORT_DATE"], format=DATE_FORMAT, errors="coerce")
        delay = (rep - occ).dt.days
    else:
        delay = pd.Series(np.nan, index=raw.index)
    d["LOG_REPORT_DELAY"] = np.log1p(delay.clip(lower=0))

    return d[ALL_FEATURES]


def build_preprocessor(categorical=CATEGORICAL, numeric=NUMERIC, min_frequency=30):
    """scikit-learn steps that turn the clean feature table into numbers for the model.

    categories -> fill missing with 'MISSING', one-hot encode; categories seen fewer than
                  `min_frequency` times are grouped into one 'infrequent' column, and a
                  category never seen in training is ignored (safe for new API input)
    numbers    -> fill missing with the median, then standardise (mean 0, std 1)
    """
    cat_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    num_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("cat", cat_steps, list(categorical)),
                              ("num", num_steps, list(numeric))])
