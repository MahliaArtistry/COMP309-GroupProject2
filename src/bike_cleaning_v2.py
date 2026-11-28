# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CLEANING VERSION 2 - shared functions (used by Bicycle_Theft_Cleaning_v2.py,
and later by the v2 model scripts and the Flask API)

WHAT IS NEW COMPARED WITH bike_features.py (version 1 stays unchanged)
    BIKE_MAKE   -> the police data mixes short codes, cut-off words and full names
                   for the SAME brand (GI / GIAN / GIANT, OT / OTHE / OTHER ...).
                   We merge them into one clean brand name per bike.
    BIKE_COLOUR -> codes such as BLK, BLKRED, DBL. We keep the MAIN colour as a
                   readable name and add MULTI_COLOUR (1 = the bike has two colours).
    OCC_HOUR    -> far more thefts are recorded at exactly 00:00 and 12:00 than at
                   the hours around them: these are often "time not known" defaults.
                   We add HOUR_IS_DEFAULT (1 = hour is 0 or 12) so the model can
                   tell an uncertain time from a real one.

RULES (so the cleaning cannot leak the answer)
    * Every rule is based on how a value is WRITTEN, never on whether the bike
      was recovered.
    * The brand map is built from spellings only and saved to a CSV file, so the
      exact same map is used for training, testing and the web app.
"""

import re
import numpy as np
import pandas as pd

import bike_features as bf

# ---------------------------------------------------------------------------
# BIKE_MAKE
# ---------------------------------------------------------------------------
# Spellings that mean "we don't know the brand" -> real missing value
MAKE_UNKNOWN = {"", "NAN", "NONE", "UK", "UNK", "UNKNOWN", "UNKNOWN MAKE", "NO", "ZZZ",
                "N A", "NA", "NOT KNOWN", "UNKNOWN BRAND"}

# Abbreviations that are NOT the start of the brand name, so the automatic
# "unique prefix" rule below cannot find them. Kept short and well known.
MAKE_MANUAL = {
    "OT": "OTHER", "OTH": "OTHER", "OTHE": "OTHER",
    "RM": "ROCKY MOUNTAIN",
    "DB": "DIAMONDBACK",
    "FJ": "FUJI",
    "GF": "GARY FISHER",
    "MARIN OR MARINO": "MARIN", "MARI": "MARIN",
}

# Codes we deliberately do NOT merge, because they could be two different brands
# (found when reviewing the automatic merges by hand).
MAKE_NO_GUESS = {"MA": "MARIN / MASI"}

MIN_BRAND_COUNT = 20      # a full brand name must appear at least this often to be a target


def tidy_make(s):
    """Upper case, keep letters/digits/spaces only (e.g. 'KONA\\' -> 'KONA'), single spaces."""
    s = s.astype("string").fillna("").str.upper()
    s = s.str.replace(r"[^A-Z0-9 ]", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def build_make_map(raw_make, min_count=MIN_BRAND_COUNT):
    """Return a table: raw spelling -> clean brand, the rule used, and how many rows.

    Rules, in order:
      1. unknown word          -> missing (NaN)
      2. manual abbreviation   -> MAKE_MANUAL
      3. full brand name       -> itself: 3+ letters, seen at least min_count times, and NOT
                                  just the start of a longer frequent name
                                  (TREK and CCM are brands; GIAN is only the start of GIANT)
      4. unique prefix         -> a 2-4 letter code that is the start of exactly ONE full
                                  brand name (GI -> GIANT, TR -> TREK, CANN -> CANNONDALE)
      5. ambiguous prefix      -> kept as it is (SC could be SCHWINN or SCOTT - we do not guess)
      6. anything else         -> kept as it is (rare names are grouped later by the encoder)
    """
    tidy = tidy_make(raw_make)
    counts = tidy.value_counts()
    frequent = [v for v, n in counts.items()
                if len(v) >= 3 and n >= min_count and v not in MAKE_UNKNOWN
                and v not in MAKE_MANUAL]
    # a cut-off word (GIAN, SUPE, NORC) is the start of a longer frequent name -> not a brand
    full_names = [v for v in frequent
                  if not any(o != v and o.startswith(v) for o in frequent)]
    rows = []
    for value, n in counts.items():
        if value in MAKE_UNKNOWN:
            clean, rule = np.nan, "unknown word"
        elif value in MAKE_MANUAL:
            clean, rule = MAKE_MANUAL[value], "manual abbreviation"
        elif value in MAKE_NO_GUESS:
            clean, rule = value, "ambiguous prefix (" + MAKE_NO_GUESS[value] + ")"
        elif value in full_names:
            clean, rule = value, "full brand name"
        elif 2 <= len(value) <= 4:
            matches = [f for f in full_names if f.startswith(value)]
            if len(matches) == 1:
                clean, rule = matches[0], "unique prefix"
            elif len(matches) > 1:
                clean, rule = value, "ambiguous prefix (" + " / ".join(sorted(matches)[:3]) + ")"
            else:
                clean, rule = value, "kept (no match)"
        else:
            clean, rule = value, "kept (rare name)"
        rows.append({"raw": value, "clean": clean, "rule": rule, "rows": int(n)})
    return pd.DataFrame(rows)


def apply_make_map(raw_make, make_map):
    """Clean a BIKE_MAKE column with a saved map; spellings not in the map are kept tidy."""
    tidy = tidy_make(raw_make)
    lookup = dict(zip(make_map["raw"], make_map["clean"]))
    out = tidy.map(lambda v: lookup.get(v, np.nan if v in MAKE_UNKNOWN else v))
    return out.astype(object).where(out.notna(), np.nan)


def load_make_map(path):
    """Read the saved map (empty 'clean' cells are real missing values)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


# ---------------------------------------------------------------------------
# BIKE_COLOUR
# ---------------------------------------------------------------------------
# 3-letter police colour codes -> readable names.
# DGR and LGR are NOT mapped: they could mean dark/light GREEN or dark/light GREY,
# and we do not guess - they stay as their own category.
COLOUR_NAMES = {
    "BLK": "BLACK", "GRY": "GREY", "BLU": "BLUE", "WHI": "WHITE", "RED": "RED",
    "SIL": "SILVER", "ONG": "ORANGE", "GRN": "GREEN", "PLE": "PURPLE", "YEL": "YELLOW",
    "TRQ": "TURQUOISE", "BRN": "BROWN", "MRN": "MAROON", "PNK": "PINK", "BGE": "BEIGE",
    "GLD": "GOLD", "CRM": "CREAM", "BRZ": "BRONZE", "CPR": "COPPER", "TAN": "TAN",
    "MUL": "MULTI", "OTH": "OTHER",
    "DBL": "BLUE", "LBL": "BLUE",          # dark blue / light blue -> blue family
}


def clean_colour(raw_colour):
    """Return (main colour name, MULTI_COLOUR 0/1).

    BLKRED -> ('BLACK', 1)   BLK -> ('BLACK', 0)   blank -> (NaN, 0)
    """
    code = raw_colour.astype("string").fillna("").str.upper().str.replace(r"[^A-Z]", "", regex=True)
    code = code.mask(code.isin(["", "NAN", "UNK", "UNKNOWN"]), "")
    first = code.str[:3]
    second = code.str[3:6]
    main = first.map(lambda c: COLOUR_NAMES.get(c, c) if c else np.nan)
    multi = (second.isin(list(COLOUR_NAMES))).astype(int)
    return main.astype(object).where(main.notna(), np.nan), multi


# ---------------------------------------------------------------------------
# OCC_HOUR - default times
# ---------------------------------------------------------------------------
DEFAULT_HOURS = (0, 12)


def hour_is_default(raw_hour):
    """1 if the theft hour is 00:00 or 12:00 (often 'time not known'), else 0."""
    hour = pd.to_numeric(raw_hour, errors="coerce")
    return hour.isin(DEFAULT_HOURS).astype(int)


# ---------------------------------------------------------------------------
# All features, version 2
# ---------------------------------------------------------------------------
CATEGORICAL_V2 = list(bf.CATEGORICAL)
NUMERIC_V2 = list(bf.NUMERIC) + ["MULTI_COLOUR", "HOUR_IS_DEFAULT"]
ALL_FEATURES_V2 = CATEGORICAL_V2 + NUMERIC_V2


def clean_features_v2(raw, make_map):
    """Version 1 features, then the improved BIKE_MAKE / BIKE_COLOUR and two new flags."""
    d = bf.clean_features(raw)
    if "BIKE_MAKE" in raw:
        d["BIKE_MAKE"] = apply_make_map(raw["BIKE_MAKE"], make_map)
    if "BIKE_COLOUR" in raw:
        d["BIKE_COLOUR"], d["MULTI_COLOUR"] = clean_colour(raw["BIKE_COLOUR"])
    else:
        d["MULTI_COLOUR"] = 0
    d["HOUR_IS_DEFAULT"] = hour_is_default(raw.get("OCC_HOUR", pd.Series(np.nan, index=raw.index)))
    return d[ALL_FEATURES_V2]
