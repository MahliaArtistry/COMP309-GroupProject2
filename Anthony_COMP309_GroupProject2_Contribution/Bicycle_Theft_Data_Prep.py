# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 2: DATA MODELLING (shared by the whole group)

HOW TO RUN: keep this file in the same folder as the dataset CSV, open it in Spyder and press F5.
Run it ONCE before any of the student model files. It saves everything the models need
into the "prepared" folder, so every student trains and tests on EXACTLY the same data.

WHAT THIS FILE DOES (Checkpoint 2 requirements)
    1. Data cleaning      - fix the problems we found in the exploration
    2. Feature selection  - choose which columns go into the model, and why
    3. Data transformations - fill missing values, encode categories, scale numbers
    4. Train / test split - 80% to train, 20% kept aside to test
    5. BALANCE THE DATA   - only ~1% of bikes are recovered, so we balance the training set
                            with SMOTE before any model is built (as the professor asked)
    6. Save the prepared data for the 5 student models

KEY DECISIONS (from our exploration findings)
    * UNKNOWN status rows are DROPPED (62% of them are "PROPERTY - FOUND" bikes, so we
      can't call them "not recovered").
    * PRIMARY_OFFENCE is DROPPED - target leakage (codes like "PROPERTY - FOUND" give away the answer).
    * We do NOT add a "cost is missing" flag - also leakage (found bikes have no reported cost).
    * The TEST set is NOT balanced - it must look like real life (about 1 recovered in 100).
"""

# %% 0. Setup
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from imblearn.over_sampling import SMOTE          # pip install imbalanced-learn  # noqa: F401
from model_utils import smote_balance, onehot_columns, make_preprocessor  # shared steps (model_utils.py)

try:
    from IPython.display import display
except ImportError:
    display = print

try:
    FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:
    FOLDER = os.getcwd()

csv_files = [f for f in os.listdir(FOLDER) if f.lower().endswith(".csv")]
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
if not (bike_files or csv_files):
    raise FileNotFoundError(f"No CSV file in {FOLDER} - move the downloaded dataset into this folder.")
CSV_PATH = os.path.join(FOLDER, (bike_files or csv_files)[0])
print("Using:", CSV_PATH)

FIG_DIR = os.path.join(FOLDER, "figures")
PREP_DIR = os.path.join(FOLDER, "prepared")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PREP_DIR, exist_ok=True)

RANDOM_STATE = 42          # same random numbers every run, so results can be repeated
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)


def save(name):
    """Fit the chart neatly, save it as a PNG in the figures folder, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight")
    plt.show()


# %% 1. Data cleaning
# =============================================================================
# SECTION 1 - DATA CLEANING
# QUESTION: How do we fix the data problems we found in the exploration?
# =============================================================================
df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.upper()
start_rows = len(df)
log = []                                         # keep a record of every cleaning step


def step(text, before):
    log.append((text, before - len(df), len(df)))


# 1a. Keep only thefts from 2014 onwards (only 59 older, late-reported thefts)
b = len(df); df = df[df["OCC_YEAR"] >= 2014]; step("Removed thefts before 2014", b)

# 1b. Remove exact duplicate rows (same theft entered twice) - ignore the row ID
b = len(df); df = df.drop_duplicates(subset=[c for c in df.columns if c != "OBJECTID"]); step("Removed duplicate rows", b)

# 1c. Drop UNKNOWN outcomes - most are found bikes, so they are not "not recovered"
b = len(df); df = df[df["STATUS"].isin(["STOLEN", "RECOVERED"])]; step("Removed UNKNOWN status rows", b)

# 1d. Target column: 1 = recovered (returned), 0 = still stolen
df["RECOVERED"] = (df["STATUS"] == "RECOVERED").astype(int)

# 1e. Report delay (days between theft and report) - our strongest finding
for c in ["OCC_DATE", "REPORT_DATE"]:
    df[c] = pd.to_datetime(df[c], format="mixed", errors="coerce")
df["REPORT_DELAY_DAYS"] = ((df["REPORT_DATE"] - df["OCC_DATE"]).dt.total_seconds() / 86400).clip(lower=0)

# 1f. "Hidden" missing values -> real missing values (NaN), filled in later by the imputer
df.loc[df["BIKE_COST"] <= 0, "BIKE_COST"] = np.nan                  # $0 or negative cost = unknown
df.loc[(df["BIKE_SPEED"] <= 0) | (df["BIKE_SPEED"] > 60), "BIKE_SPEED"] = np.nan   # 0 or 1,500 "gears"
df.loc[(df["LAT_WGS84"] == 0) | (df["LONG_WGS84"] == 0), ["LAT_WGS84", "LONG_WGS84"]] = np.nan
df.loc[df["BIKE_MAKE"].astype(str).str.upper().isin(["UK", "UNKNOWN", "UNKNOWN MAKE", "NO NAME"]), "BIKE_MAKE"] = np.nan
df.loc[df["DIVISION"] == "NSA", "DIVISION"] = np.nan

# 1g. Tidy text: upper case and no extra spaces, so "Trek" and "TREK " are the same make
for c in ["BIKE_MAKE", "BIKE_COLOUR", "PREMISES_TYPE", "BIKE_TYPE", "DIVISION", "OCC_MONTH", "OCC_DOW"]:
    df[c] = df[c].astype("string").str.strip().str.upper()

cleaning = pd.DataFrame(log, columns=["step", "rows_removed", "rows_left"])
display(cleaning)
print(f"\nRows: {start_rows:,} -> {len(df):,}")
print(df["RECOVERED"].value_counts().rename({0: "Stolen (0)", 1: "Recovered (1)"}))


# %% 2. Feature selection
# =============================================================================
# SECTION 2 - FEATURE SELECTION
# QUESTION: Which columns should the model use?
# Rule 1: only use information a person or police officer knows WHEN THE THEFT IS
#         REPORTED (otherwise it's leakage and the app couldn't use it).
# Rule 2: drop columns that repeat other columns, IDs, and free text.
# Then we rank the remaining features with MUTUAL INFORMATION (scikit-learn):
# how much knowing the feature tells us about recovery (0 = nothing).
# =============================================================================
NUMERIC = ["OCC_YEAR", "OCC_HOUR", "BIKE_SPEED", "LAT_WGS84", "LONG_WGS84"]
SKEWED = ["BIKE_COST", "REPORT_DELAY_DAYS"]            # very skewed -> log transform
CATEGORICAL = ["PREMISES_TYPE", "BIKE_TYPE", "DIVISION", "OCC_MONTH", "OCC_DOW", "BIKE_COLOUR", "BIKE_MAKE"]
FEATURES = NUMERIC + SKEWED + CATEGORICAL
TARGET = "RECOVERED"

dropped = pd.DataFrame([
    ("PRIMARY_OFFENCE", "Target leakage - some codes are recorded when the bike is FOUND"),
    ("STATUS", "This is the answer (we made RECOVERED from it)"),
    ("LOCATION_TYPE", "Same information as PREMISES_TYPE (Cramer's V = 1.0)"),
    ("REPORT_YEAR / MONTH / DAY / DOY / DOW / HOUR", "Repeat the OCC_ (theft) date columns"),
    ("OCC_DATE / REPORT_DATE", "Used to calculate REPORT_DELAY_DAYS"),
    ("OCC_DAY / OCC_DOY", "Covered by OCC_MONTH (day number has no meaning on its own)"),
    ("HOOD_158 / NEIGHBOURHOOD_158 / HOOD_140 / NEIGHBOURHOOD_140", "158 values; location already covered by DIVISION + latitude/longitude"),
    ("BIKE_MODEL", "40% missing and 12,000+ free-text values"),
    ("OBJECTID / EVENT_UNIQUE_ID", "Row and event IDs - no meaning"),
], columns=["dropped column", "reason"])
print("Columns we DROP and why:")
display(dropped)
print("Features we KEEP:", FEATURES)

# Rank the kept features with mutual information.
# (Categories are turned into numbers just for this ranking; missing values temporarily filled.)
mi_X = df[FEATURES].copy()
for c in NUMERIC + SKEWED:
    mi_X[c] = mi_X[c].fillna(mi_X[c].median())
for c in CATEGORICAL:
    mi_X[c] = mi_X[c].fillna("MISSING").astype("category").cat.codes
mi = mutual_info_classif(mi_X, df[TARGET], discrete_features=[c in CATEGORICAL for c in FEATURES],
                         random_state=RANDOM_STATE)
mi = pd.Series(mi, index=FEATURES).sort_values(ascending=False)
display(mi.round(5).to_frame("mutual_information"))

fig, ax = plt.subplots(figsize=(9, 5))
mi.sort_values().plot(kind="barh", color="#2980b9", ax=ax)
ax.set_title("Feature ranking - mutual information with RECOVERED")
ax.set_xlabel("Mutual information (higher = more useful)")
save("m01_feature_ranking")
print("All features carry some information, and no single one is strong, so we keep all 14.")


# %% 3. Train / test split
# =============================================================================
# SECTION 3 - TRAIN / TEST SPLIT
# QUESTION: How do we test the model fairly?
# 80% of rows train the model, 20% are hidden until the very end to test it.
# stratify=y keeps the same ~1% recovered rate in both parts.
# We split BEFORE balancing, so no fake (SMOTE) rows ever end up in the test set.
# =============================================================================
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                    random_state=RANDOM_STATE)
split = pd.DataFrame({"rows": [len(y_train), len(y_test)],
                      "recovered": [y_train.sum(), y_test.sum()],
                      "recovered_%": [y_train.mean() * 100, y_test.mean() * 100]},
                     index=["train", "test"]).round(2)
display(split)


# %% 4. Data transformations
# =============================================================================
# SECTION 4 - DATA TRANSFORMATIONS (one scikit-learn "preprocessor")
#   Numbers         : fill missing with the median -> scale (mean 0, std 1)
#   Skewed numbers  : fill missing with the median -> log(1 + x) -> scale
#   Categories      : fill missing with "MISSING" -> one-hot encode
#                     (rare values grouped into "infrequent", max 15 per column,
#                      and values the model has never seen are ignored, not an error)
# The preprocessor LEARNS medians / categories from the TRAINING set only.
# It is saved inside the final model, so the Flask API applies the same steps.
# =============================================================================
preprocessor = make_preprocessor(NUMERIC, SKEWED, CATEGORICAL)   # defined in model_utils.py


def to_object(frame):
    """scikit-learn's imputer wants plain text columns, not pandas 'string' type."""
    frame = frame.copy()
    frame[CATEGORICAL] = frame[CATEGORICAL].astype(object).where(frame[CATEGORICAL].notna(), np.nan)
    return frame


X_train, X_test = to_object(X_train), to_object(X_test)
X_train_prep = preprocessor.fit_transform(X_train)      # learn + transform the training set
X_test_prep = preprocessor.transform(X_test)            # only transform the test set
feature_names = preprocessor.get_feature_names_out()
print(f"{len(FEATURES)} original features -> {X_train_prep.shape[1]} model columns after one-hot encoding")
print("Missing values left after transformation:", int(np.isnan(X_train_prep).sum()))


# %% 5. Balance the training data (SMOTE)
# =============================================================================
# SECTION 5 - BALANCING THE CLASSES
# QUESTION: How do we stop the model from just saying "not recovered" every time?
# Only ~1% of training rows are recovered. We use SMOTE (Synthetic Minority
# Over-sampling Technique): it creates NEW recovered examples by blending each
# recovered bike with its nearest recovered neighbours, until both classes are equal.
# Why SMOTE and not the others?
#   * Random UNDER-sampling would throw away ~98% of our data (keep only ~650 rows).
#   * Random OVER-sampling just copies the same 325 rows -> models memorise them.
#   * SMOTE keeps all real data and adds varied new examples.
# After SMOTE we round the category (one-hot) columns back to 0/1 - see model_utils.smote_balance.
# ONLY the training set is balanced. The test set stays real (about 1%).
# =============================================================================
# smote_balance() runs SMOTE, then rounds the one-hot category columns back to 0 or 1,
# so every fake row looks like a real bike (one make, one colour, ...). See model_utils.py.
X_train_bal, y_train_bal = smote_balance(X_train_prep, y_train, onehot_columns(feature_names))
bad = (X_train_bal[:, onehot_columns(feature_names)] % 1 != 0).sum()
print("Category values that are not exactly 0 or 1 after balancing:", int(bad))

before = y_train.value_counts().sort_index()
after = pd.Series(y_train_bal).value_counts().sort_index()
balance = pd.DataFrame({"before SMOTE": before, "after SMOTE": after}).rename(index={0: "Stolen (0)", 1: "Recovered (1)"})
display(balance)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, counts, title in zip(axes, [before, after], ["Before balancing (training set)", "After SMOTE (training set)"]):
    bars = ax.bar(["Stolen (0)", "Recovered (1)"], counts.values, color=["#c0392b", "#27ae60"], width=0.55)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=3)
    ax.set_title(title, fontweight="bold")
axes[0].set_ylabel("Rows")
save("m02_balancing_smote")


# %% 6. Save everything for the student models
# =============================================================================
# SECTION 6 - SAVE THE PREPARED DATA (pickle)
# Every student model loads this file, so all 5 models are compared on the same data.
# =============================================================================
prepared = {
    "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
    "X_train_prep": X_train_prep, "X_test_prep": X_test_prep,
    "X_train_bal": X_train_bal, "y_train_bal": np.asarray(y_train_bal),
    "preprocessor": preprocessor, "feature_names": feature_names,
    "FEATURES": FEATURES, "NUMERIC": NUMERIC, "SKEWED": SKEWED, "CATEGORICAL": CATEGORICAL,
}
with open(os.path.join(PREP_DIR, "prepared_data.pkl"), "wb") as f:
    pickle.dump(prepared, f)
print("Saved:", os.path.join(PREP_DIR, "prepared_data.pkl"))
print("Next: each student runs their own model file, then run Bicycle_Theft_Compare_Models.py")
