# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 2: DATA MODELLING

GOAL OF THE PROJECT
    Predict whether a stolen bike is likely to be RECOVERED (returned) or not,
    using the Toronto Police Service "Bicycle Thefts" open dataset.

WHAT THIS FILE DOES (Checkpoint 2 requirements)
    1. Define the target and remove data that would "leak" the answer
    2. Data transformations - missing data, categorical data, normalisation/standardisation
    3. Train / test split
    4. Feature selection (statistical tests, mutual information, feature combinations)
    5. Managing the imbalanced classes
    6. Save the prepared data for Checkpoint 3 (model building)
    Every section starts with the QUESTION it answers.
    The cleaning steps themselves live in bike_features.py so the Flask API can
    reuse exactly the same code later.

RUN IT WITH THE ANACONDA PYTHON (Spyder) - it needs scikit-learn, scipy and imbalanced-learn.
"""

# =============================================================================
# SETUP - import libraries, find the CSV file, prepare folders
# =============================================================================
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from imblearn.pipeline import Pipeline as ImbPipeline        # pipeline that allows resampling steps
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

try:
    from IPython.display import display
except ImportError:
    display = print

# Project folder = the folder this script is in (works on any team member's computer).
# If __file__ does not exist (some IDE "run cell" modes), use the current working directory.
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (this file is in src/)
except NameError:
    FOLDER = os.getcwd()                      # running cell by cell: use the folder you are in
    if os.path.basename(FOLDER).lower() == "src":
        FOLDER = os.path.dirname(FOLDER)          # ...but the project folder, not src/
sys.path.insert(0, os.path.join(FOLDER, "src"))                 # so Python can find bike_features.py
import bike_features as bf

csv_files = [f for f in os.listdir(os.path.join(FOLDER, "data")) if f.lower().endswith(".csv")]
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
if not bike_files:
    raise FileNotFoundError(f"No bicycle CSV file in {FOLDER}")
CSV_PATH = os.path.join(FOLDER, "data", bike_files[0])

FIG_DIR = os.path.join(FOLDER, "figures", "v1")
DATA_DIR = os.path.join(FOLDER, "data")    # prepared data for the next checkpoint
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42                          # same random numbers every run -> repeatable results


def save(name):
    """Helper: fit the chart neatly, save it as a PNG in the figures folder, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight", dpi=144)   # fixed size on any screen
    plt.show()


# %% 1. Load the data and define the target
# =============================================================================
# SECTION 1 - LOAD THE DATA AND DEFINE THE TARGET
# QUESTION: Which rows can we use to learn "recovered or not"?
# Same loading steps as Checkpoint 1 (2014 onwards), then:
#   * UNKNOWN status is removed - we do not know the outcome, so it cannot teach
#     the model anything. (Checkpoint 1 counted UNKNOWN as "not recovered" for the
#     charts; for modelling we drop it instead.)
#   * RECOVERED = 1 if STATUS is RECOVERED, otherwise 0.
# =============================================================================
df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.upper()
df = df.rename(columns={"OCCURRENCE_YEAR": "OCC_YEAR", "OCCURRENCE_MONTH": "OCC_MONTH",
                        "OCCURRENCE_DAYOFWEEK": "OCC_DOW", "OCCURRENCE_HOUR": "OCC_HOUR",
                        "PREMISE_TYPE": "PREMISES_TYPE", "COST_OF_BIKE": "BIKE_COST",
                        "NEIGHBOURHOODNAME": "NEIGHBOURHOOD_158"})
print(f"Rows loaded: {len(df):,}")

df = df[df["OCC_YEAR"] >= 2014].copy()
print(f"After keeping 2014 onwards: {len(df):,}")

df["STATUS"] = df["STATUS"].astype(str).str.strip().str.upper()
df = df[df["STATUS"] != "UNKNOWN"].copy()
df["RECOVERED"] = (df["STATUS"] == "RECOVERED").astype(int)
print(f"After removing UNKNOWN status: {len(df):,}")


# %% 2. Data leakage - remove "found property" records
# =============================================================================
# SECTION 2 - DATA LEAKAGE
# QUESTION: Does any column already contain the answer?
# YES - PRIMARY_OFFENCE. Some records are not theft reports at all: they are
# reports filed when police FOUND or SEIZED a bike ("PROPERTY - FOUND",
# "POSSESSION PROPERTY OBC ..."). These are recovered far more often than real
# thefts, and a victim reporting a theft could never know this value.
# Using it would give a model that looks great in testing but is useless in real life.
# DECISION: remove those records, and never use PRIMARY_OFFENCE as a feature.
# Other columns that are NOT used as features (and why):
#   EVENT_UNIQUE_ID, OBJECTID      -> just ID numbers
#   STATUS                          -> this is the answer
#   BIKE_MODEL                      -> 40% missing and thousands of free-text values
#   HOOD_158 / HOOD_140 / NEIGHBOURHOOD_140 -> duplicates of NEIGHBOURHOOD_158
#   DIVISION, LAT/LONG, X/Y         -> location is already given by the neighbourhood,
#                                      and the public cannot type in coordinates
#   REPORT_* columns                -> only used to calculate the report delay
# =============================================================================
offence = df["PRIMARY_OFFENCE"].astype(str).str.upper()
leak = offence.str.contains("FOUND|POSSESSION", regex=True)

leak_table = pd.crosstab(leak.map({True: "found / possession record", False: "theft report"}),
                         df["RECOVERED"].map({0: "not recovered", 1: "recovered"}))
leak_table["recovery_%"] = (leak_table["recovered"] / leak_table.sum(axis=1) * 100).round(1)
display(leak_table)

df = df[~leak].copy()
print(f"After removing found/possession records: {len(df):,} rows, "
      f"{df['RECOVERED'].sum():,} recovered ({df['RECOVERED'].mean() * 100:.2f}%)")


# %% 3. Data transformations (cleaning)
# =============================================================================
# SECTION 3 - DATA TRANSFORMATIONS
# QUESTION: How do we fix the data problems found in Checkpoint 1?
# All of these steps are in bike_features.clean_features():
#   Problem (Checkpoint 1)                    -> Fix
#   BIKE_COST $0 / negative (hidden missing)  -> set to missing, filled with the median later
#   BIKE_COST over $15,000 (typing mistakes)  -> capped at $15,000
#   BIKE_COST very skewed                      -> log(1 + cost)
#   BIKE_SPEED mixes gears and km/h           -> BIKE_GEARS (0-30) + SPEED_IS_KMH flag
#   "UNKNOWN", "NSA", "?" text values         -> real missing values, then category "MISSING"
#   inconsistent text (spaces, lower case)    -> trimmed and upper case
#   hour 23 and hour 0 look far apart         -> HOUR_SIN / HOUR_COS (hour on a circle)
#   theft date and report date                -> LOG_REPORT_DELAY (days, log-scaled)
# Missing values are FILLED inside the model pipeline (bike_features.build_preprocessor):
#   categories -> "MISSING" (being unknown can itself be informative)
#   numbers    -> median of the TRAINING data (never of the test data)
# =============================================================================
X = bf.clean_features(df)
y = df["RECOVERED"].values

print("Missing values BEFORE filling (filled inside the pipeline):")
missing = pd.DataFrame({"missing": X.isna().sum(), "missing_%": (X.isna().mean() * 100).round(2)})
display(missing[missing["missing"] > 0].sort_values("missing_%", ascending=False))

display(X.describe().T.round(2))
print("Number of different values per category:")
display(X[bf.CATEGORICAL].nunique().to_frame("unique values"))

# Before / after chart for the two most-changed numeric columns
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
raw_cost = pd.to_numeric(df["BIKE_COST"], errors="coerce")
sns.histplot(raw_cost.dropna(), bins=50, ax=axes[0, 0], color="#c0392b")
axes[0, 0].set_title("BEFORE: BIKE_COST (skewed, $0 values, huge outliers)")
sns.histplot(X["LOG_BIKE_COST"].dropna(), bins=50, ax=axes[0, 1], color="#27ae60")
axes[0, 1].set_title("AFTER: LOG_BIKE_COST ($0 removed, capped, log scale)")
sns.histplot(pd.to_numeric(df["BIKE_SPEED"], errors="coerce").dropna(), bins=50, ax=axes[1, 0], color="#c0392b")
axes[1, 0].set_title("BEFORE: BIKE_SPEED (gears mixed with km/h)")
sns.histplot(X["BIKE_GEARS"].dropna(), bins=31, ax=axes[1, 1], color="#27ae60")
axes[1, 1].set_title("AFTER: BIKE_GEARS (0-30 only; km/h kept as a flag)")
save("10_cleaning_before_after")


# %% 4. Train / test split
# =============================================================================
# SECTION 4 - TRAIN / TEST SPLIT
# QUESTION: How do we test the model fairly?
# About 80% of rows train the model, 20% are locked away to test it at the very end.
# GROUPED BY POLICE REPORT: one report (EVENT_UNIQUE_ID) can list several bikes,
# often with the same outcome. If one bike were in training and its "twin" in testing,
# the test score would be too optimistic. StratifiedGroupKFold keeps every report
# entirely in train OR test, while keeping the same (tiny) % of recovered bikes in both.
# IMPORTANT: everything after this point (feature selection, filling missing values,
# scaling, resampling) is learned from the TRAINING data only, so the test data
# stays truly "unseen" - the same situation as a new bike reported through the API.
# =============================================================================
groups = df["EVENT_UNIQUE_ID"].values
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups))     # 1 of 5 folds = ~20% test
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
g_train, g_test = groups[train_idx], groups[test_idx]
assert not set(g_train) & set(g_test), "a police report is in both train and test"
raw_test = df.iloc[test_idx]               # original columns of the test rows (for the API demo)

split = pd.DataFrame({"rows": [len(y_train), len(y_test)],
                      "recovered": [y_train.sum(), y_test.sum()],
                      "recovered_%": [round(y_train.mean() * 100, 2), round(y_test.mean() * 100, 2)]},
                     index=["train", "test"])
split["police_reports"] = [len(set(g_train)), len(set(g_test))]
display(split)


# %% 5. Feature selection
# =============================================================================
# SECTION 5 - FEATURE SELECTION
# QUESTION: Which features actually help predict recovery?
# Three techniques, all on the TRAINING data only:
#   A. Statistical tests - is the recovery rate different across the values of a feature?
#        categories -> chi-square test (+ Cramer's V = strength, 0 none ... 1 perfect)
#        numbers    -> Mann-Whitney U test (recovered vs not recovered)
#      p-value < 0.05 = the difference is unlikely to be chance.
#   B. Mutual information (scikit-learn) - how much knowing the feature reduces
#      uncertainty about recovery. 0 = useless.
#   C. Feature COMBINATIONS - train a simple model on different groups of features
#      and compare the cross-validated ROC-AUC (0.5 = guessing, 1.0 = perfect).
# =============================================================================

# ---- A. statistical tests ----------------------------------------------------
rows = []
for col in bf.CATEGORICAL:
    table = pd.crosstab(X_train[col].fillna("MISSING"), y_train)
    chi2, p, dof, _ = chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    rows.append([col, "category", "chi-square", p, cramers_v])
for col in bf.NUMERIC:
    a = X_train.loc[y_train == 1, col].dropna()
    b = X_train.loc[y_train == 0, col].dropna()
    stat, p = mannwhitneyu(a, b)
    effect = abs(2 * stat / (len(a) * len(b)) - 1)      # rank-biserial correlation (0 none ... 1 perfect)
    rows.append([col, "number", "Mann-Whitney U", p, effect])
tests = pd.DataFrame(rows, columns=["feature", "type", "test", "p_value", "effect_size"])

# ---- B. mutual information ---------------------------------------------------
# Categories are turned into numbers (ordinal codes) and missing numbers filled, just for this test
mi_X = X_train.copy()
mi_X[bf.CATEGORICAL] = OrdinalEncoder().fit_transform(mi_X[bf.CATEGORICAL].fillna("MISSING"))
mi_X[bf.NUMERIC] = mi_X[bf.NUMERIC].fillna(mi_X[bf.NUMERIC].median())
discrete = [c in bf.CATEGORICAL for c in mi_X.columns]
mi = mutual_info_classif(mi_X, y_train, discrete_features=discrete, random_state=RANDOM_STATE)
tests["mutual_info"] = tests["feature"].map(dict(zip(mi_X.columns, mi)))

tests["significant"] = tests["p_value"] < 0.05
tests = tests.sort_values("mutual_info", ascending=False).reset_index(drop=True)
display(tests.round(5))

# Chart: mutual information per feature, green = significant in the statistical test
plt.figure(figsize=(10, 6))
plt.barh(tests["feature"], tests["mutual_info"],
         color=np.where(tests["significant"], "#27ae60", "#bdc3c7"))
plt.gca().invert_yaxis()
plt.title("Feature selection: mutual information with RECOVERED\n(green = p < 0.05 in chi-square / Mann-Whitney test)")
plt.xlabel("Mutual information (higher = more useful)")
save("11_feature_selection")

# ---- C. feature combinations -------------------------------------------------
# A quick, simple model (balanced logistic regression) scored with 5-fold
# cross-validation on the training data, for each group of features.
# The folds are also grouped by police report (same reason as the train/test split).
# The folds are calculated ONCE and reused, so every comparison uses exactly the same
# folds (fair) and the slow grouped splitter does not run again for every test.
cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
          .split(X_train, y_train, g_train))


def cv_score(features, sampler=None, class_weight="balanced"):
    """Cross-validated scores of a logistic regression using only `features`."""
    cat = [f for f in features if f in bf.CATEGORICAL]
    num = [f for f in features if f in bf.NUMERIC]
    steps = [("prep", bf.build_preprocessor(cat, num))]
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(("model", LogisticRegression(max_iter=2000, class_weight=class_weight)))
    res = cross_validate(ImbPipeline(steps), X_train[features], y_train, cv=cv,
                         scoring=["roc_auc", "average_precision", "recall", "f1"])
    return {k.replace("test_", ""): v.mean() for k, v in res.items() if k.startswith("test_")}


significant = tests.loc[tests["significant"], "feature"].tolist()
combos = {
    "Place only (premises, location, neighbourhood)": ["PREMISES_TYPE", "LOCATION_TYPE", "NEIGHBOURHOOD_158"],
    "Bike only (type, make, colour, cost, gears)": ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR",
                                                     "LOG_BIKE_COST", "BIKE_GEARS", "SPEED_IS_KMH"],
    "Time only (hour, month, day, year, delay)": ["OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_MONTH",
                                                   "OCC_DOW", "OCC_YEAR", "LOG_REPORT_DELAY"],
    "Bike + time": ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "LOG_BIKE_COST", "BIKE_GEARS",
                    "SPEED_IS_KMH", "OCC_HOUR", "HOUR_SIN", "HOUR_COS", "OCC_MONTH", "OCC_DOW",
                    "OCC_YEAR", "LOG_REPORT_DELAY"],
    "Significant features only (p < 0.05)": significant,
    "All features": bf.ALL_FEATURES,
}
combo_results = pd.DataFrame({name: cv_score(feats) for name, feats in combos.items()}).T
combo_results.insert(0, "n_features", [len(f) for f in combos.values()])
display(combo_results.round(4))

# DECISION: keep the combination with the best cross-validated ROC-AUC
# (ties -> fewer features, because a simpler model is easier to explain and deploy)
best_combo = combo_results.sort_values(["roc_auc", "n_features"], ascending=[False, True]).index[0]
SELECTED = [f for f in bf.ALL_FEATURES if f in combos[best_combo]]   # keep the standard order
print(f"\nSelected feature set: {best_combo}")
print("Features:", SELECTED)

combo_results["roc_auc"].sort_values().plot(kind="barh", color="#2980b9", figsize=(10, 5))
plt.axvline(0.5, color="red", ls="--", label="0.5 = random guessing")
plt.title("Feature combinations: cross-validated ROC-AUC (logistic regression)")
plt.xlabel("ROC-AUC"); plt.xlim(0.4, 1); plt.legend()
save("12_feature_combinations")


# %% 6. Preprocessing pipeline (categorical encoding + standardisation)
# =============================================================================
# SECTION 6 - CATEGORICAL DATA AND STANDARDISATION
# QUESTION: How do we turn text and numbers into the input a model needs?
#   categories -> one-hot encoding: one 0/1 column per value
#                 (rare values seen fewer than 30 times are grouped together,
#                  values never seen in training are safely ignored - important for the API)
#   numbers    -> standardised: (value - mean) / std, so all numbers are on the same scale
#                 (needed for logistic regression; decision trees don't mind)
# =============================================================================
cat_sel = [f for f in SELECTED if f in bf.CATEGORICAL]
num_sel = [f for f in SELECTED if f in bf.NUMERIC]
prep = bf.build_preprocessor(cat_sel, num_sel).fit(X_train[SELECTED])
X_train_enc = prep.transform(X_train[SELECTED])

print(f"Before encoding: {len(SELECTED)} columns  ->  after encoding: {X_train_enc.shape[1]} columns")
enc = pd.DataFrame(X_train_enc, columns=prep.get_feature_names_out())
display(enc.iloc[:5, :12])
num_cols_enc = [c for c in enc.columns if c.startswith("num__")]
print("Standardised numbers now have mean ~0 and std ~1:")
display(enc[num_cols_enc].agg(["mean", "std"]).T.round(3))


# %% 7. Managing imbalanced classes
# =============================================================================
# SECTION 7 - IMBALANCED CLASSES
# QUESTION: Only ~1% of bikes are recovered - how do we stop the model from
#           simply predicting "not recovered" every time?
# A model that always says "not recovered" is ~99% ACCURATE but useless, so we
# judge with: ROC-AUC, average precision, recall (how many recovered bikes we find)
# and F1. We compare 5 strategies with cross-validation on the training data:
#   none            -> do nothing (baseline)
#   class weights   -> mistakes on recovered bikes count ~100x more
#   oversampling    -> copy recovered rows until both classes are equal
#   undersampling   -> drop not-recovered rows until both classes are equal
#   SMOTE           -> create NEW synthetic recovered rows between real ones
# Resampling happens INSIDE each training fold only (imblearn pipeline), never on
# the validation fold - otherwise the scores would be too optimistic.
# =============================================================================
print("Training class counts:", dict(zip(*np.unique(y_train, return_counts=True))))

strategies = {
    "None": dict(sampler=None, class_weight=None),
    "Class weights": dict(sampler=None, class_weight="balanced"),
    "Random oversampling": dict(sampler=RandomOverSampler(random_state=RANDOM_STATE), class_weight=None),
    "Random undersampling": dict(sampler=RandomUnderSampler(random_state=RANDOM_STATE), class_weight=None),
    "SMOTE": dict(sampler=SMOTE(random_state=RANDOM_STATE), class_weight=None),
}
imb_results = pd.DataFrame({name: cv_score(SELECTED, **kw) for name, kw in strategies.items()}).T
display(imb_results.round(4))

imb_results[["roc_auc", "average_precision", "recall", "f1"]].plot(kind="bar", figsize=(12, 6), rot=0)
plt.title("Imbalance strategies: cross-validated scores (logistic regression)")
plt.ylabel("score"); plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # legend outside, so it covers no bar
save("13_imbalance_strategies")

# Class counts before / after each resampling method (on the encoded training data)
counts = {"Original": np.bincount(y_train)}
for name in ["Random oversampling", "Random undersampling", "SMOTE"]:
    _, y_res = strategies[name]["sampler"].fit_resample(X_train_enc, y_train)
    counts[name] = np.bincount(y_res)
display(pd.DataFrame(counts, index=["not recovered (0)", "recovered (1)"]))

# DECISION: best ROC-AUC among strategies that actually find recovered bikes (recall > 0)
usable = imb_results[imb_results["recall"] > 0]
BEST_IMBALANCE = usable["roc_auc"].idxmax()
print(f"\nSelected imbalance strategy: {BEST_IMBALANCE}")


# %% 8. Save the prepared data for Checkpoint 3
# =============================================================================
# SECTION 8 - SAVE FOR MODEL BUILDING
# QUESTION: What does Checkpoint 3 need?
#   data/train.csv, data/test.csv -> clean feature tables + RECOVERED (not encoded:
#                                    the encoding is part of the model pipeline,
#                                    so the API can take raw values)
#   data/test_raw.csv             -> the ORIGINAL columns of the test rows, used later
#                                    to test the API with data it has never seen
#   data/modelling_config.json    -> selected features + imbalance strategy
# =============================================================================
# EVENT_UNIQUE_ID is saved too - NOT as a feature, only so Checkpoint 3 can keep
# police reports together in its cross-validation folds.
X_train.assign(EVENT_UNIQUE_ID=g_train, RECOVERED=y_train).to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
X_test.assign(EVENT_UNIQUE_ID=g_test, RECOVERED=y_test).to_csv(os.path.join(DATA_DIR, "test.csv"), index=False)
raw_test.to_csv(os.path.join(DATA_DIR, "test_raw.csv"), index=False)

config = {
    "selected_features": SELECTED,
    "categorical": cat_sel,
    "numeric": num_sel,
    "feature_set": best_combo,
    "imbalance_strategy": BEST_IMBALANCE,
    "random_state": RANDOM_STATE,
    "rows_train": int(len(y_train)), "rows_test": int(len(y_test)),
    "recovered_rate_train": round(float(y_train.mean()), 5),
}
with open(os.path.join(DATA_DIR, "modelling_config.json"), "w") as f:
    json.dump(config, f, indent=2)
print(json.dumps(config, indent=2))


# %% 9. Key findings
# =============================================================================
# SECTION 9 - KEY FINDINGS (for the report / slides)
# =============================================================================
print("KEY FINDINGS - DATA MODELLING")
print(f"1. Modelling rows: {len(df):,} ({y.sum():,} recovered = {y.mean() * 100:.2f}%).")
print(f"2. Removed UNKNOWN status and {int(leak.sum()):,} 'found / possession' records "
      "(PRIMARY_OFFENCE leaks the answer).")
print(f"3. Feature set chosen: {best_combo} ({len(SELECTED)} features) - "
      f"CV ROC-AUC {combo_results.loc[best_combo, 'roc_auc']:.3f}.")
print(f"4. Most informative feature (mutual information): {tests.loc[0, 'feature']}.")
print(f"5. Imbalance strategy chosen: {BEST_IMBALANCE} - "
      f"CV ROC-AUC {imb_results.loc[BEST_IMBALANCE, 'roc_auc']:.3f}, "
      f"recall {imb_results.loc[BEST_IMBALANCE, 'recall']:.3f}.")
print(f"6. Without any imbalance handling recall is {imb_results.loc['None', 'recall']:.3f} "
      "-> the model would almost never predict a recovery.")
