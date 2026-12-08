# -*- coding: utf-8 -*-
"""
STEP 4 - TRAIN / TEST SPLIT AND DATA TRANSFORMATIONS
Professor's checklist: train/test split; transformations (missing data, categories,
normalisation / standardisation).

The split comes BEFORE every other choice: features, balancing and model settings are all
chosen on TRAINING bikes only. The test bikes are locked until step 7 and used once.

Split: 80% train / 20% test, stratified (same recovery rate both sides) and GROUPED by police
report (two bikes from one report never end up on different sides). Checked by an assertion.

Input : warehouse view vw_model_dataset
Output: outputs/data/split.csv, outputs/tables/04_*, outputs/figures/04_*
"""
# %% Setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common as c

split_file = c.DATA / "split.csv"
if split_file.exists():
    split_file.unlink()                       # the split is always re-made from the warehouse
df = c.load_model_dataset()
y, groups = df["RECOVERED"].to_numpy(), df["EVENT_UNIQUE_ID"].to_numpy()
findings = []

# %% 1. Hold out the test set
c.section("1. TRAIN / TEST SPLIT (grouped by police report)")
train_idx, test_idx = c.grouped_folds(y, groups, n_splits=c.TEST_FOLDS)[0]
df["SPLIT"] = "train"
df.loc[test_idx, "SPLIT"] = "test"
df[["theft_id", "EVENT_UNIQUE_ID", "SPLIT"]].to_csv(split_file, index=False)

shared = set(df.loc[df.SPLIT == "train", "EVENT_UNIQUE_ID"]) & set(df.loc[df.SPLIT == "test", "EVENT_UNIQUE_ID"])
assert len(shared) == 0, "a police report is on both sides of the split"
summary = df.groupby("SPLIT").agg(bikes=("RECOVERED", "size"), recovered=("RECOVERED", "sum"),
                                  reports=("EVENT_UNIQUE_ID", "nunique"))
summary["recovered_%"] = (summary["recovered"] / summary["bikes"] * 100).round(3)
summary["share_%"] = (summary["bikes"] / len(df) * 100).round(1)
print(summary.to_string())
print(f"Police reports on both sides: {len(shared)} (asserted to be 0)")
c.save_table(summary, "04_split_summary")
findings.append(f"Split: {summary.loc['train', 'bikes']:,} training bikes ({summary.loc['train', 'recovered']} recovered) / "
                f"{summary.loc['test', 'bikes']:,} test bikes ({summary.loc['test', 'recovered']} recovered); same recovery "
                "rate both sides; 0 police reports on both sides (asserted).")

yr = df.groupby(["OCC_YEAR", "SPLIT"]).size().unstack()
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(yr.index, yr["train"], color=c.BLUE, marker="o", markersize=4, label="train")
ax.plot(yr.index, yr["test"], color=c.ORANGE, marker="o", markersize=4, label="test")
ax.set_ylabel("bikes")
ax.set_title("Train and test bikes cover every year")
ax.legend()
c.save_fig("04_split_by_year")

# %% 2. Transformations (shown on training bikes; inside the model they are re-fitted per fold)
c.section("2. TRANSFORMATIONS")
train = df[df.SPLIT == "train"]
cols = c.columns_for(c.ALL_GROUPS)
prep = c.make_preprocessor(cols).fit(train[c.all_columns(cols)], train["RECOVERED"])
X = pd.DataFrame(prep.transform(train[c.all_columns(cols)]), columns=prep.get_feature_names_out())

steps = pd.DataFrame([
    ("Missing categories", "fill with the word 'MISSING' (its own category)", ", ".join(cols["cat"] + cols["te"])),
    ("Missing numbers", "fill with the TRAINING median", ", ".join(cols["num"])),
    ("Categories -> numbers", f"one-hot; values seen < {c.MIN_CATEGORY} times -> 'infrequent'; unseen values ignored",
     ", ".join(cols["cat"])),
    ("Many-valued category", "target encoding: each neighbourhood -> smoothed recovery rate, CROSS-FITTED so a "
     "bike never sees its own answer", ", ".join(cols["te"])),
    ("Theft density", "each neighbourhood -> log(1 + thefts there among the TRAINING bikes); counts only, never "
     "the answer; unseen -> 0", ", ".join(cols["freq"])),
    ("Skewed numbers", "log(1 + x), done in step 2", "LOG_BIKE_COST, LOG_REPORT_DELAY"),
    ("Circular numbers", "sine and cosine of the hour", "HOUR_SIN, HOUR_COS"),
    ("Coordinates", "kept as numbers + distance to Yonge & Queen", "LATITUDE, LONGITUDE, KM_FROM_DOWNTOWN"),
    ("Standardisation", "(x - mean) / sd, learned from the training bikes", ", ".join(cols["num"])),
], columns=["transformation", "method", "columns"])
print(steps.to_string(index=False))
c.save_table(steps, "04_transformations", index=False)

width = pd.Series({col: sum(n.startswith(f"cat__{col}_") for n in X.columns) for col in cols["cat"]}
                  | {f"{col} (target-encoded)": 1 for col in cols["te"]}
                  | {f"{col} (theft density)": 1 for col in cols["freq"]})
print(f"\nColumns before: {len(c.all_columns(cols))} -> after encoding: {X.shape[1]}")
print(width.to_string())
c.save_table(width.rename("model_columns").to_frame(), "04_encoded_width")

scaled = X[[f"num__{n}" for n in cols["num"]]].agg(["mean", "std"]).T.set_axis(cols["num"]).round(3)
compare = pd.concat({"before": train[cols["num"]].agg(["mean", "std"]).T.round(3), "after": scaled}, axis=1)
print("\nNumbers before / after standardising:\n" + compare.to_string())
c.save_table(compare, "04_standardisation")
findings.append(f"{len(c.all_columns(cols))} candidate features -> {X.shape[1]} model columns. Neighbourhood uses "
                "cross-fitted target encoding (1 column instead of ~130 one-hot columns). All fills, encodings and "
                "scalings are learned inside the pipeline from training rows only.")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(np.expm1(train["LOG_BIKE_COST"].dropna()).clip(upper=5000), bins=50, color=c.BLUE, edgecolor="white", linewidth=0.4)
axes[0].set_title("Bike cost before (shown up to $5,000)")
axes[0].set_xlabel("$")
axes[1].hist(X["num__LOG_BIKE_COST"], bins=50, color=c.BLUE, edgecolor="white", linewidth=0.4)
axes[1].set_title("After log + standardising (missing -> median)")
axes[1].set_xlabel("standard deviations from the mean")
for ax in axes:
    ax.set_ylabel("bikes")
c.save_fig("04_cost_transformation")

c.write_findings("04", findings)
c.log_run("04_split_and_transform", train_rows=int(summary.loc["train", "bikes"]), test_rows=int(summary.loc["test", "bikes"]),
          test_recovered=int(summary.loc["test", "recovered"]), split_sha256=c.sha256(split_file))
