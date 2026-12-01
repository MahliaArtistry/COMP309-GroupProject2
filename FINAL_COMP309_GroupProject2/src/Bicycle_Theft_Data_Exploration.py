# -*- coding: utf-8 -*-
"""
Created on Sat Nov 14 04:21:31 2026

@author: Mahlia

COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 1: DATA EXPLORATION

GOAL OF THE PROJECT
    Predict whether a stolen bike is likely to be RECOVERED (returned) or not,
    using the Toronto Police Service "Bicycle Thefts" open dataset.

WHAT THIS FILE DOES (Checkpoint 1 requirements)
    1. Load the data and describe every column (meaning, type, range/values)
    2. Statistical assessment (means, averages, correlations)
    3. Missing-data evaluation
    4. Graphs and visualizations
    Every section starts with the QUESTION it answers.
    NOTE: we do NOT clean the data here - we only explore it and identify the
          problems. Cleaning is done in Checkpoint 2 (data modelling).



Findings

We explored 41,352 bicycle thefts reported to the Toronto Police Service between 2014 and 2026.

The most important finding is that very few stolen bikes are ever returned: only 406 bikes (0.98%) were recovered, while 97.4% remained stolen and 1.6% had an unknown outcome. 
This makes the data heavily imbalanced, which we will need to handle when building our prediction model. 
Thefts follow clear patterns in time and place. They peak in July and around 6 pm, and they reached about 3,800 a year between 2017 and 2020 before falling to roughly 2,100 in 2025.
Most bikes are stolen outside (29%) or from apartments (25%), and theft is concentrated downtown, with Yonge-Bay Corridor recording the most thefts (2,477). 
Mountain bikes are the most commonly stolen type, and electric bike thefts rose sharply after 2020. The median stolen bike is worth $700.

When we looked at recovery, bikes stolen outside (1.32%) or from houses (1.18%) were recovered slightly more often than average, while bikes stolen at schools (0.39%) and transit stations (0.58%) were rarely recovered. 
None of the numeric columns, such as bike cost, hour or location, is meaningfully correlated with recovery; all correlations are close to zero.
This suggests that predicting recovery will depend on combining several features, especially categories like premises type, neighbourhood and bike type.

We also found several data quality issues to fix in the data modelling phase. Bike model is missing for 40% of records, colour for 8.7% and cost for 6.5%. 
There are also hidden missing values: 1,950 bikes listed at $0, 5,558 with an unknown brand, and 369 thefts with no real location. 
Some values are impossible or confusing, including a negative bike cost and 68 bikes valued above $10,000. 
BIKE_SPEED mixes two meanings: for normal bikes it records the number of gears, but for 1,228 bikes, mostly e-bikes and scooters, it records the top speed in km/h (most often 32 km/h, Ontario’s legal e-bike limit). 
Finally, the 41,352 records come from only 37,173 police reports, so some reports include more than one bike.
PRIMARY_OFFENCE is also a problem: it holds non-theft offences (assault, arson, etc.) and 463 "PROPERTY - FOUND" records
(403 of them with STATUS = UNKNOWN, 42 RECOVERED), so the offence label is tied to the outcome (target leakage).
It should be excluded from the model features in the data modelling phase.

"""

# =============================================================================
# SETUP - import libraries, find the CSV file, prepare the chart settings
# =============================================================================
import os                          # works with folders and file paths
import numpy as np                 # numbers and maths (e.g. log, infinity)
import pandas as pd                # tables (DataFrames) - our main tool for the data
import matplotlib                  # chart engine (settings only)

# CHART WINDOWS: False = charts are only saved as PNG files in "outputs/figures", so no
# windows pop up (best when running the whole script). Set to True if you want every chart
# to open on screen as well (e.g. when running cell by cell in Spyder / VS Code Interactive).
SHOW_PLOTS = False
if not SHOW_PLOTS:
    matplotlib.use("Agg")          # "no window" backend - must be set before importing pyplot

import matplotlib.pyplot as plt    # drawing charts
import seaborn as sns              # nicer-looking charts built on matplotlib

# display() shows tables nicely in Spyder's console; if it's not available, use print()
try:
    from IPython.display import display
except ImportError:
    display = print

# Folder where the project and the CSV file are saved = the project root, i.e. the
# parent of the "src" folder this script is in (works on any computer). If __file__
# does not exist (some IDE "run cell" modes), fall back to the current working directory.
try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()

# Look inside the folder and list every .csv file
DATA_DIR = os.path.join(FOLDER, "data")      # the downloaded CSV lives in the "data" folder
csv_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")] if os.path.isdir(DATA_DIR) else []
print("CSV files found in folder:", csv_files)

# Stop with a clear message if there is no CSV in the folder
if not csv_files:
    raise FileNotFoundError(f"No CSV file in {DATA_DIR} - put the downloaded dataset in the \"data\" folder.")

# If there are several CSVs, prefer the one with "bicycle" or "bike" in its name
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
CSV_PATH = os.path.join(DATA_DIR, (bike_files or csv_files)[0])
print("Using:", CSV_PATH)

# Create an "outputs/figures" folder to save every chart (useful for the slides / report)
FIG_DIR = os.path.join(FOLDER, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Show more columns and wider tables in the console
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

# Clean white chart style with light grid lines
sns.set_theme(style="whitegrid")


def save(name):
    """Helper: fit the chart neatly, save it as a PNG in the figures folder, then show it
    only if SHOW_PLOTS is True (otherwise close it so memory is freed and no window opens)."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight")
    print(f"Saved chart: outputs/figures/{name}.png")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# %% 1. Load the data
# =============================================================================
# SECTION 1 - LOAD THE DATA
# QUESTION: What does the dataset look like - how many rows and columns, and
#           what does a typical record contain?
# Read the CSV into a pandas DataFrame (a table), make the column names
# consistent, and create a few helper columns we need for the analysis.
# =============================================================================

# Read the CSV file into a table called df ("data frame")
# low_memory=False stops pandas from guessing column types in small chunks
df = pd.read_csv(CSV_PATH, low_memory=False)

# Make all column names UPPER CASE with no extra spaces, so they are consistent
df.columns = df.columns.str.strip().str.upper()

# Older versions of this dataset used different column names.
# Rename them to the current names so the code works with either version.
df = df.rename(columns={"OCCURRENCE_YEAR": "OCC_YEAR", "OCCURRENCE_MONTH": "OCC_MONTH",
                        "OCCURRENCE_DAYOFWEEK": "OCC_DOW", "OCCURRENCE_HOUR": "OCC_HOUR",
                        "PREMISE_TYPE": "PREMISES_TYPE", "COST_OF_BIKE": "BIKE_COST",
                        "NEIGHBOURHOODNAME": "NEIGHBOURHOOD_158",
                        "LAT": "LAT_WGS84", "LONG": "LONG_WGS84"})

# Size of the dataset and the first 5 rows, to see what the data looks like
print(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")
print(df.head())

# ---- TARGET COLUMN (what we want to predict) --------------------------------
# STATUS has 3 values: STOLEN, RECOVERED, UNKNOWN.
# We create RECOVERED: 1 = bike was recovered, 0 = not recovered.
# ASSUMPTION: UNKNOWN is treated as "not recovered" (we can revisit this later).
df["RECOVERED"] = (df["STATUS"].astype(str).str.upper() == "RECOVERED").astype(int)

# ---- HELPER COLUMNS (only to make charts easier to read) --------------------
# The dataset stores bike types as short codes (MT, RG, ...). Map them to full names.
bike_names = {"MT": "Mountain", "RG": "Regular", "RC": "Racer", "OT": "Other", "EL": "Electric",
              "BM": "BMX", "TO": "Touring", "FO": "Folding", "SC": "Scooter", "TA": "Tandem",
              "TR": "Tricycle", "UN": "Unicycle"}
df["BIKE_TYPE_NAME"] = df["BIKE_TYPE"].map(bike_names).fillna(df["BIKE_TYPE"])

# Group bike cost into price ranges (e.g. $251-500) so we can compare groups
df["COST_BAND"] = pd.cut(df["BIKE_COST"], [-1, 0, 250, 500, 1000, 2000, 5000, np.inf],
                         labels=["$0/unknown", "1-250", "251-500", "501-1000",
                                 "1001-2000", "2001-5000", "5000+"])

# Clean month and day-of-week text (remove spaces, capitalise) so they sort properly
df["MONTH_NAME"] = df["OCC_MONTH"].astype(str).str.strip().str.title()
df["DOW_NAME"] = df["OCC_DOW"].astype(str).str.strip().str.title()

# Name of the neighbourhood column (newer data uses the 158-neighbourhood system)
HOOD = "NEIGHBOURHOOD_158" if "NEIGHBOURHOOD_158" in df.columns else "NEIGHBOURHOOD_140"

# ---- KEEP 2014 ONWARDS -------------------------------------------------------
# The dataset really starts in 2014. A few rows have very old theft dates
# (e.g. 1975) - these are late reports and would stretch our charts.
# ASSUMPTION: remove thefts that happened before 2014.
df = df[df["OCC_YEAR"] >= 2014].copy()

# ---- COMPLETE YEARS ONLY FOR YEARLY CHARTS ----------------------------------
# The latest year is not finished yet, so it would look like thefts suddenly dropped.
# If the last year has no December data, leave it out of the per-year charts.
YEARS = sorted(df["OCC_YEAR"].unique())
if not ((df["OCC_YEAR"] == YEARS[-1]) & (df["MONTH_NAME"] == "December")).any():
    YEARS = YEARS[:-1]
print("Full years used in yearly charts:", YEARS)

# Colour set used for the ribbon charts (clear, easy-to-tell-apart colours)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948"]


# %% 2. Data dictionary - describe every column
# =============================================================================
# SECTION 2 - DATA DICTIONARY
# QUESTION: What does each column mean, what type is it, how much is missing,
#           and what range / values does it have?
#
#   description  -> what the column means
#   dtype        -> data type (int = whole number, float = decimal, object = text)
#   non_null     -> how many rows have a value
#   missing_%    -> % of rows that are empty
#   unique       -> how many different values the column has
#   range/values -> min to max for numbers, or the most common values for text
# =============================================================================

# What each column means (from the Toronto Police metadata file)
descriptions = {
    "OBJECTID": "Row number", "_ID": "Row number",
    "EVENT_UNIQUE_ID": "Police occurrence number",
    "PRIMARY_OFFENCE": "Type of offence (e.g. theft under $5000)",
    "OCC_DATE": "Date the theft happened", "OCC_YEAR": "Year the theft happened",
    "OCC_MONTH": "Month the theft happened", "OCC_DOW": "Day of week the theft happened",
    "OCC_DAY": "Day of month the theft happened", "OCC_DOY": "Day of year the theft happened",
    "OCC_HOUR": "Hour the theft happened (0-23)",
    "REPORT_DATE": "Date reported to police", "REPORT_YEAR": "Year reported",
    "REPORT_MONTH": "Month reported", "REPORT_DOW": "Day of week reported",
    "REPORT_DAY": "Day of month reported", "REPORT_DOY": "Day of year reported",
    "REPORT_HOUR": "Hour reported",
    "DIVISION": "Police division", "LOCATION_TYPE": "Detailed type of location",
    "PREMISES_TYPE": "Type of place (Outside, Apartment, House, ...)",
    "BIKE_MAKE": "Bike brand", "BIKE_MODEL": "Bike model",
    "BIKE_TYPE": "Bike type code (MT=Mountain, RG=Regular, ...)",
    "BIKE_SPEED": "Gears (normal bikes) or top speed km/h (e-bikes/scooters)",
    "BIKE_COLOUR": "Bike colour",
    "BIKE_COST": "Value of the bike ($)",
    "STATUS": "Outcome: STOLEN / RECOVERED / UNKNOWN (TARGET)",
    "HOOD_158": "Neighbourhood number (158 system)",
    "NEIGHBOURHOOD_158": "Neighbourhood name (158 system)",
    "HOOD_140": "Neighbourhood number (old 140 system)",
    "NEIGHBOURHOOD_140": "Neighbourhood name (old 140 system)",
    "LONG_WGS84": "Longitude (moved to nearest intersection for privacy)",
    "LAT_WGS84": "Latitude (moved to nearest intersection for privacy)",
    "X": "Map X coordinate", "Y": "Map Y coordinate",
    "RECOVERED": "[added by us] 1 = recovered, 0 = not recovered",
    "BIKE_TYPE_NAME": "[added by us] full bike type name",
    "COST_BAND": "[added by us] bike cost range",
    "MONTH_NAME": "[added by us] cleaned month name",
    "DOW_NAME": "[added by us] cleaned day-of-week name",
}


def range_or_values(s):
    """For number columns return 'min to max'; for text columns return the 4 most common values."""
    if pd.api.types.is_numeric_dtype(s):
        return f"{s.min():,.2f} to {s.max():,.2f}" if s.notna().any() else "all missing"
    return ", ".join(s.value_counts().head(4).index.astype(str)) + (" ..." if s.nunique() > 4 else "")


data_dict = pd.DataFrame({
    "description": [descriptions.get(c, "") for c in df.columns],
    "dtype": df.dtypes.astype(str),
    "non_null": df.notna().sum(),
    "missing_%": (df.isna().mean() * 100).round(2),
    "unique": df.nunique(),
    "range / top values": [range_or_values(df[c]) for c in df.columns],
})
display(data_dict)


# %% 3. Statistics (means, std, min/max, quartiles)
# =============================================================================
# SECTION 3 - STATISTICAL ASSESSMENT
# QUESTION: What are the averages, spreads and extreme values of the columns?
# describe() gives, for every number column:
#   count, mean (average), std (how spread out), min, 25%, 50% (median), 75%, max
# For text columns it gives: count, unique values, most common value (top) and its frequency.
# =============================================================================
display(df.describe().T.round(2))          # number columns (.T flips the table so it's easier to read)
display(df.describe(include=["object"]).T) # text columns

# Bike cost facts: average vs median, and suspicious values
#   $0 bikes      -> probably "unknown cost" (a hidden missing value)
#   over $10,000  -> possible outliers or typing mistakes
print(f"Bike cost  mean ${df['BIKE_COST'].mean():,.0f}  median ${df['BIKE_COST'].median():,.0f}  "
      f"| $0 bikes: {(df['BIKE_COST'] == 0).sum():,}  | over $10,000: {(df['BIKE_COST'] > 10000).sum():,}")


# %% 4. Target variable - STATUS (class imbalance)
# =============================================================================
# SECTION 4 - THE TARGET VARIABLE (STATUS)
# QUESTION: How many stolen bikes are actually recovered?
# How many bikes are STOLEN vs RECOVERED vs UNKNOWN?
# KEY POINT: very few bikes are recovered, so the two classes are IMBALANCED.
# A model could just say "not recovered" every time and still look ~98% accurate,
# so in Checkpoint 2 we must handle this (oversampling, undersampling or class weights).
# =============================================================================
counts = df["STATUS"].value_counts()
display(pd.DataFrame({"count": counts, "percent": (counts / len(df) * 100).round(2)}))

# Bar chart of the three STATUS values, with the count written on top of each bar
ax = counts.plot(kind="bar", color=["#c0392b", "#7f8c8d", "#27ae60"][:len(counts)])
ax.set_title("STATUS of reported bicycle thefts"); ax.set_ylabel("Thefts"); ax.set_xlabel("")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
save("01_status")

# Overall recovery rate (%) - used again in later sections
rate = df["RECOVERED"].mean() * 100
print(f"Only {rate:.2f}% of bikes are recovered -> the classes are heavily IMBALANCED.")


# %% 5. Missing data
# =============================================================================
# SECTION 5 - MISSING DATA AND DATA PROBLEMS
# QUESTION: Which columns have missing, impossible or confusing values that
#           we will need to fix before building the model?
# Part A: real missing values (empty cells, called NaN in pandas)
# Part B: "hidden" missing values - cells that have a value but really mean
#         unknown, e.g. a bike cost of $0 or a colour written as "UNKNOWN"
# We only REPORT them here; we will fix them in Checkpoint 2.
# =============================================================================

# Part A - count and % of empty cells per column (only columns that have some)
missing = pd.DataFrame({"missing_count": df.isna().sum(),
                        "missing_%": (df.isna().mean() * 100).round(2)})
missing = missing[missing["missing_count"] > 0].sort_values("missing_%", ascending=False)
display(missing)

# Horizontal bar chart of % missing per column
if len(missing):
    missing["missing_%"].plot(kind="barh", color="#e67e22").invert_yaxis()
    plt.title("Percentage of missing values per column"); plt.xlabel("% missing")
    save("02_missing")

# Part B - hidden missing values
print("Hidden missing values:")
print("  BIKE_COST == 0        :", (df["BIKE_COST"] == 0).sum())          # cost not known
print("  LAT/LONG == 0         :", (df["LAT_WGS84"] == 0).sum())          # location not known
# NOTE: BIKE_COLOUR uses short codes (BLK, GRY, ...). It has no "unknown" code - unknown
# colours are real empty cells (counted in Part A) - but OTH = "other" is a vague value.
# BIKE_MAKE uses UK / UNKNOWN MAKE for unknown and OT / OTHER / OTHE for "other brand".
print("  BIKE_COLOUR 'OTH'/'MUL' (other/multi):", df["BIKE_COLOUR"].astype(str).str.upper().isin(["OTH", "MUL"]).sum())
print("  BIKE_MAKE unknown     :", df["BIKE_MAKE"].astype(str).str.upper().isin(["UNKNOWN", "UNKNOWN MAKE", "?", "UK"]).sum())
print("  BIKE_MAKE 'other'     :", df["BIKE_MAKE"].astype(str).str.upper().isin(["OT", "OTHER", "OTHE"]).sum())

# Part C - impossible or suspicious values
print("\nOther data problems:")
print("  Negative bike cost    :", (df["BIKE_COST"] < 0).sum())
print("  Bike cost over $10,000:", (df["BIKE_COST"] > 10000).sum())
print(f"  Rows: {len(df):,} but police reports (EVENT_UNIQUE_ID): {df['EVENT_UNIQUE_ID'].nunique():,}"
      "  -> some reports include more than one bike")

# Part E - PRIMARY_OFFENCE: has non-theft offences and is tied to the outcome (target leakage)
# "PROPERTY - FOUND" rows are bikes found by police, so this column "knows" the outcome.
# Plan for Checkpoint 2: do NOT use PRIMARY_OFFENCE as a model feature.
print("\nPRIMARY_OFFENCE values:")
display(df["PRIMARY_OFFENCE"].value_counts().head(10).to_frame())
print("PRIMARY_OFFENCE vs STATUS (offences with most recovered bikes):")
display(pd.crosstab(df["PRIMARY_OFFENCE"], df["STATUS"]).sort_values("RECOVERED", ascending=False).head(5))

# Part D - BIKE_SPEED means two different things
# For normal bikes it is the NUMBER OF GEARS (about 1-30).
# For e-bikes and scooters people often entered the TOP SPEED in km/h instead
# (32 km/h = the legal e-bike speed limit in Ontario, the most common high value).
high_speed = df[df["BIKE_SPEED"] > 30]
print(f"\nBIKE_SPEED over 30 (probably km/h, not gears): {len(high_speed):,} bikes")
print("Which bike types have these high values:")
display(high_speed["BIKE_TYPE_NAME"].value_counts().to_frame())
print("Most common high values:")
display(high_speed["BIKE_SPEED"].value_counts().head(10).to_frame())


# %% 6. When do thefts happen?
# =============================================================================
# SECTION 6 - WHEN DO THEFTS HAPPEN?
# QUESTION: In which years, months, days and hours are bikes stolen most?
# Four small charts: thefts per year, per month, per day of the week, per hour.
# Helps police know WHEN to focus anti-theft efforts.
# =============================================================================

# Correct order for months and days (otherwise they would sort alphabetically)
months = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))   # a 2 x 2 grid of charts

# Top-left: thefts per year (complete years only) - shows the trend over time
df.loc[df["OCC_YEAR"].isin(YEARS), "OCC_YEAR"].value_counts().sort_index().plot(ax=axes[0, 0], marker="o", title="Thefts per year")
# Top-right: thefts per month - shows the season (warm months = more cycling = more thefts)
df["MONTH_NAME"].value_counts().reindex(months).plot(kind="bar", ax=axes[0, 1], color="#2980b9", title="Thefts by month")
# Bottom-left: thefts per day of the week
df["DOW_NAME"].value_counts().reindex(days).plot(kind="bar", ax=axes[1, 0], color="#16a085", title="Thefts by day of week")
# Bottom-right: thefts per hour of the day (0 = midnight, 12 = noon, 17 = 5 pm)
df["OCC_HOUR"].value_counts().sort_index().plot(kind="bar", ax=axes[1, 1], color="#8e44ad", title="Thefts by hour")
save("03_time")


# %% 7. Ribbon chart (which category is stolen most each year)
# =============================================================================
# SECTION 7 - RIBBON CHARTS
# QUESTION: Which places and which bike types are stolen most each year,
#           and how has that changed over time?
# How to read it:
#   * each colour = one category (e.g. one bike type)
#   * thicker ribbon = more thefts that year
#   * every year the biggest category is put on TOP
#   * when two ribbons CROSS, one category overtook the other that year
# =============================================================================
def ribbon_chart(col, title, top=6):
    """Draw a ribbon chart of thefts per year for the `top` biggest categories of `col`."""
    # Keep only complete years
    d = df[df["OCC_YEAR"].isin(YEARS)]

    # Count thefts for every (year, category) pair -> table: rows = years, columns = categories
    data = d.groupby(["OCC_YEAR", col], observed=True).size().unstack(fill_value=0)

    # Keep only the biggest categories so the chart stays readable
    data = data[data.sum().sort_values(ascending=False).index[:top]]

    # For every year, stack the categories from smallest (bottom) to biggest (top).
    # 'bottoms' stores where each ribbon starts in each year.
    bottoms = pd.DataFrame(0.0, index=data.index, columns=data.columns)
    for y in data.index:
        level = 0.0
        for cat in data.loc[y].sort_values().index:
            bottoms.loc[y, cat] = level
            level += data.loc[y, cat]

    # Draw each ribbon as a filled band between its bottom and top, year by year
    fig, ax = plt.subplots(figsize=(14, 7))
    for cat, c in zip(data.columns, COLORS):
        ax.fill_between(data.index, bottoms[cat], bottoms[cat] + data[cat], color=c,
                        alpha=0.9, edgecolor="white", linewidth=2, label=str(cat))
        # Write the category name at the right end of its ribbon
        last = data.index[-1]
        ax.text(last + 0.15, bottoms.loc[last, cat] + data.loc[last, cat] / 2, str(cat),
                va="center", fontsize=11, color="#52514e")

    # Labels, title and a tidy look
    ax.set_xticks(data.index)
    ax.set_xlim(data.index[0], data.index[-1] + 1.2)   # extra space on the right for the labels
    ax.set_title(f"Which {title.lower()} is stolen most each year? (biggest on top)", fontsize=14)
    ax.set_xlabel("Year"); ax.set_ylabel("Thefts")
    ax.grid(axis="x", visible=False)
    sns.despine()                                      # remove the top and right borders
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", title=title, frameon=False)
    save("04_ribbon_" + col.lower())


ribbon_chart("PREMISES_TYPE", "Premises type")   # where: outside, apartment, house, ...
ribbon_chart("BIKE_TYPE_NAME", "Bike type")      # what: mountain, regular, electric, ...


# %% 8. Where do thefts happen?
# =============================================================================
# SECTION 8 - WHERE DO THEFTS HAPPEN?
# QUESTION: Which neighbourhoods and types of places have the most thefts?
# Helps police know WHERE to focus anti-theft efforts.
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# LEFT: top 15 neighbourhoods - blue gradient (darker = more thefts) with the number on each bar
top_hoods = df[HOOD].value_counts().head(15).sort_values()
axes[0].barh(top_hoods.index.astype(str), top_hoods.values,
             color=plt.cm.Blues(np.linspace(0.35, 0.95, len(top_hoods))))
axes[0].bar_label(axes[0].containers[0], labels=[f"{v:,}" for v in top_hoods.values], padding=4)
axes[0].set_title("Top 15 neighbourhoods for bike theft", fontsize=14, fontweight="bold")

# RIGHT: premises type - orange gradient, showing the count and % of all thefts
prem_counts = df["PREMISES_TYPE"].value_counts().sort_values()
axes[1].barh(prem_counts.index.astype(str), prem_counts.values,
             color=plt.cm.Oranges(np.linspace(0.35, 0.95, len(prem_counts))))
axes[1].bar_label(axes[1].containers[0],
                  labels=[f"{v:,}  ({v / prem_counts.sum():.0%})" for v in prem_counts.values], padding=4)
axes[1].set_title("Where bikes are stolen (premises type)", fontsize=14, fontweight="bold")

# Clean look for both charts: no side borders, no horizontal grid lines, room for the labels
for ax in axes:
    ax.set_xlabel("Number of thefts"); ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)
    sns.despine(ax=ax, left=True)
save("05_location")

# QUESTION: Where in the city do thefts happen, and where are bikes recovered?
# MAP: plot every theft by its longitude (x) and latitude (y).
# Keep only points inside Toronto (this removes 0 / wrong coordinates).
# NOTE: police moved each location to the nearest intersection for privacy,
#       which is why the dots line up along streets.
geo = df[df["LAT_WGS84"].between(43.5, 44) & df["LONG_WGS84"].between(-79.7, -79.1)]
plt.figure(figsize=(10, 8))
# Grey dots = not recovered (small and see-through, because there are so many)
plt.scatter(geo[geo.RECOVERED == 0]["LONG_WGS84"], geo[geo.RECOVERED == 0]["LAT_WGS84"],
            s=2, alpha=0.15, color="grey", label="Not recovered")
# Green dots = recovered (bigger so they stand out)
plt.scatter(geo[geo.RECOVERED == 1]["LONG_WGS84"], geo[geo.RECOVERED == 1]["LAT_WGS84"],
            s=12, color="#27ae60", label="Recovered")
plt.title("Map of bicycle thefts in Toronto"); plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.legend(markerscale=3)
save("06_map")

# INTERACTIVE MAP (HTML): the same map on a real street map that you can zoom, pan and
# click/hover on each dot to see its neighbourhood, premises, bike type, cost and status.
# Open outputs/figures/06_map_interactive.html in any browser (needs internet for the map tiles).
import plotly.express as px
geo_i = geo.copy()
geo_i["Outcome"] = np.where(geo_i["RECOVERED"] == 1, "Recovered", "Not recovered")
geo_i["Cost ($)"] = geo_i["BIKE_COST"].round(0)
# Draw the green (recovered) dots last so they are not hidden under the grey ones
geo_i = geo_i.sort_values("RECOVERED")
fig_map = px.scatter_map(
    geo_i, lat="LAT_WGS84", lon="LONG_WGS84", color="Outcome",
    color_discrete_map={"Not recovered": "grey", "Recovered": "#27ae60"},
    hover_name=HOOD,
    hover_data={"PREMISES_TYPE": True, "BIKE_TYPE_NAME": True, "Cost ($)": True,
                "OCC_YEAR": True, "OCC_HOUR": True, "Outcome": False,
                "LAT_WGS84": False, "LONG_WGS84": False},
    zoom=10, height=750, opacity=0.6, map_style="open-street-map",
    title="Map of bicycle thefts in Toronto (interactive - zoom, pan, hover)")
fig_map.update_traces(marker={"size": 5})
fig_map.update_layout(legend_title_text="", margin={"l": 0, "r": 0, "t": 50, "b": 0})
fig_map.write_html(os.path.join(FIG_DIR, "06_map_interactive.html"), include_plotlyjs="cdn")
print("Saved interactive map: outputs/figures/06_map_interactive.html")
if SHOW_PLOTS:
    fig_map.show()


# %% 9. What bikes are stolen?
# =============================================================================
# SECTION 9 - WHAT BIKES ARE STOLEN?
# QUESTION: What types, prices, brands and colours of bikes are stolen most?
# Bike type, bike cost, most common brands (makes) and colours.
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Top-left: number of thefts per bike type
df["BIKE_TYPE_NAME"].value_counts().sort_values().plot(kind="barh", ax=axes[0, 0], title="Bike type")

# Top-right: bike cost distribution.
# Costs range from a few dollars to tens of thousands, so we use log10 to fit them on one chart:
# 2 = $100, 3 = $1,000, 4 = $10,000.  $0 bikes are left out (unknown cost).
sns.histplot(np.log10(df.loc[df["BIKE_COST"] > 0, "BIKE_COST"]), bins=40, ax=axes[0, 1], color="#27ae60")
axes[0, 1].set_title("Bike cost (log10: 2=$100, 3=$1,000, 4=$10,000)")

# Bottom-left: 12 most common bike brands
df["BIKE_MAKE"].astype(str).str.upper().value_counts().head(12).sort_values().plot(
    kind="barh", ax=axes[1, 0], color="#8e44ad", title="Top 12 bike makes")

# Bottom-right: 12 most common bike colours
df["BIKE_COLOUR"].astype(str).str.upper().value_counts().head(12).sort_values().plot(
    kind="barh", ax=axes[1, 1], color="grey", title="Top 12 bike colours")
save("07_bikes")


# %% 10. What relates to a bike being recovered?
# =============================================================================
# SECTION 10 - WHAT RELATES TO A BIKE BEING RECOVERED?
# QUESTION: Are some groups (places, bike types, prices, years, neighbourhoods)
#           more likely to get their bike back?
# For each group (e.g. each premises type) we calculate the % of bikes recovered.
# Groups above the red dashed line (overall average) are recovered MORE often.
# This tells us which columns will probably be useful for the prediction model.
# =============================================================================
def recovery_rate(col, min_count=30):
    """% of bikes recovered for each value of `col`.
    Groups with fewer than `min_count` thefts are skipped (too small to trust)."""
    g = df.groupby(col, observed=True)["RECOVERED"].agg(["count", "mean"])
    g = g[g["count"] >= min_count]
    g["recovery_%"] = (g["mean"] * 100).round(2)
    return g.drop(columns="mean").sort_values("recovery_%", ascending=False)


fig, axes = plt.subplots(2, 2, figsize=(15, 10))
# One chart each for: premises type, bike type, cost range, year
for ax, col in zip(axes.flat, ["PREMISES_TYPE", "BIKE_TYPE_NAME", "COST_BAND", "OCC_YEAR"]):
    r = recovery_rate(col, 20)
    if col in ("COST_BAND", "OCC_YEAR"):
        r = r.sort_index()                       # keep cost ranges and years in order
    r["recovery_%"].plot(kind="bar", ax=ax, color="#27ae60", title=f"Recovery rate by {col}")
    ax.axhline(rate, color="red", ls="--", label=f"overall {rate:.2f}%")   # overall average line
    ax.set_ylabel("% recovered"); ax.set_xlabel(""); ax.legend()
save("08_recovery_rates")

# Same results as tables
display(recovery_rate("PREMISES_TYPE"))
display(recovery_rate(HOOD, 100).head(10))   # top 10 neighbourhoods (with at least 100 thefts)


# %% 11. Correlations
# =============================================================================
# SECTION 11 - CORRELATIONS
# QUESTION: Are any of the number columns related to each other or to recovery?
# Correlation measures how two number columns move together:
#   +1 = move together perfectly, -1 = move in opposite directions, 0 = no relationship.
# We check the numeric columns against each other and against RECOVERED.
# =============================================================================
num_cols = [c for c in ["OCC_YEAR", "OCC_DAY", "OCC_DOY", "OCC_HOUR", "REPORT_HOUR",
                        "BIKE_SPEED", "BIKE_COST", "LAT_WGS84", "LONG_WGS84", "RECOVERED"]
            if c in df.columns]
# Leave out the 369 thefts with 0 coordinates - they are fake locations that
# create a false -1.00 correlation between latitude and longitude
valid = df[df["LAT_WGS84"].between(43.5, 44) & df["LONG_WGS84"].between(-79.7, -79.1)]
corr = valid[num_cols].corr()

# Heatmap: red = positive, blue = negative, white = no relationship
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation matrix")
save("09_correlation")

# Each column's correlation with RECOVERED, strongest first
# (values close to 0 mean no single number column predicts recovery on its own)
print(corr["RECOVERED"].drop("RECOVERED").sort_values(key=abs, ascending=False).round(3))


# %% 12. Key findings
# =============================================================================
# SECTION 12 - KEY FINDINGS
# QUESTION: What are the most important things we learned from the data?
# The main results, calculated automatically from the data.
# Use these on the summary slide of the presentation.
# =============================================================================
prem = df["PREMISES_TYPE"].value_counts(normalize=True) * 100   # % of thefts per premises type
print("KEY FINDINGS")
print(f"1. {len(df):,} thefts from {int(df['OCC_YEAR'].min())} to {int(df['OCC_YEAR'].max())}.")
print(f"2. Only {rate:.2f}% of bikes are recovered -> imbalanced classes, must handle in modelling.")
print(f"3. Thefts peak in {df['MONTH_NAME'].value_counts().idxmax()} and around {df['OCC_HOUR'].value_counts().idxmax()}:00.")
print(f"4. Most thefts happen at '{prem.index[0]}' premises ({prem.iloc[0]:.1f}%).")
print(f"5. Neighbourhood with the most thefts: {df[HOOD].value_counts().index[0]}.")
print(f"6. Premises type with the highest recovery rate: {recovery_rate('PREMISES_TYPE').index[0]}.")
print(f"7. Median bike cost ${df['BIKE_COST'].median():,.0f}; {df['BIKE_COST'].isna().mean()*100:.1f}% missing.")
print("8. No numeric column is strongly correlated with recovery -> categories (premises, location, bike type) matter more.")
print(f"9. BIKE_SPEED mixes gears and km/h: {len(high_speed):,} bikes (mostly e-bikes/scooters) have values over 30.")

# %% 13. Export the results for the web app
# =============================================================================
# SECTION 13 - EXPORT FOR THE WEB APP
# QUESTION: How does the React web app get its numbers?
# Everything the web app draws is calculated HERE and saved as JSON files in the "outputs"
# folder. The Flask API serves these files and the React app only draws them, so no value is
# typed by hand in the web app: run this script again and the web app shows the new numbers.
# =============================================================================
import json

OUT_DIR = os.path.join(FOLDER, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def to_rows(series):
    """pandas Series -> list of {"name": ..., "value": ...} that the web charts can read."""
    return [{"name": str(k), "value": (None if pd.isna(v) else float(v))} for k, v in series.items()]


def rate_rows(col, min_count):
    """Recovery-rate table for one column -> list of rows for the web charts."""
    r = recovery_rate(col, min_count)
    if col in ("COST_BAND", "OCC_YEAR"):
        r = r.sort_index()
    return [{"name": str(k), "value": float(row["recovery_%"]), "count": int(row["count"])}
            for k, row in r.iterrows()]


status_counts = df["STATUS"].value_counts()
yearly = df.loc[df["OCC_YEAR"].isin(YEARS), "OCC_YEAR"].value_counts().sort_index()
cost_log = np.log10(df.loc[df["BIKE_COST"] > 0, "BIKE_COST"])
cost_hist, cost_edges = np.histogram(cost_log, bins=30)
corr_target = corr["RECOVERED"].drop("RECOVERED").sort_values(key=abs, ascending=False)

exploration = {
    "summary": {
        "rows": int(len(df)),
        "year_min": int(df["OCC_YEAR"].min()), "year_max": int(df["OCC_YEAR"].max()),
        "recovered": int(df["RECOVERED"].sum()),
        "recovery_rate": float(rate),
        "median_cost": float(df["BIKE_COST"].median()),
        "peak_month": str(df["MONTH_NAME"].value_counts().idxmax()),
        "peak_hour": int(df["OCC_HOUR"].value_counts().idxmax()),
        "top_hood": str(df[HOOD].value_counts().index[0]),
        "top_premises": str(prem.index[0]), "top_premises_pct": float(prem.iloc[0]),
        "missing_cost_pct": float(df["BIKE_COST"].isna().mean() * 100),
    },
    "status": to_rows(status_counts),
    "by_year": to_rows(yearly),
    "by_month": to_rows(df["MONTH_NAME"].value_counts().reindex(months)),
    "by_dow": to_rows(df["DOW_NAME"].value_counts().reindex(days)),
    "by_hour": to_rows(df["OCC_HOUR"].value_counts().sort_index()),
    "top_hoods": to_rows(df[HOOD].value_counts().head(15)),
    "premises": to_rows(df["PREMISES_TYPE"].value_counts()),
    "bike_types": to_rows(df["BIKE_TYPE_NAME"].value_counts()),
    "top_makes": to_rows(df["BIKE_MAKE"].astype(str).str.upper().value_counts().head(12)),
    "top_colours": to_rows(df["BIKE_COLOUR"].astype(str).str.upper().value_counts().head(12)),
    "cost_hist": [{"name": f"{10 ** cost_edges[i]:,.0f}", "value": int(cost_hist[i])}
                  for i in range(len(cost_hist))],
    "recovery": {
        "premises": rate_rows("PREMISES_TYPE", 20),
        "bike_type": rate_rows("BIKE_TYPE_NAME", 20),
        "cost_band": rate_rows("COST_BAND", 20),
        "year": rate_rows("OCC_YEAR", 20),
        "overall": float(rate),
    },
    "correlation_with_recovered": to_rows(corr_target.round(3)),
}
with open(os.path.join(OUT_DIR, "exploration.json"), "w", encoding="utf-8") as f:
    json.dump(exploration, f)

# Map points (compact: one list per column, so the file stays small) for the interactive map
mp = geo.sort_values("RECOVERED")
map_points = {
    "lat": mp["LAT_WGS84"].round(5).tolist(), "lon": mp["LONG_WGS84"].round(5).tolist(),
    "recovered": mp["RECOVERED"].tolist(),
    "hood": mp[HOOD].astype(str).tolist(), "premises": mp["PREMISES_TYPE"].astype(str).tolist(),
    "bike_type": mp["BIKE_TYPE_NAME"].astype(str).tolist(),
    "cost": [None if pd.isna(c) else float(c) for c in mp["BIKE_COST"].round(0)],
    "year": mp["OCC_YEAR"].astype(int).tolist(), "hour": mp["OCC_HOUR"].astype(int).tolist(),
}
with open(os.path.join(OUT_DIR, "map_points.json"), "w", encoding="utf-8") as f:
    json.dump(map_points, f)
print("Saved web-app data: outputs/exploration.json and outputs/map_points.json")
