# -*- coding: utf-8 -*-
"""
Created on Sat Nov 14 04:21:31 2026

@author: Mahlia

COMP309 Group Project 2 - Bicycle Theft in Toronto
CHECKPOINT 1: DATA EXPLORATION

HOW TO RUN: put this .py file and the dataset CSV in the same folder, open it in Spyder
and press F5 (run all), or run one section at a time with Ctrl+Enter.

GOAL OF THE PROJECT
    Predict whether a stolen bike is likely to be RECOVERED (returned) or not,
    using the Toronto Police Service "Bicycle Thefts" open dataset.

WHAT THIS FILE DOES (Checkpoint 1 requirements)
    1. Load the data and describe every column (meaning, type, range/values)
    2. Statistical assessment (means, averages, correlations)
    3. Missing-data evaluation
    4. Graphs and visualizations (including interactive Folium maps, saved in the "maps" folder)
    Every section starts with the QUESTION it answers.
    NOTE: we do NOT clean the data here - we only explore it and identify the
          problems. Cleaning is done in Checkpoint 2 (data modelling).



Findings

We explored 41,352 bicycle thefts reported to the Toronto Police Service between 2014 and 2026.

The most important finding is that very few stolen bikes are ever returned: only 406 bikes (0.98%) were recovered, while 97.4% remained stolen and 1.6% had an unknown outcome. 
This makes the data heavily imbalanced, which we will need to handle when building our prediction model. 
Thefts follow clear patterns in time and place. They peak in July and around 6 pm, and they reached about 3,800 a year between 2017 and 2020 before falling to roughly 1,900 in 2025. 
Most bikes are stolen outside (29%) or from apartments (25%), and theft is concentrated downtown, with Yonge-Bay Corridor recording the most thefts (2,477). 
Mountain bikes are the most commonly stolen type, and electric bike thefts rose sharply after 2020. The median stolen bike is worth $700.

When we looked at recovery, bikes stolen outside (1.32%) or from houses (1.18%) were recovered slightly more often than average, while bikes stolen at schools (0.39%) and transit stations (0.58%) were rarely recovered. 
None of the numeric columns, such as bike cost, hour or location, is meaningfully correlated with recovery; all correlations are close to zero.
This suggests that predicting recovery will depend on combining several features, especially categories like premises type, neighbourhood and bike type.

Reporting quickly matters: bikes reported within 6 hours were recovered about 1.6% of the time, versus about 0.4% when reported after more than a month.
We also found TARGET LEAKAGE. Some PRIMARY_OFFENCE codes (e.g. "PROPERTY - FOUND") are recorded when the police FIND a bike, so they give away the answer:
they are about 1.6% of rows but about a quarter of all recoveries.
Most UNKNOWN rows (62%) are also "PROPERTY - FOUND" bikes with no owner identified, so our assumption that UNKNOWN = not recovered
is risky; we recommend dropping UNKNOWN rows in the modelling phase. BIKE_COST is also missing much more often for recovered bikes (about 34% vs 5%),
because a found bike has no owner to report its price. We will not use these as features, otherwise the model would look good in testing but fail in real use.

We also found several data quality issues to fix in the data modelling phase. Bike model is missing for 40% of records, colour for 8.7% and cost for 6.5%. 
There are also hidden missing values: 1,950 bikes listed at $0, 5,558 with an unknown brand, and 369 thefts with no real location. 
Some values are impossible or confusing, including a negative bike cost and 68 bikes valued above $10,000. 
BIKE_SPEED mixes two meanings: for normal bikes it records the number of gears, but for 1,228 bikes, mostly e-bikes and scooters, it records the top speed in km/h (most often 32 km/h, Ontario’s legal e-bike limit). 
Finally, the 41,352 records come from only 37,173 police reports, so some reports include more than one bike.

"""

# =============================================================================
# SETUP - import libraries, find the CSV file, prepare the chart settings
# =============================================================================
import os                          # works with folders and file paths
import numpy as np                 # numbers and maths (e.g. log, infinity)
import pandas as pd                # tables (DataFrames) - our main tool for the data
import matplotlib.pyplot as plt    # drawing charts
import seaborn as sns              # nicer-looking charts built on matplotlib

# display() shows tables nicely in Spyder's console; if it's not available, use print()
try:
    from IPython.display import display
except ImportError:
    display = print

from scipy import stats            # statistical tests (chi-square, point-biserial correlation)

# Folder where the project and the CSV file are saved.
# Uses the folder this .py file is in, so it works on every group member's laptop.
# (If Spyder can't detect it, it falls back to Spyder's current working directory.)
try:
    FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:
    FOLDER = os.getcwd()

# Look inside the folder and list every .csv file
csv_files = [f for f in os.listdir(FOLDER) if f.lower().endswith(".csv")]
print("CSV files found in folder:", csv_files)

# Stop with a clear message if there is no CSV in the folder
if not csv_files:
    raise FileNotFoundError(f"No CSV file in {FOLDER} - move the downloaded dataset into this folder.")

# If there are several CSVs, prefer the one with "bicycle" or "bike" in its name
bike_files = [f for f in csv_files if "bicycle" in f.lower() or "bike" in f.lower()]
CSV_PATH = os.path.join(FOLDER, (bike_files or csv_files)[0])
print("Using:", CSV_PATH)

# Create a "figures" folder to save every chart (useful for the slides / report)
FIG_DIR = os.path.join(FOLDER, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Show more columns and wider tables in the console
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

# Clean white chart style with light grid lines
sns.set_theme(style="whitegrid")


def save(name):
    """Helper: fit the chart neatly, save it as a PNG in the figures folder, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight")
    plt.show()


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
# ASSUMPTION: UNKNOWN is treated as "not recovered" for exploration only.
#             Section 14 shows most UNKNOWN rows are found bikes, so we revisit this in Checkpoint 2.
df["RECOVERED"] = (df["STATUS"].astype(str).str.upper() == "RECOVERED").astype(int)

# ---- HELPER COLUMNS (only to make charts easier to read) --------------------
# The dataset stores bike types as short codes (MT, RG, ...). Map them to full names.
bike_names = {"MT": "Mountain", "RG": "Regular", "RC": "Racer", "OT": "Other", "EL": "Electric",
              "BM": "BMX", "TO": "Touring", "FO": "Folding", "SC": "Scooter", "TA": "Tandem",
              "TR": "Tricycle", "UN": "Unicycle", "RE": "Recumbent"}
df["BIKE_TYPE_NAME"] = df["BIKE_TYPE"].map(bike_names).fillna(df["BIKE_TYPE"])

# Group bike cost into price ranges (e.g. $251-500) so we can compare groups
df["COST_BAND"] = pd.cut(df["BIKE_COST"], [-1, 0, 250, 500, 1000, 2000, 5000, np.inf],
                         labels=["$0", "1-250", "251-500", "501-1000",
                                 "1001-2000", "2001-5000", "5000+"])

# How long the owner waited before reporting the theft (in days).
# Report date minus theft date. Not in the original data - we calculate it.
for c in ["OCC_DATE", "REPORT_DATE"]:
    df[c] = pd.to_datetime(df[c], format="mixed", errors="coerce")
df["REPORT_DELAY_DAYS"] = ((df["REPORT_DATE"] - df["OCC_DATE"]).dt.total_seconds() / 86400).clip(lower=0)

# Group the delay into easy-to-read bands
df["DELAY_BAND"] = pd.cut(df["REPORT_DELAY_DAYS"], [-0.01, 0.25, 1, 7, 30, np.inf],
                          labels=["< 6 hours", "6-24 hours", "1-7 days", "1-4 weeks", "> 1 month"])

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
    "REPORT_DELAY_DAYS": "[added by us] days between theft and report",
    "DELAY_BAND": "[added by us] report delay range",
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
display(df.select_dtypes(exclude=["number", "category"]).describe().T)  # text columns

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
fig, ax = plt.subplots(figsize=(8, 5))   # start a new, empty chart
counts.plot(kind="bar", ax=ax, color=["#c0392b", "#7f8c8d", "#27ae60"][:len(counts)])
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
# Only show the ORIGINAL dataset columns (COST_BAND is a helper column we created)
missing = missing.drop(index=["COST_BAND", "DELAY_BAND", "REPORT_DELAY_DAYS"], errors="ignore")
display(missing)

# Horizontal bar chart of % missing per column
if len(missing):
    fig, ax = plt.subplots(figsize=(9, 5))   # start a new, empty chart
    missing["missing_%"].plot(kind="barh", ax=ax, color="#e67e22").invert_yaxis()
    plt.title("Percentage of missing values per column"); plt.xlabel("% missing")
    save("02_missing")

# Part B - hidden missing values
print("Hidden missing values:")
print("  BIKE_COST == 0        :", (df["BIKE_COST"] == 0).sum())          # cost not known
print("  LAT/LONG == 0         :", (df["LAT_WGS84"] == 0).sum())          # location not known
print("  BIKE_COLOUR unknown   :", df["BIKE_COLOUR"].astype(str).str.upper().isin(["UNKNOWN", "NSA", "?", "UNK"]).sum())
print("  BIKE_MAKE unknown     :", df["BIKE_MAKE"].astype(str).str.upper().isin(["UNKNOWN", "UNKNOWN MAKE", "?", "UK"]).sum())

# Part C - impossible or suspicious values
print("\nOther data problems:")
print("  Negative bike cost    :", (df["BIKE_COST"] < 0).sum())
print("  Bike cost over $10,000:", (df["BIKE_COST"] > 10000).sum())
print(f"  Rows: {len(df):,} but police reports (EVENT_UNIQUE_ID): {df['EVENT_UNIQUE_ID'].nunique():,}"
      "  -> some reports include more than one bike")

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


# %% 8b. Interactive maps with Folium
# =============================================================================
# SECTION 8b - INTERACTIVE MAPS (FOLIUM)
# QUESTION: Same question as above, but on a real street map you can zoom into.
# Folium builds web maps (Leaflet) from Python. Spyder can't show them inline,
# so each map is saved as an .html file in the "maps" folder and opened in your browser.
#   Map 1 - HEATMAP: where thefts are most concentrated (red = most thefts)
#   Map 2 - RECOVERED BIKES: every recovered bike, grouped into clusters; click one for details
#   Map 3 - NEIGHBOURHOODS: one circle per neighbourhood, size = number of thefts,
#           colour = recovery rate (green = more bikes recovered)
# (Install once if needed:  pip install folium)
# =============================================================================
import folium
from folium.plugins import HeatMap, MarkerCluster
import webbrowser

OPEN_MAPS = True                     # set to False if you don't want 3 browser tabs to open
MAP_DIR = os.path.join(FOLDER, "maps")
os.makedirs(MAP_DIR, exist_ok=True)
TORONTO = [43.70, -79.40]            # centre of the map


def save_map(m, name):
    """Save a folium map as HTML and (optionally) open it in the browser."""
    path = os.path.join(MAP_DIR, name + ".html")
    m.save(path)
    print("Saved map:", path)
    if OPEN_MAPS:
        webbrowser.open("file://" + os.path.abspath(path))


def add_title(m, text):
    """Put a title banner at the top of a folium map."""
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;top:10px;left:60px;z-index:9999;background:white;"
        "padding:6px 12px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);"
        f"font:bold 15px Arial'>{text}</div>"))


# ---- Map 1: heatmap of all thefts ----
# Centred on downtown (where most thefts are) - zoom out to see the whole city
m1 = folium.Map(location=[43.665, -79.39], zoom_start=13, tiles="OpenStreetMap")
# Police snap every theft to the nearest intersection, so one intersection near
# Yonge & Dundas has 270+ thefts and would wash out the rest of the map.
# Fix: count thefts per intersection and cap the weight at the 99th percentile.
spots = geo.groupby(["LAT_WGS84", "LONG_WGS84"]).size().reset_index(name="thefts")
cap = spots["thefts"].quantile(0.99)
spots["weight"] = spots["thefts"].clip(upper=cap) / cap
HeatMap(spots[["LAT_WGS84", "LONG_WGS84", "weight"]].values.tolist(), radius=14, blur=18,
        min_opacity=0.3, max_zoom=13).add_to(m1)
print("Intersections with the most thefts:")
display(spots.sort_values("thefts", ascending=False).head(5))
add_title(m1, f"Heatmap of {len(geo):,} bicycle thefts in Toronto (2014-2026)")
save_map(m1, "map1_theft_heatmap")

# ---- Map 2: every recovered bike, clustered, with a popup for each ----
m2 = folium.Map(location=TORONTO, zoom_start=11, tiles="OpenStreetMap")
cluster = MarkerCluster(name="Recovered bikes").add_to(m2)
for _, r in geo[geo["RECOVERED"] == 1].iterrows():
    cost = "unknown" if pd.isna(r["BIKE_COST"]) else f"${r['BIKE_COST']:,.0f}"
    popup = (f"<b>Recovered bike</b><br>Date: {str(r['OCC_DATE'])[:10]}<br>"
             f"Premises: {r['PREMISES_TYPE']}<br>Bike type: {r['BIKE_TYPE_NAME']}<br>"
             f"Cost: {cost}<br>Neighbourhood: {r[HOOD]}")
    folium.CircleMarker([r["LAT_WGS84"], r["LONG_WGS84"]], radius=6, color="#27ae60",
                        fill=True, fill_opacity=0.8, popup=folium.Popup(popup, max_width=260)).add_to(cluster)
add_title(m2, f"{int(geo['RECOVERED'].sum())} recovered bikes - click a cluster to zoom, click a dot for details")
save_map(m2, "map2_recovered_bikes")

# ---- Map 3: neighbourhoods - size = thefts, colour = recovery rate ----
hood_stats = geo.groupby(HOOD).agg(thefts=("RECOVERED", "size"), recovered=("RECOVERED", "sum"),
                                   lat=("LAT_WGS84", "median"), lon=("LONG_WGS84", "median"))
hood_stats["rate"] = hood_stats["recovered"] / hood_stats["thefts"] * 100
hood_stats = hood_stats[hood_stats["thefts"] >= 30]          # skip tiny neighbourhoods (noisy rates)

colormap = folium.LinearColormap(["#c0392b", "#f1c40f", "#27ae60"], vmin=0,
                                 vmax=hood_stats["rate"].quantile(0.95),
                                 caption="Recovery rate (%) - green = more bikes recovered")
m3 = folium.Map(location=TORONTO, zoom_start=11, tiles="OpenStreetMap")
for name, r in hood_stats.iterrows():
    folium.CircleMarker(
        [r["lat"], r["lon"]], radius=4 + np.sqrt(r["thefts"]) / 3,
        color="white", weight=1, fill=True, fill_color=colormap(min(r["rate"], colormap.vmax)), fill_opacity=0.85,
        tooltip=f"<b>{name}</b><br>{int(r['thefts']):,} thefts<br>{int(r['recovered'])} recovered ({r['rate']:.2f}%)",
    ).add_to(m3)
colormap.add_to(m3)
add_title(m3, "Neighbourhoods: circle size = thefts, colour = recovery rate (hover for details)")
save_map(m3, "map3_neighbourhoods")

print("\nNeighbourhoods with the highest recovery rate (at least 30 thefts):")
display(hood_stats.sort_values("rate", ascending=False).head(5)[["thefts", "recovered", "rate"]].round(2))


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
df["BIKE_MAKE"].dropna().astype(str).str.upper().value_counts().head(12).sort_values().plot(
    kind="barh", ax=axes[1, 0], color="#8e44ad", title="Top 12 bike makes")

# Bottom-right: 12 most common bike colours (empty cells are left out, not counted as a colour "NAN")
df["BIKE_COLOUR"].dropna().astype(str).str.upper().value_counts().head(12).sort_values().plot(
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
                        "BIKE_SPEED", "BIKE_COST", "REPORT_DELAY_DAYS", "LAT_WGS84", "LONG_WGS84", "RECOVERED"]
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


# %% 12. Does reporting quickly help?
# =============================================================================
# SECTION 12 - REPORT DELAY
# QUESTION: Does reporting the theft quickly make it more likely the bike is recovered?
# REPORT_DELAY_DAYS = days between the theft and the police report (we calculated it).
# This is useful for the general public: it shows WHY you should report right away.
# =============================================================================
print(df["REPORT_DELAY_DAYS"].describe(percentiles=[.5, .75, .9, .99]).round(2))

delay = recovery_rate("DELAY_BAND", 100).sort_index()     # keep the bands in time order
display(delay)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(delay.index.astype(str), delay["recovery_%"], color="#27ae60")
ax.axhline(rate, color="red", ls="--", label=f"overall {rate:.2f}%")
# Write the % and the number of thefts on top of each bar
for i, (r, n) in enumerate(zip(delay["recovery_%"], delay["count"])):
    ax.text(i, r + 0.03, f"{r:.2f}%\n(n={n:,})", ha="center", va="bottom")
ax.set_ylim(0, delay["recovery_%"].max() * 1.3)
ax.set_title("Bikes reported within 6 hours are recovered much more often")
ax.set_xlabel("Time between theft and report"); ax.set_ylabel("% recovered"); ax.legend()
save("10_report_delay")


# %% 13. Categorical columns vs recovery (chi-square and Cramer's V)
# =============================================================================
# SECTION 13 - CATEGORICAL COLUMNS VS RECOVERY
# QUESTION: Since no NUMBER column predicts recovery, are any CATEGORY columns
#           (premises, bike type, offence, ...) related to it?
# Correlation only works for numbers, so for categories we use:
#   * Chi-square test -> p-value below 0.05 means the column IS related to recovery
#   * Cramer's V      -> how STRONG the relationship is (0 = none, 1 = perfect)
# NOTE: columns with hundreds of values (bike make, neighbourhood) get a higher
#       Cramer's V just because they have so many values, so we show the count too.
# =============================================================================
def cramers_v(x, y):
    """Bias-corrected Cramer's V between two category columns, plus the chi-square p-value."""
    table = pd.crosstab(x, y)                        # count of every combination
    chi2, p, _, _ = stats.chi2_contingency(table)    # chi-square test
    n = table.values.sum()
    r, k = table.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(k_c - 1, r_c - 1))), p


cat_cols = ["PRIMARY_OFFENCE", "BIKE_MAKE", "BIKE_COLOUR", "LOCATION_TYPE", HOOD,
            "PREMISES_TYPE", "BIKE_TYPE_NAME", "DIVISION", "MONTH_NAME", "DOW_NAME"]
results = []
for col in cat_cols:
    v, p = cramers_v(df[col].astype(str), df["RECOVERED"])
    results.append((col, df[col].nunique(), round(v, 3), p))
assoc = pd.DataFrame(results, columns=["column", "number_of_values", "cramers_v", "p_value"])
assoc = assoc.sort_values("cramers_v", ascending=False).reset_index(drop=True)
assoc["related_to_recovery?"] = np.where(assoc["p_value"] < 0.05, "yes", "no")
display(assoc)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(assoc["column"], assoc["cramers_v"], color="#2980b9"); ax.invert_yaxis()
ax.set_title("Which category columns are related to recovery? (Cramer's V)")
ax.set_xlabel("Cramer's V  (0 = no relationship, 1 = perfect)")
sns.despine()
save("11_cramers_v")

# Are PREMISES_TYPE and LOCATION_TYPE telling us the same thing?
v_prem_loc, _ = cramers_v(df["PREMISES_TYPE"].astype(str), df["LOCATION_TYPE"].astype(str))
print(f"Cramer's V between PREMISES_TYPE and LOCATION_TYPE: {v_prem_loc:.2f}"
      "  -> premises type is just a grouping of location type, keep only one")


# %% 14. Target leakage check
# =============================================================================
# SECTION 14 - TARGET LEAKAGE CHECK
# QUESTION: Do any columns "give away" the answer, i.e. contain information
#           that is only known AFTER the bike was found?
# PRIMARY_OFFENCE came out as the strongest column above. Looking at WHICH
# offences are recovered shows why: codes like "PROPERTY - FOUND" are recorded
# when the police FIND a bike, not when it is stolen.
# A person using our app only knows the theft details, so if we train the model
# on these columns it will score well in testing but fail in real life.
# =============================================================================
offence = df.groupby("PRIMARY_OFFENCE")["RECOVERED"].agg(recovered="sum", thefts="count")
offence["recovery_%"] = (offence["recovered"] / offence["thefts"] * 100).round(1)
display(offence.sort_values("recovered", ascending=False).head(10))

# Offence codes that describe what happened AFTER the theft (bike found, suspect caught)
after_theft = df["PRIMARY_OFFENCE"].astype(str).str.contains("FOUND|RECOVER|POSSESSION|FTC|DRUG|PROBATION")
print(f"'After-the-theft' offence codes: {after_theft.sum():,} rows ({after_theft.mean():.2%} of the data)")
print(f"...but they contain {df.loc[after_theft, 'RECOVERED'].sum()} of the "
      f"{df['RECOVERED'].sum()} recovered bikes ({df.loc[after_theft, 'RECOVERED'].sum() / df['RECOVERED'].sum():.0%})")

# What is the UNKNOWN status, really? Most UNKNOWN rows are bikes the police FOUND
# but could not match to an owner - so treating UNKNOWN as "not recovered" is risky.
unknown = df[df["STATUS"] == "UNKNOWN"]
found_share = (unknown["PRIMARY_OFFENCE"] == "PROPERTY - FOUND").mean()
print(f"\nUNKNOWN rows recorded as 'PROPERTY - FOUND': {found_share:.0%} of {len(unknown):,}"
      "  -> recommend DROPPING UNKNOWN rows in Checkpoint 2 instead of calling them 'not recovered'")

# Missing BIKE_COST is also a giveaway: found bikes have no owner to report the price
cost_missing = df.groupby("STATUS")["BIKE_COST"].apply(lambda s: s.isna().mean() * 100).round(1)
print("\n% of rows with BIKE_COST missing, by STATUS:")
display(cost_missing.to_frame("missing_%"))

fig, ax = plt.subplots(figsize=(8, 4))
cost_missing.reindex(["STOLEN", "UNKNOWN", "RECOVERED"]).plot(
    kind="bar", ax=ax, color=["#c0392b", "#7f8c8d", "#27ae60"], rot=0)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_title("BIKE_COST is missing far more often for recovered bikes")
ax.set_ylabel("% missing"); ax.set_xlabel("")
save("12_leakage_cost_missing")
print("DECISION FOR CHECKPOINT 2: drop PRIMARY_OFFENCE (or group it into theft-time types only),"
      " and fill in missing BIKE_COST without adding a 'was missing' flag.")


# %% 15. Key findings
# =============================================================================
# SECTION 15 - KEY FINDINGS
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
print(f"10. Reporting fast matters: {delay['recovery_%'].iloc[0]:.2f}% recovered when reported within 6 hours "
      f"vs {delay['recovery_%'].iloc[-1]:.2f}% after a month.")
print(f"11. TARGET LEAKAGE: 'after-the-theft' offence codes are {after_theft.mean():.1%} of rows but "
      f"{df.loc[after_theft, 'RECOVERED'].sum() / df['RECOVERED'].sum():.0%} of recoveries; "
      f"BIKE_COST is missing for {cost_missing['RECOVERED']:.0f}% of recovered bikes vs {cost_missing['STOLEN']:.0f}% of stolen.")
print("    -> drop PRIMARY_OFFENCE and do not use 'cost is missing' as a feature.")
print(f"    -> {found_share:.0%} of UNKNOWN rows are 'PROPERTY - FOUND' -> drop UNKNOWN rows rather than treating them as not recovered.")
print(f"12. PREMISES_TYPE and LOCATION_TYPE carry the same information (Cramer's V = {v_prem_loc:.2f}) -> keep one.")
