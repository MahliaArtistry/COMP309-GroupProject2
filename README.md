# COMP309 Group Project 2 – Bicycle Theft (Checkpoint 1: Data Exploration)

Goal: predict whether a stolen bike will be **recovered** (returned) using the
Toronto Police Service "Bicycle Thefts" open data.

The [four-contributor comparison summary](Reinaldo_COMP309_GroupProject2_Contribution/recovery_comparison/SUMMARY.md)
includes the metric leaders and final model decision.
[Reinaldo's recovery comparison](Reinaldo_COMP309_GroupProject2_Contribution/recovery_comparison/README.md)
contains the Spyder entry point, frozen event splits and full report.

## Files

| File | Purpose |
|---|---|
| `Bicycle_Theft_Data_Exploration.py` | Checkpoint 1 script: loads, describes and visualizes the data |
| `Bicycle_Thefts_Open_Data_*.csv` | The dataset (keep it in the same folder as the script) |
| `figures/` | Created automatically; every chart is saved here as a PNG |

## Requirements

- Python 3.9+
- `pandas`, `numpy`, `matplotlib`, `seaborn` (and `ipython` for nicer tables; optional)

```
pip install pandas numpy matplotlib seaborn ipython
```

## How to run

1. Put the CSV and the `.py` file in the **same folder**. The script finds the CSV
   automatically (it prefers a file with "bicycle" or "bike" in its name).
2. Run it either way:
   - **Spyder / VS Code:** open the file and run it (or run cell by cell – cells start with `# %%`).
   - **Terminal:** `python Bicycle_Theft_Data_Exploration.py`
3. Charts are shown on screen and saved in `figures/`.

## What the script does (sections)

1. Load the data, create the target `RECOVERED` (1 = recovered, 0 = not), keep 2014 onwards
2. Data dictionary – description, type, missing %, range of every column
3. Statistics – mean, std, quartiles
4. Target variable – class imbalance (≈1% recovered)
5. Missing data – real NaNs, hidden missing values ($0 cost, 0 coordinates, unknown make), impossible values,
   `BIKE_SPEED` mixing gears and km/h, and `PRIMARY_OFFENCE` problems
6. When thefts happen (year, month, weekday, hour)
7. Ribbon charts (premises type and bike type by year)
8. Where thefts happen (neighbourhoods, premises, map)
9. What bikes are stolen (type, cost, make, colour)
10. Recovery rate by group
11. Correlations
12. Key findings (printed summary for the slides)

## Key assumptions

- `UNKNOWN` status is treated as **not recovered** (can be revisited; the alternative is dropping those 654 rows).
- Records with theft dates before 2014 are removed (late reports).
- The incomplete latest year (2026) is left out of yearly charts.
- No cleaning is done here – problems are only identified. Fixing them is Checkpoint 2.

## Known issues to handle in Checkpoint 2 (data modelling)

- **Class imbalance:** ~1% recovered → use class weights / oversampling / undersampling.
- **Missing values:** `BIKE_MODEL` (40%), `BIKE_COLOUR` (8.7%), `BIKE_COST` (6.5%).
- **Hidden missing values:** 1,950 bikes at $0; 369 rows with 0 coordinates; unknown/other makes.
- **Outliers / errors:** 1 negative cost; 68 bikes over $10,000.
- **`BIKE_SPEED`** means gears for normal bikes but km/h for e-bikes/scooters (1,228 rows > 30).
- **`PRIMARY_OFFENCE`:** contains non-theft offences and "PROPERTY - FOUND" (463 rows, 403 with
  status UNKNOWN) → **target leakage; exclude it from model features.**
- **Duplicated reports:** 41,352 rows come from 37,173 `EVENT_UNIQUE_ID`s (several bikes per report) –
  keep related rows in the same train/test split.
- Use only information known at theft time (avoid `REPORT_*` leakage if not available when predicting).

## Next checkpoints

2. Data modelling – cleaning, encoding, scaling, feature selection, train/test split, imbalance handling
3. Model building – Logistic Regression and Decision Tree (minimum), scores, confusion matrix, ROC
4. Deployment – Flask API + pickle, simple front end, Postman tests
5. Report and Week 14 presentation. Name the zip `Bicycle_theft_Group_<Group#>_section_<section#>COMP309Project`.
