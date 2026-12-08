# Anthony – COMP309 Group Project 2: Bicycle Theft Recovery

**Goal:** predict whether a stolen bike in Toronto is **recovered** (1) or **not recovered** (0),
using the Toronto Police Service Bicycle Thefts open data.

**My part:** data modelling (cleaning, feature selection, SMOTE balancing, the feature and balancing
tests) and three models: **Random Forest, Gradient Boosting and KNN**. I also made the Folium maps.

## My model stats

Scored on the **test set: 8,123 thefts, 75 recovered**, which no model or setting choice ever saw.
Same data, split and steps as the team's combined version, so the numbers compare directly with
everyone else's models.

| Model | Settings | Test ROC AUC | CV ROC AUC (5-fold) | PR AUC | Recovered bikes in top 10% | Found | False alarms | Precision |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | 200 trees, depth 20, min leaf 20 | **0.714** | **0.702 ± 0.027** | 0.026 | **32%** | 24 of 75 | 790 | 2.9% |
| Gradient Boosting | learning rate 0.05, depth 3, 200 trees | 0.676 | 0.675 ± 0.025 | 0.023 | 25% | 19 of 75 | 803 | 2.3% |
| KNN | k = 101 | 0.586 | 0.625 ± 0.050 | 0.015 | 16% | 12 of 75 | 823 | 1.4% |

**How to read it**
- **ROC AUC:** how well the model ranks recovered bikes above the rest. 0.5 = random guessing, 1.0 = perfect.
- **CV ROC AUC:** the same score averaged over 5 rounds of cross-validation on train + validation data.
  It's steadier than a single test score.
- **Top 10%:** if police checked only the 10% of reports the model ranks highest, the share of all
  recovered bikes they'd find. Random would be 10%.
- **Found / false alarms / precision:** each model flags the 10% of thefts it ranks highest
  (cut-off set on the validation set).
- **Accuracy is not used:** always answering "not recovered" is 99% accurate but finds no bikes.

**Summary:** my **Random Forest is my best model**. It tied for the highest test ROC AUC in the team
(0.714) and found the most recovered bikes in its top 10% (32%, over 3× random). Gradient Boosting is
mid-table, and KNN is the weakest, because it struggles with many one-hot columns. With only 75
recovered bikes in the test set, gaps under about 0.02–0.05 are within noise.

**Most important Random Forest features:** report delay, year, bike cost, hour, bike speed.

![ROC curves](outputs/figures/anthony_roc_curves.png)
![Confusion matrices](outputs/figures/anthony_confusion_matrices.png)

## Data modelling

1. **Cleaning:** removed UNKNOWN-status rows (most are found bikes, not "not recovered"); fake values
   ($0 cost, 0 or 1,500 "speeds", unknown makes, 0 coordinates) become missing.
2. **Feature selection:** 14 features known when the theft is reported. Dropped `PRIMARY_OFFENCE`
   (target leakage: codes like "PROPERTY - FOUND" give away the answer), IDs, and repeated columns.
3. **Split:** 60% train / 20% validation / 20% test, **by theft event**, so bikes stolen together stay
   in the same part.
4. **Transformations:** median fill for numbers, "MISSING" for text; log + scaling for cost and report
   delay; one-hot encoding (up to 15 values per column).
5. **Balancing:** only 247 of 24,131 training bikes were recovered, so I used **SMOTE** (247 → 23,884),
   on the **training data only**. The category columns are rounded back to 0/1 so fake rows look real.

**Tests that back these choices** (5-fold cross-validation, test set not used):
- **Feature combinations:** removing bike details drops Random Forest from 0.700 to 0.608, the biggest
  drop; removing report delay drops it to 0.670. Keeping all 14 is justified.
- **Balancing:** without balancing, both models find **0%** of recovered bikes. SMOTE, class weights
  and over-sampling score about the same; under-sampling is worst.

![Feature combinations](outputs/figures/14_feature_combinations.png)
![Balancing methods](outputs/figures/15_balancing_methods.png)

## How to run

```
uv run src/Anthony_Models.py                              # my 3 models (about 2 minutes)
uv run src/Bicycle_Theft_Feature_and_Balancing_Tests.py   # feature and balancing tests (2-3 minutes)
uv run src/Bicycle_Theft_Folium_Maps.py                   # 3 Folium maps -> outputs/maps/
```

## Files

| File | What it is |
|---|---|
| `src/Anthony_Models.py` | My three models: tuning, cross-validation, test scores and charts |
| `src/team_modelling.py` | Data-modelling steps: cleaning, event-grouped split, preprocessing, SMOTE |
| `src/Bicycle_Theft_Feature_and_Balancing_Tests.py` | Feature-combination and balancing-method tests |
| `src/Bicycle_Theft_Folium_Maps.py` | Heatmap, recovered bikes and neighbourhood maps |
| `outputs/anthony_scores.csv`, `outputs/anthony_results.json` | My model scores |
| `outputs/figures/` | ROC curves, confusion matrices, feature importance, test charts |
| `outputs/maps/` | The Folium maps (double-click to open) |
| `data/` | Toronto Police Bicycle Thefts dataset |
