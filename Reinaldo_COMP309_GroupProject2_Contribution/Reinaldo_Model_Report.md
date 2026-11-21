# Bicycle Theft Recovery Prediction — Reinaldo

## Objective and actual conclusion
Predict whether a stolen bicycle is recorded as RECOVERED (1) or STOLEN / not recovered (0), using information assumed available at the initial theft report. This is a retrospective college experiment. **The models are not established as suitable for deployment.**

The model selected before testing was **Random Forest**, based on validation average precision (AP = 0.02932). Its final test AP is **0.04407**, compared with test recovery prevalence **0.00923** (4.77 times prevalence). Its precision is 8.24% and recall is 9.33%. These figures, the false alarms, and the small recovered sample must be considered together. A ranking gain does not mean reliable individual predictions.

## Dataset and exploration
- Original file: `Bicycle_Thefts_Open_Data_-8919999175893776292.csv`; **41,411 records and 35 columns**.
- Original status counts: 40,350 STOLEN, 407 RECOVERED and 654 UNKNOWN. All 654 records outside the two binary labels are excluded, leaving **40,757 records** and **0.999% recovered**.
- 37,224 unique events in the original CSV; 4,187 rows repeat a previous event ID. Binary data contains 36,713 events, including 52 events with both target labels. Repeated event IDs can represent different bicycles; they are retained with their original labels, never split across partitions.
- BIKE_MODEL is 40.19% missing, BIKE_COLOUR 8.67%, BIKE_COST 6.46%, and BIKE_SPEED 3.84%. Full missing values, dtypes, numeric statistics and categorical frequencies are in `exploration/`.
- Fixed cleaning rules turn 1 negative costs and 421 speeds outside 0–40 into missing values. The 40-gear limit is an explicit practical assumption, not verified metadata. Zero speeds and high nonnegative costs are retained. Occurrence years range from 1975 to 2026; unusual old dates and changing annual recovery rates require caution.
- `PRIMARY_OFFENCE` contains PROPERTY - FOUND and PROPERTY - RECOVERED. It is excluded as potential outcome leakage. `Reinaldo_Exploration.py` was not present; the existing `Reinaldo_LogisticRegression.py` supplied a useful starting pattern for pipelines and event-aware evaluation. Original files are preserved.

## Preprocessing and leakage control
Numeric inputs: OCC_YEAR, OCC_HOUR, BIKE_COST, BIKE_SPEED. Categorical inputs: OCC_MONTH, OCC_DOW, BIKE_TYPE, BIKE_COLOUR, LOCATION_TYPE, PREMISES_TYPE, NEIGHBOURHOOD_158. Numeric missing values use the training median and standard scaling. Categorical missing values use a Missing category; one-hot encoding groups levels appearing fewer than 20 times in training. Previously unseen categories are ignored. Every candidate has its own scikit-learn Pipeline fitted only on training data. The deterministic cleaning rules use no fitted statistics.

STATUS, OBJECTID and EVENT_UNIQUE_ID are not inputs. Event ID is used only to group records. PRIMARY_OFFENCE and all REPORT_* fields are conservatively excluded because their timing is not established. Raw dates, redundant geographic codes/coordinates and high-cardinality bike make/model text are omitted. The `exploration/feature_decisions.csv` file explains all 35 columns. Location descriptions and neighbourhood are assumed to describe the theft at initial reporting; public snapshot data cannot prove that they were never revised.

## Shared partitions and selection
Seed 42 assigns approximately 60% / 20% / 20% of **events** to training, validation and testing. Event stratification uses whether an event contains any recovered bicycle; each bicycle keeps its own target. Row percentages can therefore differ slightly. Each part contains both classes, and assertions verify zero event overlap.

| partition | rows | events | recovered | prevalence |
| --- | --- | --- | --- | --- |
| train | 24480 | 22027 | 253 | 0.0103 |
| validation | 8154 | 7343 | 79 | 0.0097 |
| test | 8123 | 7343 | 75 | 0.0092 |

Thirteen experiments (one baseline and twelve candidates) compare two small settings per algorithm with and without class weighting. Hyperparameters and the overall recommended family are selected by **validation AP**, with validation ROC-AUC as a tie-breaker. Each selected learned model's threshold maximizes **validation F1** (higher threshold breaks ties); the majority baseline stays at 0.5. All choices are written to `selection_frozen.json` before any test predictions. Models remain fitted on the original training partition so that the validated score scales and thresholds do not change. The final test is evaluated once per selected family; no test data are used to tune or refit.

## Class imbalance and algorithms
The majority baseline predicts not recovered for everyone. Logistic Regression models a linear decision score, the entropy Decision Tree uses information gain, and Random Forest averages 150 trees. Weighted candidates use `class_weight="balanced"`, calculated from training labels only. Unweighted candidates are retained as controls; validation AP decides which strategy survives. Class weighting raises the training penalty for missed recoveries without duplicating records. Random oversampling and SMOTE are not needed for this comparison. Synthetic interpolation of one-hot categories would also need extra care. **Training, validation and test records are never resampled.**

Selected settings:
- **Majority Baseline:** `{"strategy": "most_frequent"}`; validation AP 0.00969.
- **Logistic Regression:** `{"C": 1.0, "class_weight": null}`; validation AP 0.01542.
- **Decision Tree:** `{"criterion": "entropy", "max_depth": 4, "min_samples_leaf": 30, "class_weight": "balanced"}`; validation AP 0.02855.
- **Random Forest:** `{"n_estimators": 150, "max_depth": null, "min_samples_leaf": 5, "class_weight": "balanced"}`; validation AP 0.02932.

## Final untouched-test results
All metrics below are measured by the executable analysis. Precision, recall and F1 refer to RECOVERED. AP is scikit-learn's non-interpolated average precision, not trapezoidal PR area. ROC-AUC and AP use continuous scores and are independent of the classification threshold.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC_AUC | Average_Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority Baseline | 0.5000 | 0.9908 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0092 |
| Logistic Regression | 0.0348 | 0.9564 | 0.0173 | 0.0667 | 0.0275 | 0.6015 | 0.0133 |
| Decision Tree | 0.8045 | 0.9444 | 0.0523 | 0.2933 | 0.0887 | 0.6428 | 0.0376 |
| Random Forest | 0.5342 | 0.9820 | 0.0824 | 0.0933 | 0.0875 | 0.6671 | 0.0441 |

At the standard threshold 0.5:

| Model | Precision | Recall | F1 | FP | TP |
| --- | --- | --- | --- | --- | --- |
| Majority Baseline | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| Logistic Regression | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| Decision Tree | 0.0169 | 0.5600 | 0.0328 | 2441 | 42 |
| Random Forest | 0.0752 | 0.1333 | 0.0962 | 123 | 10 |

Accuracy is misleading: always predicting not recovered obtains **99.08% accuracy** while finding zero recovered bicycles. A no-skill constant score has ROC-AUC 0.5 and AP equal to the test recovery prevalence (0.923%). Models should be assessed using AP, precision, recall, F1 and the confusion matrices, alongside the cost of false alarms.

For the validation-selected Random Forest, the final confusion matrix has **TN=7,970, FP=78, FN=68, TP=7**. This means 7 of 75 recorded recoveries were found, with 78 false recovered predictions. Threshold tuning is exploratory and can overfit a small validation sample.

## Recommendation, limitations and future work
Use **Random Forest as the candidate for further research**, because it had the best validation AP among the tested families. Do not choose a different model after inspecting test results. If another model has a better test metric, that is a held-out observation, not a new selection step. The previous supplied Logistic Regression score used different partitions/features, so this is not a controlled improvement claim over that run.

Only 75 recovered bicycles are in the test set, and bicycles within events are correlated. There is one fixed split, no uncertainty interval or repeated group cross-validation, and a small search; results may vary on another split. STOLEN is a snapshot label, not proof a bicycle will never be recovered. Different follow-up durations, recent cases with incomplete follow-up, UNKNOWN exclusions, reporting practices, historical drift, and possible feature revisions limit validity. The dataset does not measure causal effects or prove fair performance across locations. Impurity importances favor features with many possible splits and are descriptive, not causal evidence.

Next steps are time-ordered testing with event separation and a fixed recovery follow-up window, repeated group-aware validation, external validation, better quality-controlled initial-report features, calibration on separate data, and thresholds chosen against a stated operational cost/capacity. Current evidence does not establish an acceptable precision/recall trade-off or real-world reliability. No deployment model is serialized; the code, frozen settings and predictions allow reproduction without presenting this experiment as production ready.

## Figures and audit files
`figures/` contains class distribution, missing values, one count/normalized confusion-matrix figure per family, combined ROC and precision-recall curves, six-metric comparison bars, and grouped tree/forest importance plots. Full classification reports are in `classification_reports/`. `model_comparison.csv`, `default_threshold_comparison.csv`, `validation_candidates.csv`, `split_assignments.csv`, `test_predictions.csv` and `run_metadata.json` preserve the results and decisions. Original source-file hashes are verified after execution.

## Short presentation script
“My contribution was an independent, reproducible comparison of bicycle recovery models. I inspected 41,411 records and excluded 654 unknown outcomes. Only about one percent of bicycles were recorded as recovered, so accuracy alone was misleading. I kept each police event in one partition and fitted preprocessing on training data only. I compared a majority baseline, Logistic Regression, an entropy Decision Tree and Random Forest, including unweighted and class-weighted settings. I selected settings using validation average precision and thresholds using validation F1. The chosen Random Forest achieved test AP 0.0441, precision 8.24%, and recall 9.33%. I will show the precision-recall curve and confusion matrix to explain the false alarms and missed recoveries. These results support further investigation, not deployment.”

<!-- REINALDO_MAPS_START -->
## Interactive geographic visualization with Folium

The separate `Reinaldo_Folium_Maps.py` script uses `LAT_WGS84` and `LONG_WGS84` from the same original CSV. It is descriptive exploration of the complete source snapshot, independent of model training, thresholds and testing. The previous Python files, machine-learning results, predictions and eleven PNG charts remain unchanged.

**Coordinate validation.** Values are converted to numeric and checked for missing/non-numeric values, non-finite numbers, world latitude/longitude ranges, zero coordinates and a broad Toronto plausibility box (latitude 43.55–43.9, longitude -79.65–-79.1). This box is not an exact city-boundary polygon. Of 41,411 source records, **369 are excluded**, all with (0, 0); there are no missing/non-numeric/non-finite values in this file. **41,042 records remain: 40,002 STOLEN, 402 RECOVERED and 638 UNKNOWN.** Excluded records comprise 348 STOLEN, 5 RECOVERED and 16 UNKNOWN. These geographic exclusions do not change the existing classification dataset or scores.

**Bicycle Theft Heatmap.** `maps/bicycle_theft_heatmap.html` includes every valid record, including UNKNOWN because its purpose is reported-theft distribution. Identical public coordinates are grouped into **7,489 locations**, weighted by record counts. There is no sampling. HeatMap smoothing provides relative density; colour depends on zoom, radius and smoothing and is not an absolute risk scale. Each bicycle row contributes once; multiple bicycles from one police event can contribute several records.

**Recovery Status Map.** `maps/recovery_status_map.html` displays **40,404 STOLEN/RECOVERED records** in separate red and teal layers. The 638 valid UNKNOWN records are omitted only from this status comparison. Fixed 0.005° cells (about 0.56 km north-south × 0.40 km east-west near Toronto) reduce the display to **2,124 status/cell markers**. MarkerCluster combines nearby cells while zoomed out. Its custom labels sum bicycle record counts, rather than counting cells. Clicking a cell shows its status and count. Cell markers appear at cell centres, not exact addresses. Both status layers can be toggled; no class balancing or sampling is applied.

**Interpretation.** Using the source's neighbourhood labels after coordinate filtering, the three largest reported-record counts are Yonge-Bay Corridor (170): 2,479; Downtown Yonge East (168): 1,880; St Lawrence-East Bayfront-The Islands (166): 1,581. These are descriptive counts for this snapshot. STOLEN dominates the status map because recorded recovery is rare. RECOVERED points show the **theft occurrence locations of records marked recovered**, not necessarily where police found the bicycles. Neither concentrations nor recovered-marker counts establish higher theft risk or a higher probability of recovery. Bicycle exposure, parking/use, reporting practices, years covered and outcome follow-up differ; no exposure denominator or causal analysis is available.

**Privacy and source caveat.** [Toronto Police Service's official bicycle-theft layer documentation](https://services.arcgis.com/S9th0jAJ7bqgIRjw/ArcGIS/rest/services/Bicycle_Thefts_Open_Data/FeatureServer/0) explains that locations are deliberately moved to nearby road intersections to protect privacy. They are approximate and must not be attributed to a specific address or person. Aggregation adds further display generalization. [Folium HeatMap](https://python-visualization.github.io/folium/latest/user_guide/plugins/heatmap.html) and [MarkerCluster](https://python-visualization.github.io/folium/latest/user_guide/plugins/marker_cluster.html) documentation describe the mapping tools used.

**Presentation and reproduction.** Open `maps/index.html` in a browser. The two `*_presentation.png` images are representative static grid summaries without a street basemap, not screenshots of the interactive maps. Each status PNG panel has its own labelled count scale. HTML maps need internet for Leaflet/plugin assets and basemap tiles; PNG summaries work offline. Run the map script using the existing comp309 interpreter. It writes an audit summary, rejected-coordinate rows and aggregate count CSVs, checks count conservation and verifies the included dataset hash. No model is refitted. If the original analysis script later regenerates this report, rerun the map script to restore this section.

**Basemap repair.** The former `tile.openstreetmap.org` raster layer displayed HTTP 403 Access Blocked in Microsoft Edge when opened as a local file. It has been replaced with **OpenFreeMap Positron**, using the provider's documented MapLibre/Leaflet integration. [OpenFreeMap](https://openfreemap.org/) permits public-instance use without registration or API keys, with visible OpenMapTiles/OpenStreetMap attribution. [CARTO's current terms](https://www.carto.com/legal/basemap-terms/) require a key, so keyless CARTO was not used. No request headers are spoofed, and no proxies or access-control workarounds are used. The basemap needs internet and WebGL; the provider offers no uptime guarantee. All original map counts, heat weights, overlay colours, cluster behaviour, legends and privacy notices are retained.

**Short map presentation script.** “I added two Folium maps to my independent contribution. I removed 369 invalid zero-coordinate records. The heatmap uses all 41,042 valid bicycle records. The status map separates stolen and recovered records, using grid aggregation and weighted clusters to keep the display responsive. Police locations are approximate and privacy-protected. These maps describe reported records; they do not directly measure theft risk or the chance of recovery.”
<!-- REINALDO_MAPS_END -->
