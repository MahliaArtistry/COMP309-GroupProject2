# Toronto Bicycle Theft — Will a Stolen Bike Be Recovered?

COMP309 Group Project #2 · clean, leak-free pipeline (`pipeline/` folder; called `clean/` before 8 Dec 2026)

All numbers below come from the official run (run 2). Each step's findings are in `outputs/tables/NN_key_findings.txt`.

---

## Executive summary

| | |
|---|---|
| **Problem** | Police and the public want to know how likely a stolen bike is to be recovered, and where thefts happen, so they can take precautions. |
| **Data** | Toronto Police "Bicycle Thefts" open data: 41,411 records, 35 columns, to September 2026. We use whole months only (**Jan 2014 – Aug 2026**): **39,559 victim theft reports, 290 recovered (0.73%)**. |
| **Key finding 1** | Recovery is **rare** and **hard to predict**. The facts that bring bikes back (serial numbers, GPS trackers, police finds) are not in the data. No number column correlates with recovery above \|r\| = 0.03. |
| **Key finding 2** | The data contains records where **the police already had the bike** (found/seized: 57% "recovered"; police-initiated: 11.5%). They **leak the answer**. Earlier team models kept them and scored ROC-AUC 0.67–0.71. Removed, the honest score is lower. |
| **Model A — recovery (required classifier)** | **Logistic Regression** (class weights, calibrated). Test ROC-AUC **0.632** (95%: 0.557–0.703); forward in time **0.645**. It sorts reports into tiers: **High-tier bikes were recovered 1.8× more often than average**, Low-tier 0.7×. |
| **Model B — theft hotspots (extra)** | **Poisson regression** forecasting next month's thefts per neighbourhood. The 10% of neighbourhoods it flags held **52% of all thefts** on the sealed test months (random: 10%). |
| **Deployment** | Flask API + **10-tab web dashboard** (charts, map, live prediction, hotspots, team & leakage comparison) + Postman (9 requests with tests). **All 7,838 test bikes** sent through the API get exactly the answer the evaluation reported. |
| **Advice for users** | **Report the same day** (0.98% recovered vs 0.39% when reported after 30+ days). Take extra care downtown, in summer, and on weekdays 5–7 pm. |

---

## 1. Overview of the solution

```
raw CSV ─► 1 explore ─► 2 clean (silver) ─► 3 data warehouse (SQLite) ─► 4 split 80/20
        ─► 5 choose features ─► 6 build + tune models ─► FREEZE choice
        ─► 7 open test once ─► 8 hotspot model ─► 9 verify ─► Flask API + dashboard + Postman
```

| Folder / file | What it is |
|---|---|
| `01_exploration.py` … `09_verify.py` | The 9 pipeline steps (Python scripts with `# %%` cells) |
| `common.py` | Shared settings, cleaning functions, feature groups, helpers |
| `run_all.py` | Runs steps 1–9 in order (about 25 minutes) |
| `predict.py` | Command-line prediction for one report |
| `extra_learning_curve.py` | Would more data help? (training data only) |
| `extra_leak_check.py` | Proof of the leak: our own models with and without the found / police rows |
| `api/` | Flask API, web dashboard, Postman collection, test-data client ([api/README.md](api/README.md)) |
| `outputs/` | Everything the pipeline creates: `figures/`, `tables/`, `maps/`, `data/`, `warehouse/`, `model/` |
| `history/` | Record of the first run (section 11) |

**How to run**

```
cd pipeline
uv run run_all.py          # steps 1-9 (outputs/ is already included, so this is optional)
uv run api/app.py          # open http://127.0.0.1:5000 for the React app (/classic = HTML dashboard)
uv run api/test_client.py  # (second terminal) send test bikes to the API
```

`uv` reads `pipeline/pyproject.toml`, which pins the versions of the official run. The saved models only load with
scikit-learn 1.7.2. The React front end lives in `../client/` (`npm install && npm run build` after changing it).

**Tools:** Python 3.13, pandas, numpy, scikit-learn 1.7, imbalanced-learn, scipy, matplotlib, folium, Flask, SQLite, React (Vite, Recharts, Leaflet), Postman.

---

## 2. Data exploration (step 1)

| Task the assignment asks for | What we did | Output |
|---|---|---|
| Describe every column (type, range, values) | A data dictionary for all 35 columns: type, missing %, unique values, examples, min/max | `tables/01_data_dictionary.csv` |
| Statistics (means, averages) | Describe tables for the numbers, plus counts for the categories | `tables/01_statistics_numbers.csv` |
| Target | `STATUS`: 40,350 stolen, 407 recovered (0.98%), 654 unknown | `figures/01_target_status.png` |
| Missing data | **Visible** blanks, and **hidden** ones: cost $0 (1,952), colour "UNK", "UNKNOWN" brands, 0,0 coordinates | `tables/01_missing_values.csv`, `figures/01_missing_values.png` |
| Correlations | Correlation matrix of the numbers; recovery rate (95% intervals) by year, premises, bike type, cost, report delay | `figures/01_correlations.png`, `tables/01_recovery_by_*.csv` |
| Graphs | When (month, weekday, hour), where, bikes, recovery rates | `figures/01_when.png`, `01_where.png`, `01_bikes.png`, `01_recovery_rates.png` |
| Map | Folium: heat map of thefts, neighbourhood circles, recovered bikes | `maps/01_thefts_and_recoveries.html` |

**What exploration revealed**

| Finding | Why it matters |
|---|---|
| Found/seized records are 57% "recovered", police-initiated 11.5%, victim theft reports 0.73% | Those records leak the answer and are removed (section 3.2) |
| Blank or $0 cost: 1.64% recovered, about double any priced band | Cost is probably filled in after the bike is found, so **no "cost missing" flag** |
| Same-day reports 0.98% recovered vs 0.39% after 30+ days | Report delay is a real, legitimate signal |
| Recovery fell from 0.97% (2014–18) to 0.44% (2022+) | Year is kept; models are tested forward in time |
| Thefts peak in July (6,181) and are lowest in February (963); spikes at 00:00 and 12:00 | The spikes are default times when the owner did not know |
| Most thefts downtown (Yonge-Bay Corridor 2,463) and "Outside" (29%) | Location matters for **where** thefts happen (model B) |
| Bike cost: mean $1,017, median $700, very skewed | Log scale |

---

## 3. Data modelling (steps 2–5)

### 3.1 Row cleaning: every removed row keeps a written reason (`tables/02_row_funnel.csv`)

| Rule (in order) | Removed | Rows left | Recovered left | Why |
|---|---|---|---|---|
| Raw police file | — | 41,411 | 407 | |
| Theft before 2014 | 59 | 41,352 | 406 | Earlier years are only a few late reports |
| Incomplete last month (Sept 2026) | 218 | 41,134 | 406 | The file ends mid-month: late reports missing, too little time to be recovered |
| Outcome UNKNOWN | 651 | 40,483 | 406 | No answer to learn from (mostly found property) |
| **LEAK:** found / seized property | 136 | 40,347 | 328 | The police already had the bike |
| **LEAK:** police-initiated record | 292 | 40,055 | 294 | Bike found through arrests or searches |
| Exact duplicate row | 496 | **39,559** | **290** | The same bike entered twice |

### 3.2 Data leakage: what we removed and why

A **leak** is information the model would not have in real use that gives away the answer.

| Leak | Effect if kept | Our fix |
|---|---|---|
| Found/seized and police-initiated rows | Inflates test ROC-AUC by about 0.07–0.09 | Rows removed (step 2); re-checked by the warehouse and step 9 |
| `PRIMARY_OFFENCE` as a feature | Reveals the record type | Never a feature |
| "Cost is missing" flag | Blank cost: 3.06% recovered vs 0.63% | Not created |
| Same police report in train **and** test | The model recognises "sibling" bikes (212 near-identical pairs exist) | Split **grouped by report** |
| Preprocessing fitted on all data | Test information leaks into scaling and encoding | Everything **inside the pipeline**, fitted per fold |
| Choosing the model on the test | Optimistic score | Choice **frozen before** the test is opened |

### 3.3 Column cleaning and transformations

| Column | Problem | Transformation |
|---|---|---|
| `BIKE_MAKE` | 1,270 spellings ("GI"/"GIANT", "NITROUS"/"NITROUS 24") | Merged into **1,149 brands** (18,362 bikes merged) → `data/make_map.csv` |
| `BIKE_COLOUR` | 260 codes like "BLKRED" | 24 main colours + `MULTI_COLOUR` flag |
| `BIKE_COST` | $0 / blank, typing errors | $0 → missing, capped at $15,000, **log(1 + x)** |
| `BIKE_SPEED` | Gears **or** km/h for e-bikes | `BIKE_GEARS` (≤ 30) + `SPEED_IS_KMH` flag |
| `OCC_HOUR` | 23:00 and 00:00 are close in time but far apart as numbers | Hour on a circle: `HOUR_SIN`, `HOUR_COS` |
| `OCC_DATE`, `REPORT_DATE` | The delay is not a column | Days between them → log(1 + days) |
| Coordinates | 0,0 placeholders | Outside Toronto → missing; plus `KM_FROM_DOWNTOWN` |
| `NEIGHBOURHOOD_158` | 158 values, few recoveries each | **Theft density** (log of thefts there in the training fold) + smoothed **target encoding** (cross-fitted) |
| Missing values | Categories / numbers | Own "missing" category / training median |
| Categories → numbers | | One-hot; values seen fewer than 30 times → "infrequent" |
| Standardisation | Different scales | (x − mean) / sd from training rows |

20 features → **164 model columns** (`tables/04_transformations.csv`, `04_encoded_width.csv`, `04_standardisation.csv`).

### 3.4 Data warehouse (step 3): `outputs/warehouse/bike_theft.db`

| Layer | Tables |
|---|---|
| Bronze | `bronze_thefts`: the raw file (41,411 rows) |
| Silver | `silver_thefts`: every row cleaned, with `IN_SCOPE` and `EXCLUSION_REASON` |
| Gold (star schema) | `fact_theft` + `dim_date` (4,631), `dim_location` (2,844), `dim_bike_make` (1,249), `dim_bike_type` (13), `dim_record_type` (3) |
| Model view | `vw_model_dataset`: 39,559 rows, 290 recovered, no leaky columns (the only thing the models read) |
| Quality | `dq_results`: **18 of 18 checks pass** (13 critical, including 3 leak checks) |

### 3.5 Train / test split (step 4)

| | |
|---|---|
| Method | 80% / 20%, **grouped by police report**, stratified (same recovery rate both sides) |
| Train | **31,721 bikes (235 recovered)** |
| Test | **7,838 bikes (55 recovered)**, sealed until step 7 |
| Choices inside the training data | Grouped cross-validation, 5 folds × 3 repeats |

### 3.6 Feature selection (step 5): training data only

| Check | Method |
|---|---|
| Every raw column | Written decision for all 35 columns: 17 used (some derived), 17 not used, 1 target (`tables/05_column_decisions.csv`) |
| One feature at a time | Chi-square, Mann-Whitney U, mutual information. Significant (p < 0.05): bike make, year, cost, location type, report delay, km from downtown, month, bike type, multi-colour, premises. |
| Groups | Full model vs the model without each group; Logistic Regression and Random Forest; grouped CV **and** forward in time |
| Rule | Drop a group only if removing it improves ROC-AUC in **all 4** tests |

| Group | Features | ROC-AUC gained (LR / RF, grouped CV) | Decision |
|---|---|---|---|
| Bike | type, make, colour, cost, gears, km/h flag, multi-colour | +0.053 / +0.072 | ✅ Keep (strongest) |
| Report | days until reported | +0.013 / +0.015 (helped in all 4) | ✅ Keep |
| Year | `OCC_YEAR` | +0.016 / +0.014 | ✅ Keep |
| Area | theft density, km from downtown, premises type | +0.004 / +0.023 (forward +0.007 / +0.030) | ✅ Keep |
| Time | month, weekday, hour | −0.007 / −0.012 (mixed) | ✅ Keep (not harmful in all 4) |
| Place | location type, division, neighbourhood rate, lat/long | −0.009 / −0.010 (forward RF +0.018) | ✅ Keep (not harmful in all 4) |

Final: **20 features** (`data/features.json`, `tables/05_group_contribution.csv`).

### 3.7 Imbalanced classes (step 6)

Only 0.73% of bikes are recovered. With no handling, the models flag **0%** of bikes at the usual 0.5 cut-off.

| Strategy (inside each training fold only) | How it works | CV ROC-AUC (LR / RF) |
|---|---|---|
| Nothing | — | 0.647 / 0.629, but finds 0% of recoveries at 0.5 |
| **Class weights ✅ chosen** | Each recovered bike counts about 135× more | **0.638 / 0.649** (best average, 0.644) |
| Random under-sampling | Drop most non-recovered bikes | 0.642 / 0.621 |
| Random over-sampling | Copy recovered bikes | 0.634 / 0.648 |
| SMOTE | Synthetic recovered bikes | 0.629 / 0.621 |

Also: stratified split; metrics that suit rare classes (not accuracy); **calibration** afterwards, so the inflated scores become realistic percentages.

---

## 4. Predictive model building (step 6)

| Model | Tuned (GridSearchCV, grouped CV, training only) | Best setting | CV ROC-AUC (5×3) |
|---|---|---|---|
| Logistic Regression | C | C = 0.01 | **0.643** (SE 0.008) |
| Decision Tree | criterion × depth × min leaf (24 combinations) | entropy, depth 12, leaf 100 | 0.542 (SE 0.012) |
| Random Forest (300 trees) | depth × min leaf (9 combinations) | depth 8, leaf 30 | **0.648** (SE 0.008) |
| Baseline | Always "not recovered" | — | 0.500 |

**Selection rule (frozen before the test):** highest mean ROC-AUC; if a **simpler** model is within one standard error of the best, the simpler one wins. Random Forest was best (0.648), and Logistic Regression (0.643) is within one SE, so **Logistic Regression was chosen**. It is simpler, easier to explain, and less likely to overfit. The choice, settings, tier cut-offs and data fingerprint were saved in `data/frozen_selection.json` **before** step 7 could run.

**Calibration:** sigmoid calibration, so that "1.5%" means about 1.5% (training out-of-fold: predicted 0.74% vs actual 0.74%). Users see a **tier**: High = top 10% of reports, Medium = next 20%, Low = the rest.

---

## 5. Model scoring and evaluation (step 7): test set opened once

**Why not accuracy:** the baseline "always not recovered" is **99.3% accurate** and finds **0 of 55** recovered bikes.

| Model (final features) | Test ROC-AUC | Avg precision | Recovered in top 10% | Forward in time (2014–22 → 2023–26) |
|---|---|---|---|---|
| Baseline | 0.500 | 0.007 | — | — |
| Decision Tree | 0.568 | 0.009 | 16% | 0.492 |
| Random Forest | 0.614 | 0.051 | 20% | 0.605 |
| **Logistic Regression (chosen)** | **0.632** (95%: 0.557–0.703) | 0.013 (1.9× random) | **20%** | **0.645** |

Differences between models are **within the noise** (e.g. LR − RF = +0.018, 95% −0.039 to +0.078; `tables/07_paired_differences.csv`).

**Confusion matrix** (chosen model, flagging the top 10% with the frozen cut-off):

| | Predicted: not recovered | Predicted: recovered (flagged) |
|---|---|---|
| **Actually not recovered** | 6,973 | 810 (false alarms) |
| **Actually recovered** | 43 (missed) | **12 (found)** |

Accuracy 89.1% · precision 1.5% · recall 22% · F1 0.027.

**Tiers on the test bikes (what a user sees):**

| Tier | Bikes | Recovered | Rate | vs average |
|---|---|---|---|---|
| **High** (top 10%) | 956 | 12 | **1.26%** | **1.8×** |
| Medium (next 20%) | 1,471 | 17 | 1.16% | 1.6× |
| Low (rest) | 5,411 | 26 | 0.48% | 0.7× |

**Calibration:** predicted average 0.75% vs actual 0.70%. The Brier score (0.00696) is only slightly better than giving everyone the average (0.00697), so individual percentages are weak and **the tiers are the useful output**.

**What drives predictions** (permutation importance on the test): year, bike make, report delay, month, police division.

**Learning curve** (`extra_learning_curve.py`, training data only):

| Share of training data | Bikes | Recovered | CV ROC-AUC |
|---|---|---|---|
| 25% | 6,343 | 48 | 0.608 |
| 50% | 12,691 | 93 | 0.633 |
| 75% | 19,044 | 137 | 0.636 |
| 100% | 25,377 | 188 | 0.645 |

The curve still rises slowly (+0.009 for the last 25%), so retraining on all bikes might add about 0.01.

**Recommendation:** Logistic Regression with calibration, used through its **tiers** as a tool for prioritising cases, not as a yes/no promise.

Charts: `figures/07_roc_pr_curves.png`, `07_confusion_matrices.png`, `07_calibration_and_tiers.png`, `07_forward_in_time.png`, `07_feature_importance.png`, `extra_learning_curve.png`. Map: `maps/07_predicted_chance.html`.

---

## 6. Model deployment (`api/`)

| Requirement | How |
|---|---|
| Flask API | `api/app.py`: `POST /api/predict`, `GET /api/health`, `/api/model`, `/api/options`, `/api/hotspots`, `/api/when`, `/maps/...` |
| Pickle serialisation / deserialisation | Step 7 saves `model/model.pkl` with `pickle.dump`; the API loads it with `pickle.load` **only after its SHA-256 fingerprint matches** |
| Front end | **Web dashboard** at `/` with 10 tabs (section 6.1); a simple one-page version at `/simple` |
| Postman | `api/postman/Bicycle_Theft_Clean_API.postman_collection.json`: 9 requests with automatic tests (including bad input → HTTP 400). Request 9 runs 20 unseen test bikes from `api/postman/test_bikes_data.json`. |
| Tested with **unseen test data** | The deployed model is trained on the **31,721 training bikes only**. `api/test_client.py` sent all **7,838 test bikes**: **all HTTP 200**, **7,838 / 7,838 identical** to the step 7 evaluation, API ROC-AUC **0.632**, 4 / 4 bad inputs refused. |
| Input safety | Allowed fields only; type and range checks; 32 KB limit; only our own files are served |

**A bug our test client caught:** rows read from the SQLite warehouse store a blank text value as `None`, but a new report's blank arrives as `NaN`. The encoders treat these differently, so at first 1,898 of 7,838 test bikes got a slightly different answer from the API. `predict.py` now gives blanks the same form as in training. After the fix, all 7,838 match exactly. The trained model and its scores were not affected.

### 6.1 The dashboard

Our own HTML, CSS and JavaScript with hand-built SVG charts (`api/static/charts.js`) and a Leaflet map. Every number comes from the pipeline's outputs through `/api/dashboard/<part>` (`api/dashboard_data.py`); nothing is retrained when it starts. Each chart has a **"Show as table"** view and hover details.

| Tab | What it shows |
|---|---|
| **Overview** | Key numbers; why found / police records were removed; the cleaning funnel (41,411 → 39,559 rows) |
| **When** | Thefts by year, month, weekday, hour, and an hour × weekday heat map |
| **Where** | Top neighbourhoods, premises and location types |
| **Map** | All 39,226 thefts with coordinates; recovered bikes in orange; year filter |
| **Bikes** | Bike types, cost bands, cleaned brands, colours |
| **Recovery** | Recovery rate with 95% ranges by report delay, cost, premises, bike type and year |
| **Models** | Test scores, ROC curves, confusion matrix, tiers, calibration, cross-validation, feature importance, learning curve, imbalance methods |
| **Team & leakage** | Every member's honest vs leaky score, our leak test, types of leakage per person, leaky rows each pipeline keeps, who contributed what |
| **Predict** | Live form → chance of recovery, times the average bike, High / Medium / Low priority (calls `POST /api/predict`) |
| **Hotspots** | Next month's forecast per neighbourhood, top 15, riskiest hours, searchable table |

The team scores on the Team & leakage tab come from the team's shared benchmark (7 Dec 2026) and are stored with their sources in `api/team_results.json`. If a member re-runs their model, update that file and restart the server.

**Display-only fix:** the police colour codes DGR and LGR are shown as "dark grey" and "light grey". The cleaning step keeps them as their own codes; the model's inputs were not changed.

---

## 7. Innovation: what we added beyond the brief

| Addition | Result |
|---|---|
| **Model B: theft hotspot forecast** (step 8) | One row = neighbourhood × month (158 × 152), 39,374 theft reports; every feature uses **only earlier months**. Train 2015–20 → choose on 2021–22 → freeze → test 2023 – Aug 2026 (44 months) once. **Poisson regression: flagged 10% of neighbourhoods hold 52% of thefts** (best possible 61%), average error 0.88 thefts. It beats "same as last month" by +6.3 points and "same month last year" by +7.3 (both significant). |
| "When" analysis | Riskiest: Wed 6 pm (2.0× the average hour), Fri 6 pm (1.8×), Tue 5 pm (1.7×). The pattern held in 2023+ (correlation 0.89). |
| Data warehouse | Bronze/silver/gold star schema, 18 data-quality checks |
| Leak audit and proof | Measured how much each leak inflated the earlier team scores. `extra_leak_check.py` adds the found / police rows back to **our own** training data: Random Forest CV ROC-AUC rises **0.648 → 0.733** (the team's number), Logistic Regression 0.643 → 0.691. Scored on real thefts only, most of the gain disappears (0.667 / 0.641). |
| Web dashboard | 10 tabs of our own SVG charts, a Leaflet map, live prediction and a team & leakage comparison (section 6.1) |
| Test lock + verification | Tests cannot run without a frozen choice; step 9 re-checks **23 rules (all pass)** |
| Fingerprints | SHA-256 of raw data, split, frozen choices, models and every output (`outputs/SHA256SUMS.txt`) |
| Folium maps | `maps/01_thefts_and_recoveries.html`, `07_predicted_chance.html`, `08_hotspot_forecast.html` |

---

## 8. Assumptions and constraints

| Assumption / constraint | Detail |
|---|---|
| Dataset version | The brief describes 2014–2018. We downloaded the current file (to Sept 2026) and used whole months, Jan 2014 – Aug 2026. |
| "Recovered" | `STATUS = RECOVERED` at download time |
| Only facts known when the theft is reported | Nothing that happens afterwards |
| Locations are approximate | Police offset them to the nearest intersection |
| Judgement calls | Cost cap $15,000; gears ≤ 30; rare categories (< 30) grouped; tiers at 10% / 20% |
| Reproducible | Fixed seed 42; same raw file fingerprint for every step |

## 9. Limitations

| Limitation | Effect |
|---|---|
| Recovery is rare (0.73%), and its real causes are not in the data | Ceiling around 0.63–0.65 ROC-AUC; individual percentages weak; use tiers |
| Few recovered bikes (290; 55 in test) | Test score ±0.07. Close decisions (RF vs LR, detailed location in or out) **flipped between run 1 and run 2**, so they are within noise. |
| Only **reported** thefts | Under-reporting areas look safer |
| Recent thefts had less time to be recovered | 2025–26 recovery rates look lower than they will end up |
| Default times (00:00, 12:00) | Some hours are unknown, not real |
| Hotspots = **number** of thefts, not risk per bike | Downtown has more bikes parked |
| Deployed model uses 80% of the data | Needed for an honest API test; costs about 0.01 AUC (learning curve). Retraining on 100% is future work. |

## 10. Comparison with the team's earlier models

| | Earlier team models (slides) | This pipeline |
|---|---|---|
| Selected | Sahil's Logistic Regression, test ROC-AUC 0.669 | Logistic Regression, test ROC-AUC **0.632**, forward 0.645 |
| Leaky found / police-initiated rows | Kept (about 29% of the "recovered" bikes in members' test sets). The slides' own appendix shows scores falling (e.g. RF 0.714 → 0.643) once removed. | Removed |
| Split grouped by police report | Mostly not | Yes |
| How the model was picked | After comparing test scores | Rule frozen before the test |
| Extras | — | Hotspot model, warehouse, verification, test-data API check |

**On equal terms** (team shared benchmark, 7 Dec 2026: every member's settings through one pipeline, 5 seeds, theft reports only), the honest scores are: Logistic Regression (Mahlia, Sahil) **0.637**, Random Forest Mahlia 0.630, Anthony 0.625, Reinaldo 0.604, Gradient Boosting 0.584. With the leaky rows kept, the same models score 0.68–0.73. The full table is on the dashboard's **Team & leakage** tab.

This work builds on the team's: Mahlia's leak removal, Reinaldo's process discipline (frozen selection, fingerprints, verification), and Sahil's and Anthony's model comparisons.

## 11. Run history (disclosure)

| | Run 1 | **Run 2 (official)** |
|---|---|---|
| Data | Included September 2026 (incomplete month) | Whole months only (Jan 2014 – Aug 2026) |
| Detailed location group | Dropped (hurt in all 4 tests) | Kept (hurt in 3 of 4) |
| Chosen recovery model | Random Forest | Logistic Regression (one-SE rule) |
| Recovery test ROC-AUC | 0.592 | 0.632 |
| Hotspot model | Poisson, 52% capture | Poisson, 52% capture (unchanged) |

September 2026 was removed because it is incomplete, and the whole pipeline was re-run. **Nothing else changed** (features, candidates, settings, rules), and run 2 was declared official **before** its results were seen. Run 1's files are in `history/run1_with_september_2026/`.

## 12. Glossary

| Term | Meaning |
|---|---|
| Leak | Information the model would not have in real use that gives away the answer |
| ROC-AUC | Chance the model ranks a recovered bike above a non-recovered one (0.5 random, 1.0 perfect) |
| Grouped cross-validation (5×3) | Train on 4/5, check on 1/5, rotate, repeat 3 times; bikes from one report stay together |
| Class weights | Make the rare class count more during training |
| Calibration | Make "2%" mean a real 2% |
| Overfitting | Learning noise that does not repeat in new data |
| One-standard-error rule | Prefer the simpler model if it is about as good |
| Forward in time | Learn from earlier years, predict later years |
| Hotspot capture | Share of a month's thefts inside the flagged top 10% of neighbourhoods |

## 13. References

Toronto Police Service Public Safety Data Portal (Bicycle Thefts); scikit-learn, pandas, numpy, scipy, imbalanced-learn, matplotlib, folium and Flask documentation; Postman.
