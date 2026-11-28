# COMP309 Group Project 2 – Toronto Bicycle Theft: Will a Stolen Bike Be Recovered?

A machine-learning classifier that estimates how likely a stolen bicycle is to be **recovered**,
built on the Toronto Police Service *Bicycle Thefts* open data, deployed as a **Flask API** with a
**React** web app and a **Postman** test collection.

| | |
|---|---|
| Data | 40,270 victim-reported thefts (2014 onwards), 294 recovered (0.73%) |
| Chosen model | Random Forest (scikit-learn pipeline, saved with `pickle`) |
| Test set | 8,024 held-out reports, never used in training (grouped by police report) |
| Test ROC-AUC | 0.646 (Decision Tree 0.610, Logistic Regression 0.598) |

## Folder structure

```
├── data/                  dataset + every prepared file and saved result (CSV / JSON)
│   └── Bicycle_Thefts_Open_Data_-8919999175893776292.csv   the raw police data
├── src/                   analysis pipeline (run in the order below)
│   ├── bike_features.py, bike_cleaning_v2.py, bike_model_v2.py   shared cleaning / model code
│   └── Bicycle_Theft_*.py                                          one script per step
├── backend/               Flask API
│   ├── app.py             the API + serves the React app
│   ├── model/             model.pkl (live model), model.sha256 (its fingerprint), form_options.json
│   ├── make_dashboard_data.py, make_web_data.py   -> backend/web_data/*.json (data for the screens)
│   └── postman/           Postman collection + the script that builds it
├── client/                React web app (front end by Sahil), talks only to backend/app.py
├── figures/v1, figures/v2 every chart, for the report
└── tests/                 backend tests + offline replay of the Postman collection
```

## Setup

1. **Python 3.13** (Anaconda recommended): `pip install -r requirements.txt`
2. **Node.js** (for the React app): `cd client`, then `npm install` and `npm run build`

## Run the web app

```
python backend/app.py
```

Open **http://127.0.0.1:5000**. The server only accepts connections from this computer, and debug
mode is off.

The app has 11 tabs: Overview, Cleaning, When, Where, Map, Bikes, Recovery, Statistics, Models,
Experiments and Predict. Every number on screen comes from the API.

The **Map** tab loads OpenStreetMap street tiles, so it needs an internet connection. Everything
else works offline.

## API

| Method | Address | What it does |
|---|---|---|
| POST | `/api/predict` | Bike details (JSON) → chance of recovery, `LIKELY RECOVERED` / `UNLIKELY`, priority tier |
| GET | `/api/health` | Confirms the API and model are loaded |
| GET | `/api/options` | Choices for the prediction form |
| GET | `/api/model`, `/api/exploration`, `/api/cleaning`, `/api/statistics`, `/api/map` | Data for the screens |

All fields of `/api/predict` are optional:

```json
{"BIKE_TYPE": "RG", "BIKE_MAKE": "GIANT", "BIKE_COLOUR": "BLK", "OCC_MONTH": "June",
 "OCC_DOW": "Monday", "BIKE_COST": 800, "BIKE_SPEED": 21, "OCC_HOUR": 14,
 "OCC_YEAR": 2022, "REPORT_DELAY_DAYS": 0}
```

**Postman:** import `backend/postman/Bicycle_Theft_API.postman_collection.json`, start the API, then
choose **Run collection**. It sends 6 real held-out test reports plus 9 security checks (bad hour,
negative cost, unknown field, script in a text field, broken JSON, wrong content type, oversized
request, and so on).

## Run the analysis pipeline

Run these from the project folder, in this order:

| # | Script | What it produces |
|---|---|---|
| 1 | `src/Bicycle_Theft_Data_Exploration.py` | Data dictionary, statistics, missing values, figures/v1 01–09 + map |
| 2 | `src/Bicycle_Theft_Data_Modelling.py` | v1 cleaning, feature selection, imbalance strategies, grouped train/test split |
| 3 | `src/Bicycle_Theft_Model_Building.py` | v1 LR / DT / RF, test scores, `data/test_event_ids.csv` (the shared test set) |
| 4 | `src/Bicycle_Theft_Cleaning_v2.py` | v2 cleaning: leakage removed, brands merged, `data/clean_v2.csv` |
| 5 | `src/Bicycle_Theft_Statistics.py` | Odds ratios, t-tests, chi-square, entropy / information gain |
| 6 | `src/Bicycle_Theft_Logistic_Regression.py` | statsmodels logistic regression: p-values, LR test, backward selection, RFE |
| 7 | `src/Bicycle_Theft_Model_Comparison_v2.py` | LR vs DT vs RF on the same test set → candidate `backend/model/model_v2.pkl` |
| 8 | `src/Bicycle_Theft_Model_Improvement_v2.py` | Repeated grouped CV, variants, time validation, calibration |
| 9 | `src/Bicycle_Theft_Model_Improvement_v3.py` | Text / location / ensemble variants, priority tiers |
| 10 | `src/Bicycle_Theft_Full_Evaluation_v2.py` | Out-of-fold scores on all 40,270 bikes |
| 11 | `backend/make_dashboard_data.py`, then `backend/make_web_data.py` | Data for the React screens |
| 12 | `backend/postman/make_postman_collection.py` | The Postman collection |

## Changing the live model

`backend/model/model.pkl` is the model the API uses. Any model saved in the same bundle format
works, whichever algorithm it is. To switch:

1. Copy the chosen model file over `backend/model/model.pkl`.
2. Run `python backend/app.py --trust-model` to record its new fingerprint.
3. Run `python tests/test_backend.py`.

The API **refuses to start** if `model.pkl` doesn't match `model.sha256`. `pickle` can run code
while it loads a file, so this check makes sure the API only ever loads the model we chose.

## Tests

```
python tests/test_backend.py        # 40 checks: model, endpoints, predictions == model, bad input, security
python tests/run_postman_offline.py # replays the Postman collection without a server
```

## Key assumptions

- **Victim reports only.** Police-initiated records (found property, possession and similar) are
  removed, because those bikes are "recovered" by definition and would leak the answer.
- **`UNKNOWN` status removed.** Treating it as "not recovered" instead is tested in script 7
  (ROC-AUC 0.640).
- **Only information known when the theft is reported is used.** Report delay is included; the
  police follow-up fields are not.
- **Grouped split.** Several bikes from one police report always stay in the same split, so the
  test set is a fair test.
- **Rare outcome.** Only 0.7% of bikes are recovered, so models are compared on ROC-AUC and average
  precision, not accuracy. Predicting "not recovered" every time already scores 99% accuracy.

## Team

COMP309 Group Project 2. The React front end was built by Sahil.
