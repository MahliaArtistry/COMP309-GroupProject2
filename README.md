# COMP309 Group Project 2 – Toronto Bicycle Theft

**Purpose:** predict whether a stolen bike will be **recovered**, using the Toronto Police "Bicycle Thefts"
open data, and show everything in a web app.

How the pieces fit together:

```
src/*.py scripts  ──►  outputs/ (JSON, PNG, model.pkl)  ──►  Flask API (src/api.py)  ──►  React app (client/)
```

## Quick start

Needs [uv](https://docs.astral.sh/uv/) (installs Python 3.14 and all packages) and
[Node.js](https://nodejs.org/) (only to rebuild the React app).

```
uv sync                                  # install Python packages (first time only)
uv run src/api.py                        # start the app -> open http://localhost:5000
```

`outputs/` and `client/dist/` are already included, so that is all you need for a demo.
To regenerate everything (run from the project root):

```
uv run src/Bicycle_Theft_Data_Exploration.py
uv run src/Bicycle_Theft_Folium_Maps.py
uv run src/Bicycle_Theft_Model_Building.py
uv run src/Bicycle_Theft_Feature_and_Balancing_Tests.py
cd client && npm install && npm run build
```

---

## `data/`
| File | Purpose |
|---|---|
| `Bicycle_Thefts_Open_Data_*.csv` | The Toronto Police dataset. Input for every script. |

## `src/` – Python code
| File | Purpose |
|---|---|
| `Bicycle_Theft_Data_Exploration.py` | Loads and describes the data: columns, missing values, statistics, charts, correlations. |
| `Bicycle_Theft_Folium_Maps.py` | Builds 3 interactive maps (theft heatmap, recovered bikes, neighbourhood recovery rates). |
| `team_modelling.py` | Shared data prep: cleaning, feature list, train/validation/test split, SMOTE balancing. Used by the scripts **and** the API, so it must stay in `src/`. |
| `Bicycle_Theft_Model_Building.py` | Trains all 6 models (Logistic Regression, Decision Tree, Random Forests, Gradient Boosting, KNN), compares them, saves the chosen one to `outputs/model.pkl`. |
| `Bicycle_Theft_Feature_and_Balancing_Tests.py` | Tests different feature sets and balancing methods to justify our choices. |
| `api.py` | The Flask API. Loads `model.pkl`, serves the results to the web app and answers `POST /api/predict`. |

## `client/` – React web app
| File | Purpose |
|---|---|
| `index.html`, `src/main.jsx` | Entry point of the app. |
| `src/App.jsx` | Page header and the tabs. |
| `src/pages.jsx` | Overview, When, Where, Bikes and Recovery tabs. |
| `src/MapView.jsx` | Map tab (all thefts on a street map, plus the Folium maps). |
| `src/Models.jsx` | Models tab: scores, confusion matrices, ROC curves, best model. |
| `src/Predict.jsx` | Predict tab: form that sends a bike's details to the API and shows the result. |
| `src/components.jsx` | Shared pieces (cards, charts, loader). |
| `src/api.js` | Fetches data from the Flask API. |
| `src/styles.css` | All the styling. |
| `package.json`, `package-lock.json` | JavaScript packages and the `build` command. |
| `vite.config.js` | Build settings (Vite). |
| `dist/` | The built app that Flask serves. Created by `npm run build`; don't edit. |

## `outputs/` – generated files
Created by the scripts (safe to delete and regenerate): `figures/` (PNG charts), `maps/` (Folium maps),
`*.json` (numbers the web app displays), `model.pkl` (the saved model used by the API).

## Other files
- `pyproject.toml`, `uv.lock` – Python packages and exact versions.
- `.python-version` – Python version for uv.

---

## Test the API (Postman or curl)

```
POST http://localhost:5000/api/predict
Content-Type: application/json

{"PREMISES_TYPE": "Outside", "BIKE_MAKE": "GIANT", "DIVISION": "D43", "REPORT_DELAY_DAYS": 0.1}
```
Returns e.g. `{"prediction": "Likely to be recovered", "probability": 0.94, "recovered": true, "threshold": 0.71}`.
Missing fields are treated as unknown. The probability is a model score, not a real chance
(only ~1% of stolen bikes are recovered).

## Key decisions
- Target: `RECOVERED` (1 = recovered). Only ~1% are recovered, so accuracy is misleading; we use ROC AUC and "top 10% found".
- Split by theft event (60/20/20) so the same theft never lands in both train and test.
- SMOTE balancing on the training data only.
- `PRIMARY_OFFENCE` is not used (it leaks the answer).
- Final model: **Logistic Regression** (simple and explainable). Random Forest scored slightly higher
  (ROC AUC 0.71 vs 0.67), but the difference is small with only 75 recovered bikes in the test set.

## Troubleshooting
| Problem | Fix |
|---|---|
| `outputs/... not found` | Run the analysis scripts first. |
| Page shows only JSON | Build the app: `cd client && npm install && npm run build`. |
| Map is grey | Map tiles need internet. |
| Port 5000 in use | Close the other program using it. |
