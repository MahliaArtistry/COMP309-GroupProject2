# COMP309 Group Project 2 – Bicycle Theft in Toronto (combined final version)

**Goal:** predict whether a stolen bike will be **recovered** (returned), using the Toronto Police
Service "Bicycle Thefts" open data, and show the results in a web app.

**This folder combines the whole team's work** into one project:

| Who | What they built (used here) |
|---|---|
| Sahil | Data exploration, Logistic Regression + Decision Tree, Flask API, React web app, the export format |
| Reinaldo | Random Forest, the train / validation / test split that keeps each theft event together, cut-offs set on the validation set |
| Anthony | Random Forest, Gradient Boosting, KNN, cleaning rules, SMOTE balancing, feature/balancing tests, Folium maps |
| Mahlia | Checkpoint 1 data exploration (the base of `src/Bicycle_Theft_Data_Exploration.py`) |

Every model is trained on the **same cleaned, balanced training data** and scored on the **same test
set**, so the comparison is fair. The shared data-modelling code is in `src/team_modelling.py`.

The project has three parts that work together:

```
Python analysis scripts  ──►  outputs/ (JSON, PNG, model.pkl)  ──►  Flask API  ──►  React web app
 (src/*.py)                    (generated files)                    (src/api.py)    (client/)
```

**No number in the web app is typed by hand.** The two analysis scripts calculate everything and
save it to `outputs/`. The Flask API only serves those files, and the React app only draws what the
API returns. Re-run a script and the web app shows the new numbers.

---

## 1. Quick start

Run everything from the **project root** (the folder that contains `src/`, `client/` and `data/`).

**Requirements:** [uv](https://docs.astral.sh/uv/) (installs Python 3.14 and all Python packages
automatically) and [Node.js](https://nodejs.org/) (only to build the React app).

```
uv run src/Bicycle_Theft_Data_Exploration.py                # 1. data exploration       (about 1 minute)
uv run src/Bicycle_Theft_Folium_Maps.py                     # 2. Folium maps            (15 seconds)
uv run src/Bicycle_Theft_Model_Building.py                  # 3. data modelling + all models + comparison (2-3 minutes)
uv run src/Bicycle_Theft_Feature_and_Balancing_Tests.py     # 4. feature / balancing checks (2-3 minutes)

cd client                                                    # 5. build the web app (only if client/dist is missing
npm install                                                  #    or you changed the React code)
npm run build
cd ..

uv run src/api.py                                            # 6. start the app, then open http://localhost:5000
```

The `outputs/` folder and the built app (`client/dist/`) are already included, so for a quick demo you
can skip straight to step 6. Steps 1-5 only need repeating when you change the code.
Stop the app with `Ctrl+C`.

---

## 2. Project layout and what each file does

```
COMP_309_Analytics_project/
├── data/
│   └── Bicycle_Thefts_Open_Data_*.csv      the dataset (input)
├── src/
│   ├── Bicycle_Theft_Data_Exploration.py   data exploration
│   ├── Bicycle_Theft_Folium_Maps.py        3 interactive Folium maps
│   ├── team_modelling.py                   shared data-modelling steps (cleaning, split, SMOTE, ...)
│   ├── Bicycle_Theft_Model_Building.py     data modelling, every team member's model, comparison
│   ├── Bicycle_Theft_Feature_and_Balancing_Tests.py   checks of the feature and balancing choices
│   └── api.py                              Flask API
├── client/                                 React web app (Vite)
├── outputs/                                everything the scripts generate
├── pyproject.toml, uv.lock                 Python packages (managed by uv)
├── .python-version                         Python version for uv
└── .gitignore                              files git should ignore
```

### `data/`
The CSV downloaded from the Toronto Police open-data site. The scripts pick it up automatically
(they prefer a file with "bicycle" or "bike" in its name). Keep it in this folder.

### `src/Bicycle_Theft_Data_Exploration.py` – data exploration
Loads and describes the data. Sections (each starts with the question it answers):

1. Load the data, create the target `RECOVERED` (1 = recovered, 0 = not), keep 2014 onwards
2. Data dictionary – description, type, missing %, range of every column
3. Statistics – mean, standard deviation, quartiles
4. Target variable – class imbalance (about 1% recovered)
5. Missing data – real missing values, hidden ones ($0 cost, 0 coordinates, unknown make),
   impossible values, `BIKE_SPEED` mixing gears and km/h, `PRIMARY_OFFENCE` problems
6. When thefts happen (year, month, weekday, hour)
7. Ribbon charts (premises type and bike type by year)
8. Where thefts happen (neighbourhoods, premises, static map and interactive map)
9. What bikes are stolen (type, cost, make, colour)
10. Recovery rate by group
11. Correlations
12. Key findings (printed summary for the slides)
13. Export for the web app

**Writes:** `outputs/figures/*.png`, `outputs/figures/06_map_interactive.html`,
`outputs/exploration.json`, `outputs/map_points.json`.

### `src/team_modelling.py` – shared data modelling
Cleaning rules (hidden missing values -> missing), the 14 features and why the other columns are not
used, the event-grouped split, the preprocessor (median fill, log + scale, one-hot), SMOTE with the
category columns rounded back to 0/1, and the cut-off rule. Imported by the scripts **and** by the API
(the saved model calls its cleaning step), so keep it in `src/`.

### `src/Bicycle_Theft_Model_Building.py` – data modelling, model building and evaluation
1. **Data modelling** – drop UNKNOWN status, split by theft event into train 60% / validation 20% /
   test 20%, clean the training rows, transform, and **balance the training data with SMOTE**
2. **Model building** – six models from three team members, all trained on the same balanced data;
   each model's settings are tuned on the validation set
3. **Cross-validated comparison** – 5-fold cross-validation on train + validation (theft events kept
   together); the final model is the team's choice (`TEAM_CHOICE`, currently Sahil's Logistic Regression)
4. **Scoring on the test set** – precision, recall, F1, ROC AUC, PR AUC, top-10% found, confusion
   matrices, ROC and precision-recall curves, strongest features
5. **Recommendation** and **export** – `model_results.json`, `form_options.json` and `model.pkl`
   (cleaning + preprocessing + model + its cut-off, saved with pickle and checked by loading it back)

**Writes:** `outputs/figures/10_model_scores.png`, `11_confusion_matrices.png`, `12_roc_curves.png`,
`13_balancing_smote.png`, `model_scores.csv`, `outputs/model_results.json`, `outputs/form_options.json`,
`outputs/model.pkl`.

### `src/Bicycle_Theft_Feature_and_Balancing_Tests.py` – data-modelling checks
Tests 6 feature combinations and 5 balancing methods with cross-validation (test set not used).
**Writes:** `outputs/figures/14_feature_combinations.png`, `15_balancing_methods.png`,
`outputs/modelling_tests.json` (shown at the bottom of the Models tab).

### `src/Bicycle_Theft_Folium_Maps.py` – Folium maps
Theft heatmap, recovered bikes (clustered, with popups) and neighbourhoods coloured by recovery rate.
**Writes:** `outputs/maps/*.html` (shown in the Map tab, or double-click to open).

### `src/api.py` – Flask API
Does no calculations. It serves the JSON files made by the scripts and predicts with the
pickled model. If the React app was built, it also serves it at `/`.

| Endpoint | What it returns |
|---|---|
| `GET /api/exploration` | numbers for the exploration charts |
| `GET /api/map` | every theft location, for the interactive map |
| `GET /api/model` | scores, confusion matrices, ROC curves, recommended model |
| `GET /api/options` | choices for the Predict form |
| `GET /api/tests` | feature-combination and balancing-method checks |
| `GET /maps/<file>` | the Folium maps |
| `POST /api/predict` | JSON in → prediction out (see section 5) |

If you see `outputs/... not found`, run the two analysis scripts first.

### `client/` – React web app
Built with React and Vite. Charts use Recharts and the map uses Leaflet (OpenStreetMap tiles,
so the map needs an internet connection).

| File | Purpose |
|---|---|
| `src/App.jsx` | page header and the tabs (a tab can be opened by URL, e.g. `/#Models`) |
| `src/pages.jsx` | Overview, When, Where, Bikes and Recovery tabs |
| `src/MapView.jsx` | Map tab – zoom, pan, click a dot for its details |
| `src/Models.jsx` | Models tab – recommendation, scores, confusion matrices, ROC curves, features |
| `src/Predict.jsx` | Predict tab – form that calls `/api/predict` |
| `src/components.jsx` | shared pieces: cards, stat tiles, bar and line charts, loader |
| `src/api.js` | downloads data from the API (cached) and sends predictions |
| `src/styles.css` | all styling (light and dark mode) |
| `src/main.jsx`, `index.html` | app entry point |
| `vite.config.js` | build settings; in development `/api` calls go to Flask on port 5000 |
| `package.json` | JavaScript packages and the `dev` / `build` commands |
| `dist/` | the built app (created by `npm run build`, not edited by hand) |

### `outputs/` – generated files
Everything here is created by the scripts and can be deleted and re-created.

| File | Made by | Used by |
|---|---|---|
| `figures/*.png` | both scripts | report and slides |
| `figures/06_map_interactive.html` | exploration | open in a browser (needs internet) |
| `exploration.json`, `map_points.json` | exploration | API → web app |
| `model_results.json`, `form_options.json` | model building | API → web app |
| `model.pkl` | model building | API (`/api/predict`) |
| `modelling_tests.json`, `figures/14_*`, `figures/15_*` | feature/balancing tests | Models tab, report |
| `maps/*.html` | Folium maps | Map tab (or open in a browser) |

### Other files
- `pyproject.toml`, `uv.lock` – Python packages and exact versions. Add one with `uv add <name>`
  (separate several with spaces, not commas).
- `.python-version` – the Python version uv uses.
- `.gitignore` – keeps `.venv/`, `client/node_modules/`, `client/dist/` and `__pycache__/` out of git.

---

## 3. Ways to run

### A. Normal use (one command)
After the first-time setup in section 1, `uv run src/api.py` serves the API **and** the web app at
http://localhost:5000.

### B. Developing the React app
Use two terminals so the page reloads as you edit:

1. Terminal 1, project root: `uv run src/api.py`
2. Terminal 2: `cd client`, then `npm run dev`, and open http://localhost:5173

### C. Running a script cell by cell
Open a script in VS Code or Spyder and run it cell by cell (cells start with `# %%`). At the top of
each script, `SHOW_PLOTS = False` means charts are only saved as files (no windows pop up). Set it
to `True` to also open each chart on screen.

### D. Just look at the charts
Open the PNGs in `outputs/figures/`, or double-click `outputs/figures/06_map_interactive.html`.

---

## 4. Web app tabs

| Tab | Shows |
|---|---|
| Overview | key numbers, outcome counts, correlation with recovery |
| When | thefts per year, month, weekday, hour |
| Where | top neighbourhoods and premises types |
| Map | all thefts on a street map; click a dot for details; plus the 3 Folium maps |
| Bikes | bike type, cost, make, colour |
| Recovery | recovery rate by premises, bike type, cost range, year |
| Models | recommended model, every team member's scores, how the winner was chosen, confusion matrices, ROC curves, strongest features, data-modelling checks |
| Predict | form to estimate whether a described bike would be recovered |

## 5. Testing the prediction API (Postman or curl)

```
POST http://localhost:5000/api/predict
Content-Type: application/json

{"PREMISES_TYPE": "Outside", "BIKE_MAKE": "GIANT", "DIVISION": "D43", "REPORT_DELAY_DAYS": 0.1}
```
Response:
```
{"prediction": "Likely to be recovered", "probability": 0.94, "recovered": true, "threshold": 0.71}
```
An example that comes back "Unlikely to be recovered" (score about 0.26):
`{"PREMISES_TYPE": "Outside", "BIKE_TYPE": "MT", "BIKE_COST": 700, "OCC_HOUR": 18, "OCC_YEAR": 2024, "REPORT_DELAY_DAYS": 0.1}`
Fields you leave out are treated as unknown, and text is not case-sensitive. Valid fields: `OCC_YEAR`,
`OCC_HOUR`, `BIKE_SPEED`, `LAT_WGS84`, `LONG_WGS84`, `BIKE_COST`, `REPORT_DELAY_DAYS`, `PREMISES_TYPE`,
`BIKE_TYPE`, `DIVISION`, `OCC_MONTH`, `OCC_DOW`, `BIKE_COLOUR`, `BIKE_MAKE`.

**"Likely" means the score is above the model's cut-off** – the level reached by the 10% of thefts the
model ranks highest on the validation set. **The probability is a model score, not the real chance of
recovery:** the model is trained on balanced data (SMOTE), which inflates its scores. Only about 1% of
stolen bikes are recovered, so use the score to compare situations.

---

## 6. Results

Test set: 8,123 thefts nobody's model or settings saw, 75 of them recovered. Each model flags the 10%
of thefts it ranks highest (cut-off set on the validation set).

| Model | Built by | ROC AUC | PR AUC | Top-10% found | Precision | CV ROC AUC |
|---|---|---|---|---|---|---|
| Random Forest (Anthony) | Anthony | **0.714** | 0.026 | **32%** | 2.9% | **0.702 ± 0.027** |
| Random Forest (Reinaldo) | Reinaldo | 0.714 | 0.028 | 29% | 2.6% | 0.696 ± 0.035 |
| **Logistic Regression** ★ | Sahil | 0.669 | 0.017 | 23% | 2.1% | 0.678 ± 0.031 |
| Gradient Boosting | Anthony | 0.676 | 0.023 | 25% | 2.3% | 0.675 ± 0.025 |
| Decision Tree | Sahil | 0.668 | 0.020 | 24% | 2.3% | 0.599 ± 0.044 |
| KNN | Anthony | 0.586 | 0.015 | 16% | 1.4% | 0.625 ± 0.050 |

★ **Final model: Logistic Regression (Sahil)** – the team's choice (`TEAM_CHOICE` in
`src/Bicycle_Theft_Model_Building.py`). It is simple and easy to explain, its top 10% contains 23% of all
recovered bikes, and a flagged bike is about 2.3× more likely to be recovered than average (2.1% vs 0.9%).
The highest cross-validated score was Random Forest (Anthony), 0.702 vs 0.678; set `TEAM_CHOICE = None`
to use the cross-validation winner instead. With only 75 recovered bikes in the test set, differences of
0.01-0.02 are within noise. Accuracy is
misleading here: always answering "not recovered" scores 99%. Read the exact numbers from the Models
tab or `outputs/model_results.json` (they can change slightly with library versions).

## 7. Assumptions and decisions

- **UNKNOWN status is dropped for modelling** (654 rows): 62% of them are "PROPERTY - FOUND" bikes
  never matched to an owner, so they are not "not recovered". The exploration charts still count them
  as not recovered.
- **Split by theft event** (Reinaldo): 18% of rows share an `EVENT_UNIQUE_ID`; keeping each event in
  one part stops a model being tested on a bike whose "twin" it trained on. Train 60% / validation 20%
  / test 20%, stratified so each part keeps the ~1% recovered rate. Identical to Reinaldo's saved split.
- Thefts before 2014 and exact duplicate rows are removed from the **training** data only, so every
  model is scored on exactly the same test bikes.
- `PRIMARY_OFFENCE` is **not** used (target leakage: "PROPERTY - FOUND" only appears for found bikes).
- **`REPORT_DELAY_DAYS` is used** (days between theft and report). It is the strongest feature.
  Reinaldo left report dates out to be extra careful in case records are updated later; set
  `USE_REPORT_DELAY = False` in `src/team_modelling.py` to test without it (Random Forest drops from
  about 0.70 to 0.67 cross-validated ROC AUC).
- **Balancing:** SMOTE on the training data only (the project asks for a balanced dataset). Class
  weights and over-sampling score about the same; without balancing the models find 0% of recovered bikes.
- **Cut-off:** each model says "recovered" for the 10% of thefts it ranks highest (set on the validation
  set). After SMOTE the default 0.5 is arbitrary; a best-F1 cut-off flags almost nothing at a 1% rate.

## 8. Known data issues

- **Class imbalance:** about 1% recovered (handled with SMOTE on the training data; see the balancing check).
- **Missing values:** `BIKE_MODEL` (40%), `BIKE_COLOUR` (8.7%), `BIKE_COST` (6.5%).
- **Hidden missing values:** 1,950 bikes at $0; 369 rows with no real location; unknown makes.
- **Outliers / errors:** 1 negative cost; 68 bikes over $10,000.
- **`BIKE_SPEED`** means gears for normal bikes but km/h for e-bikes and scooters (1,228 rows over 30).
- **Duplicated reports:** 41,352 rows come from 37,173 reports (several bikes per report). The split
  keeps every report in one part (train, validation or test).

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `outputs/... not found` in the app | run the two analysis scripts first |
| Page at localhost:5000 shows only a JSON message | build the app: `cd client`, `npm install`, `npm run build` |
| `vite` command not found / path errors on `npm run` | the project path contains `&` and `()`; the npm scripts already call Vite through `node`, so use `npm run dev` / `npm run build`, not `vite` directly |
| Map is grey | the map tiles need internet |
| `VIRTUAL_ENV ... does not match` warning | harmless; run `deactivate` or open a new terminal |
| Port 5000 already in use | close the other program using it |
| `uv add a, b` fails | separate packages with spaces: `uv add a b` |

## 10. Remaining work

- Mahlia's Random Forest can be added to `MODELS` in `src/Bicycle_Theft_Model_Building.py` (one entry:
  owner, estimator, settings grid) - it then appears in the comparison and the web app automatically.
- Report (Word or PowerPoint) and the Week 14 presentation.
- Submission zip named `Bicycle_theft_Group_<Group#>_section_<section#>COMP309Project`, containing
  the code, `data/`, `outputs/` (including `model.pkl`), `client/` **without** `node_modules`, and the report.
