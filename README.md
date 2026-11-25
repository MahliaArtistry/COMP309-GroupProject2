# COMP309 Group Project 2 – Bicycle Theft in Toronto

**Goal:** predict whether a stolen bike will be **recovered** (returned), using the Toronto Police
Service "Bicycle Thefts" open data, and show the results in a web app.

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
uv run src/Bicycle_Theft_Data_Exploration.py     # 1. data exploration  (about 1 minute)
uv run src/Bicycle_Theft_Model_Building.py       # 2. models            (1-2 minutes)

cd client                                         # 3. build the web app (first time only)
npm install
npm run build
cd ..

uv run src/api.py                                 # 4. start the app, then open http://localhost:5000
```

Steps 1-3 only need repeating when you change the code (steps 1-2) or the React code (step 3).
Stop the app with `Ctrl+C`.

---

## 2. Project layout and what each file does

```
COMP_309_Analytics_project/
├── data/
│   └── Bicycle_Thefts_Open_Data_*.csv      the dataset (input)
├── src/
│   ├── Bicycle_Theft_Data_Exploration.py   data exploration
│   ├── Bicycle_Theft_Model_Building.py     model building and evaluation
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

### `src/Bicycle_Theft_Model_Building.py` – model building and evaluation
1. Prepare the data (a simple version – see "Assumptions" below) and split 80% train / 20% test
2. Build **Logistic Regression** and **Decision Tree** (scikit-learn). Both use balanced class
   weights, and their settings are tuned with 5-fold cross-validation on the training data
3. Score both on the unseen test data: accuracy, precision, recall, F1, ROC AUC, PR AUC
4. Confusion matrices and ROC curves, plus the strongest features of each model
5. Recommend the best model (highest ROC AUC)
6. Export for the web app and save the recommended model with `pickle`

**Writes:** `outputs/figures/10_model_scores.png`, `11_confusion_matrices.png`, `12_roc_curves.png`,
`model_scores.csv`, `outputs/model_results.json`, `outputs/form_options.json`, `outputs/model.pkl`.

### `src/api.py` – Flask API
Does no calculations. It serves the JSON files made by the scripts and predicts with the
pickled model. If the React app was built, it also serves it at `/`.

| Endpoint | What it returns |
|---|---|
| `GET /api/exploration` | numbers for the exploration charts |
| `GET /api/map` | every theft location, for the interactive map |
| `GET /api/model` | scores, confusion matrices, ROC curves, recommended model |
| `GET /api/options` | choices for the Predict form |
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
| Map | all thefts on a street map; click a dot for details |
| Bikes | bike type, cost, make, colour |
| Recovery | recovery rate by premises, bike type, cost range, year |
| Models | recommended model, scores, confusion matrices, ROC curves, strongest features |
| Predict | form to estimate whether a described bike would be recovered |

## 5. Testing the prediction API (Postman or curl)

```
POST http://localhost:5000/api/predict
Content-Type: application/json

{"PREMISES_TYPE": "Outside", "BIKE_TYPE": "MT", "BIKE_COST": 700, "OCC_HOUR": 18, "OCC_YEAR": 2024}
```
Response:
```
{"prediction": "Likely to be recovered", "probability": 0.64, "recovered": true}
```
Fields you leave out are treated as unknown. Valid fields: `OCC_YEAR`, `OCC_HOUR`, `BIKE_SPEED`,
`BIKE_COST`, `LAT_WGS84`, `LONG_WGS84`, `OCC_MONTH`, `OCC_DOW`, `PREMISES_TYPE`, `BIKE_TYPE`,
`BIKE_MAKE`, `BIKE_COLOUR`, `NEIGHBOURHOOD_158`, `DIVISION`.

**The probability is a model score, not the real chance of recovery.** The model is trained with
class weights so it notices the rare recovered bikes, which inflates its scores. Only about 1% of
stolen bikes are recovered, so use the score to compare situations.

---

## 6. Results so far

Test-set scores (8,271 unseen thefts, 81 of them recovered):

| Model | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| **Logistic Regression** (recommended) | 0.018 | 0.556 | 0.036 | **0.679** | 0.019 |
| Decision Tree | 0.014 | 0.654 | 0.028 | 0.646 | 0.022 |

Accuracy is misleading here: always answering "not recovered" scores 99%. The models are weak
because recovery is rare (about 1%) and no single feature predicts it. The exact numbers can change
slightly if the data preparation changes – always read them from the Models tab or
`outputs/model_results.json`.

## 7. Assumptions

- `UNKNOWN` status is treated as **not recovered** (the alternative is dropping those 654 rows).
- Records with theft dates before 2014 are removed (late reports).
- The incomplete latest year (2026) is left out of yearly charts.
- Data preparation in the model script is a simple placeholder: $0 / negative costs and wrong
  coordinates become missing, numbers are filled with the median and standardised, text columns are
  one-hot encoded. Replace section 1 of `Bicycle_Theft_Model_Building.py` with the team's final
  data-modelling code when it is ready – the rest of the script does not need to change.
- `PRIMARY_OFFENCE` is **not** used as a feature (target leakage: "PROPERTY - FOUND" only appears
  for found bikes). `REPORT_*` columns are not used either.

## 8. Known data issues

- **Class imbalance:** about 1% recovered (handled with class weights; oversampling or undersampling are alternatives).
- **Missing values:** `BIKE_MODEL` (40%), `BIKE_COLOUR` (8.7%), `BIKE_COST` (6.5%).
- **Hidden missing values:** 1,950 bikes at $0; 369 rows with no real location; unknown makes.
- **Outliers / errors:** 1 negative cost; 68 bikes over $10,000.
- **`BIKE_SPEED`** means gears for normal bikes but km/h for e-bikes and scooters (1,228 rows over 30).
- **Duplicated reports:** 41,352 rows come from 37,173 reports (several bikes per report). Rows of
  the same report can land in both train and test; grouping them would be a stricter split.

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

- Final data modelling (cleaning, feature selection, imbalance handling) to replace the placeholder
  preparation.
- Report (Word or PowerPoint) and the Week 14 presentation.
- Submission zip named `Bicycle_theft_Group_<Group#>_section_<section#>COMP309Project`, containing
  the code, `data/`, `outputs/` (including `model.pkl`), `client/` **without** `node_modules`, and the report.
