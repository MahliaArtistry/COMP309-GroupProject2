# Toronto Bicycle Theft: Will a Stolen Bike Come Back?

COMP309 Group Project 2 · Data Warehousing & Predictive Analytics

We used the Toronto Police "Bicycle Thefts" open data to answer two questions:

1. **Will a stolen bike be recovered?** You describe a stolen bike and the app tells you how likely it is to come back.
2. **Where will bikes be stolen next month?** The app forecasts the number of thefts in each Toronto neighbourhood.

Everything is shown in a website (React) that gets its numbers from our Python server (Flask).

---

## Run it (2 commands)

You need [uv](https://docs.astral.sh/uv/). It installs the right Python and packages for you.

```
cd pipeline
uv run api/app.py
```

Then open **http://127.0.0.1:5000** in a browser.

The results are already calculated and saved, so you don't need to run anything else.
The map tiles load from the internet, so stay online for the Map tab.

---

## What's in this folder

```
data/        the police data file (the input)
pipeline/    the Python code: cleans the data, builds the models, runs the server
client/      the website (React)
```

### `data/` – the input

| File | What it is |
|---|---|
| `Bicycle_Thefts_Open_Data_*.csv` | The Toronto Police file: 41,411 bike theft records, 2014 to September 2026. Nothing in the project changes this file. |

### `pipeline/` – the Python code

The work is split into 9 steps that run in order. Each step saves its results in `pipeline/outputs/`.

| File | What it does, in plain words |
|---|---|
| `01_exploration.py` | Looks at the data: what each column holds, what is missing, charts of when and where thefts happen. |
| `02_cleaning.py` | Fixes messy values (e.g. "GI" and "GIANT" are the same brand) and removes rows that should not be used, writing down why for every one. |
| `03_warehouse.py` | Builds a small database (SQLite) in layers: raw data → cleaned data → tables ready for analysis. It also runs 18 quality checks. |
| `04_split_and_transform.py` | Puts 80% of the bikes aside for learning and locks away 20% for the final test. |
| `05_feature_decisions.py` | Decides which facts about a theft the model may use (20 in the end), using the learning data only. |
| `06_models.py` | Trains and compares three model types and picks the winner **before** looking at the test bikes. |
| `07_evaluation.py` | Opens the locked test bikes once and measures how good the chosen model really is. Saves the model. |
| `08_hotspots.py` | Builds the second model: next month's thefts per neighbourhood. |
| `09_verify.py` | Re-checks 23 rules (e.g. "no leaked rows", "test opened only once"). All pass. |
| `run_all.py` | Runs steps 1–9 in order (about 25 minutes). Only needed if you change the code or the data. |
| `common.py` | Shared settings and helper functions used by all the steps. |
| `predict.py` | Makes a prediction for one bike (used by the server, and usable on its own). |
| `extra_leak_check.py` | Proves the "leak" problem described below. |
| `extra_learning_curve.py` | Checks whether more data would help. |
| `pyproject.toml`, `uv.lock`, `.python-version` | The exact Python and package versions. The saved models only open with these versions. |
| `README.md` | The full technical report (every number and decision). |
| `history/` | Results of a first run that was redone. Kept for honesty; see its `WHY_THIS_EXISTS.md`. |

**`pipeline/api/` – the server**

| File | What it does |
|---|---|
| `app.py` | The Flask server. It shows the website and answers requests such as "predict this bike". |
| `dashboard_data.py` | Collects the numbers for every chart when the server starts. |
| `team_results.json` | Every team member's model scores, for the "Team & leakage" tab. |
| `test_client.py` | Sends real test bikes to the server and checks that the answers are correct. |
| `postman/` | Ready-made requests for testing the server in Postman. |
| `templates/`, `static/` | A simpler HTML version of the dashboard, at `/classic`. |

**`pipeline/outputs/` – what the steps created**

| Folder | What's inside |
|---|---|
| `model/` | The two trained models (`model.pkl` = recovery, `hotspot_model.pkl` = hotspots), each with a fingerprint file. The server checks the fingerprint before opening a model, for safety. |
| `warehouse/` | The SQLite database, `bike_theft.db`. |
| `tables/` | Result tables (CSV) and a plain-text "key findings" file for each step. |
| `figures/` | Charts as PNG images. |
| `maps/` | Three interactive maps (open in a browser). |
| `data/` | In-between files: the cleaned data, the train/test split, the frozen model choice. |

### `client/` – the website

| File | What it does |
|---|---|
| `src/App.jsx` | The page header and the 10 tabs. |
| `src/pages.jsx` | Overview, When, Where, Bikes and Recovery tabs. |
| `src/MapView.jsx` | Map tab: every theft on a street map, plus the three Python maps. |
| `src/Models.jsx` | Models tab: scores, charts and how the model was chosen. |
| `src/Team.jsx` | Team & leakage tab: everyone's models, with and without the leak. |
| `src/Predict.jsx` | Predict tab: a form that sends a bike to the server and shows the answer. |
| `src/Hotspots.jsx` | Hotspots tab: next month's forecast for every neighbourhood. |
| `src/components.jsx`, `src/api.js`, `src/styles.css` | Shared chart pieces, talking to the server, and styling. |
| `dist/` | The finished website that the server sends to the browser. |

If you change the website code, rebuild it with `cd client`, `npm install`, `npm run build` (needs [Node.js](https://nodejs.org/)).

---

## The data in numbers

| | |
|---|---|
| Records in the police file | 41,411 |
| Theft reports we used | **39,559** (January 2014 – August 2026) |
| Bikes recovered | **290**, which is **0.73%**: about **1 in 137** |
| Most thefts | July (6,108) · fewest in February (940) |
| Busiest area | Yonge-Bay Corridor, downtown (2,427 thefts) |
| Most common place | Outside, e.g. on the street (29%) |
| Typical bike | Median cost $700 |

### The "leak" we found and removed

A **leak** is when the data accidentally gives away the answer.

The police file mixes two kinds of records:

- **Real theft reports:** someone's bike was stolen. Only **0.73%** come back.
- **Records where the police already had the bike:** found or seized bikes (**57%** "recovered") and bikes found during arrests (**11.5%** "recovered").

A model trained on both learns "police already have it → recovered". That makes its score look great, but it's useless for
a real victim. We removed these 428 records. Our earlier team models kept them and scored 0.67–0.71. Once they're removed,
the same models score 0.58–0.64. The lower number is the honest one.

---

## Prediction 1: Will a stolen bike be recovered?

**What you enter:** facts about the theft, such as bike type, brand, colour, cost, date and time, how many days until it
was reported, the type of place, and the neighbourhood. Every field is optional.

**What you get back:**

- a **priority level**: High, Medium or Low
- the **chance of recovery**, e.g. "0.61%"
- how that compares with the average stolen bike, e.g. "0.8× the average"

**The model:** Logistic Regression, a simple, well-understood method. We also tried a Decision Tree and a
Random Forest. Random Forest scored a tiny bit higher in practice runs, but the difference was within the margin of
error. Our rule, fixed in advance, was "if it's that close, pick the simpler model".

### How good is it?

We tested on **7,838 bikes the model had never seen** (55 of them were recovered).

**Score: 0.632.** If you take one bike that came back and one that didn't, the model gives the returned bike the higher
chance **63% of the time**. A coin flip gets 50%, and a perfect model gets 100%.

| Priority level | Share of bikes | How often they were recovered | Compared with average |
|---|---|---|---|
| **High** | top 10% | 1.26% | **1.8× more often** |
| Medium | next 20% | 1.16% | 1.6× more often |
| Low | the other 70% | 0.48% | 0.7× (less often) |

- The High and Medium groups are only 30% of bikes, but they contain **53% of all recovered bikes**.
- The model still worked when trained on 2014–2022 and tested on 2023–2026 (score 0.645). It isn't just memorising old years.
- Its percentages are realistic: when it says about 0.75%, about 0.70% really came back.

**Why not just quote "accuracy"?** A "model" that always says "not recovered" is 99.3% accurate, but it finds zero
recovered bikes. Accuracy is misleading when the answer is almost always "no".

**What matters most to the prediction:** the year, the bike brand, how fast the theft was reported, the month and
the police division.

**Honest limits:** the score is modest because the things that really bring bikes back aren't in the data, such as serial
numbers, GPS trackers or someone spotting the bike for sale. Use the priority level to decide **which reports to
follow up first**, not as a promise. More data would only help a little (about +0.01).

---

## Prediction 2: Where will bikes be stolen next month?

**What you get:** the expected number of thefts next month for each of Toronto's 158 neighbourhoods. The neighbourhoods
in the top 10% are flagged as **hotspots**.

**The model:** Poisson regression, a standard method for predicting counts. It only uses past months to predict the next one.

**How good is it?** It was tested on 44 months it had never seen (January 2023 – August 2026):

| | |
|---|---|
| The 16 flagged hotspot neighbourhoods (10% of the city) held | **52% of all thefts** |
| A perfect forecast could reach | 61% |
| Picking 10% of neighbourhoods at random | 10% |
| Average error | less than 1 theft per neighbourhood per month (0.88) |

It also beat the simple guesses "same as last month" and "same as this month last year".

**Forecast for September 2026, top 3:** St Lawrence–East Bayfront–The Islands (15 thefts), Yonge-Bay Corridor (14),
Downtown Yonge East (12).

---

## Advice for bike owners (from the data)

- **Report the theft the same day.** 0.98% of same-day reports were recovered, vs 0.39% when reported after 30+ days.
- **Take extra care downtown, in summer, and on weekday evenings.** The riskiest hour of the week is Wednesday
  at 6 pm, with twice as many thefts as an average hour.

---

## The website's tabs

| Tab | What it shows |
|---|---|
| Overview | Key numbers, and how we went from 41,411 records to 39,559 (with the reason for every removed row) |
| When | Thefts by year, month, weekday and hour, plus the riskiest hours |
| Where | Top neighbourhoods and types of places |
| Map | Every theft on a street map, plus three interactive maps |
| Bikes | Bike types, prices, brands and colours |
| Recovery | How often bikes come back, by report speed, price, place, type and year |
| Models | The chosen model, its test results and how it was picked |
| Team & leakage | Every team member's model, with and without the leak |
| Predict | Enter a stolen bike and get its priority level |
| Hotspots | Next month's forecast for every neighbourhood |

The server also answers requests directly (used by the website and Postman), for example
`POST /api/predict` with a bike's details. See [pipeline/api/README.md](pipeline/api/README.md) for the full list.

---

## Where the website gets its numbers

The website calculates nothing itself. It asks the server, and the server reads files that the pipeline already saved.

```
pipeline/outputs/ (saved results)  ──►  pipeline/api/app.py (the server)  ──►  client/src/api.js  ──►  the tabs
```

1. You run only [pipeline/api/app.py](pipeline/api/app.py). When it starts, it opens the two models and calls
   [pipeline/api/dashboard_data.py](pipeline/api/dashboard_data.py), a helper file you never run yourself, which reads
   the saved results and prepares the numbers for every chart.
2. The website asks for them through [client/src/api.js](client/src/api.js), one request per tab.

"Warehouse" below means the table `vw_model_dataset` in `pipeline/outputs/warehouse/bike_theft.db`: the 39,559 cleaned
theft reports.

| Tab | Server address it asks | Where the numbers come from |
|---|---|---|
| Overview | `/api/dashboard/overview` | Warehouse; the police file in `data/` (outcome counts); `outputs/tables/02_row_funnel.csv` (rows removed and why) |
| When | `/api/dashboard/when`, `/api/when` | Warehouse and the police file (hour of theft); riskiest hours from `outputs/model/hotspot_model.pkl` |
| Where | `/api/dashboard/where` | Warehouse |
| Map | `/api/dashboard/map`, `/maps/...` | Warehouse (one dot per theft); the three maps in `outputs/maps/` |
| Bikes | `/api/dashboard/bikes` | Warehouse and the police file (bike cost) |
| Recovery | `/api/dashboard/recovery` | `outputs/tables/01_recovery_by_*.csv` |
| Models | `/api/dashboard/models` | `outputs/data/frozen_selection.json` (the chosen model), `outputs/tables/07_*.csv` (test results), `outputs/tables/06_*.csv` (practice runs), `outputs/data/test_predictions.csv` (ROC curves), `outputs/tables/extra_learning_curve.csv` |
| Team & leakage | `/api/dashboard/team` | `pipeline/api/team_results.json` (team scores); `outputs/tables/extra_leak_check.csv` (leak test); the police file (leaky rows per pipeline) |
| Predict | `/api/options`, `POST /api/predict` | Form choices from the warehouse's learning bikes; the answer from `outputs/model/model.pkl`, through `pipeline/predict.py` |
| Hotspots | `/api/dashboard/hotspots` | `outputs/model/hotspot_model.pkl` (the forecast and its test results) |

All paths starting with `outputs/` are inside `pipeline/`. If the server is restarted after `run_all.py` has run again,
the website shows the new numbers automatically.

---

## Team

| Person | Main contribution |
|---|---|
| Mahlia | Report delay as a feature; model building; Flask API and React website; maps |
| Anthony | Model building: gradient boosting and random forest; model comparisons |
| Reinaldo | Model building: random forest, decision tree and logistic regression; compared the models using ROC and AP scores |
| Sahil | Logistic regression and decision tree models; UI: Flask API and React website; cleaned up the code and removed things that caused confusion (e.g. redundant files) |

For every number and decision in detail, see [pipeline/README.md](pipeline/README.md).
