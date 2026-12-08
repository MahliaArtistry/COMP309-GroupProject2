# Bicycle Theft API (Flask)

Serves the two models built by the clean pipeline (`pipeline/run_all.py` must have run first).

| Model | Question | File (pickle, fingerprint-checked) |
|---|---|---|
| Recovery (Logistic Regression, calibrated) | Will this stolen bike be recovered? | `../outputs/model/model.pkl` (trained on **training bikes only**) |
| Hotspot forecast | How many bikes will be stolen in each neighbourhood next month? | `../outputs/model/hotspot_model.pkl` |

## Run it

```
cd pipeline
uv run api/app.py        # http://127.0.0.1:5000  (React app + API)
```

`uv` installs the exact versions in `pipeline/pyproject.toml` (Python 3.13, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.5).
The saved models only load with the scikit-learn version that made them, so don't use the root project's environment.

**Front end:** the React app in `../../client/` (built into `client/dist/`). After changing it, rebuild with
`cd client && npm install && npm run build`; Flask serves the new build on the next page load. While developing,
`npm run dev` (http://localhost:5173) forwards `/api` and `/maps` to this server.

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/` | **React app** (`client/dist`): tabs Overview, When, Where, Map, Bikes, Recovery, Models, Team & leakage, Predict, Hotspots. If it hasn't been built, the HTML dashboard is shown instead. |
| GET | `/classic` | The HTML dashboard (our own HTML/CSS/JS + SVG charts; Leaflet map), same tabs |
| GET | `/simple` | Simple one-page version (form + hotspot table) |
| GET | `/api/dashboard/<part>` | The dashboard's numbers: `overview`, `when`, `where`, `bikes`, `recovery`, `models`, `team`, `map`, `hotspots` |
| GET | `/api/health` | API status and both model fingerprints |
| GET | `/api/model` | How each model was chosen and its **test** scores |
| GET | `/api/options` | Allowed fields, number ranges, common values |
| POST | `/api/predict` | Report (JSON, police field names) → chance of recovery, times the average, priority tier |
| GET | `/api/hotspots?top=N` | Next month's forecast thefts per neighbourhood |
| GET | `/api/when?top=N` | Riskiest hours of the week |
| GET | `/maps/thefts`, `/maps/recovery`, `/maps/hotspots` | Folium maps |

Example:

```
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d "{\"BIKE_TYPE\": \"RG\", \"BIKE_COST\": 800, \"OCC_MONTH\": \"June\", \"REPORT_DELAY_DAYS\": 0}"
```

Bad input (wrong type, out of range, unknown field, empty) → HTTP 400 with a list of problems.

## Testing with unseen test data

| Tool | How |
|---|---|
| Python client | `python test_client.py` (API running) or `python test_client.py --inprocess` (no server). Sends 1,000 **test** bikes (all recovered ones included), checks the API's answers equal step 7's offline answers, and scores them. Use `--all` for every test bike. |
| Postman | Import `postman/Bicycle_Theft_Clean_API.postman_collection.json` and run the collection. For request 9, choose the data file `postman/test_bikes_data.json` (written by `test_client.py`): 20 unseen test bikes, one per iteration. |

## Safety

- Only our two model files are unpickled, and only after their SHA-256 fingerprints match.
- Request bodies are limited to 32 KB, and every field is type- and range-checked.
- Map routes serve only our three map files.
- The development server runs on 127.0.0.1 only.
