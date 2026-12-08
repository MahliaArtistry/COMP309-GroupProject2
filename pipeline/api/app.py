# -*- coding: utf-8 -*-
"""
BICYCLE THEFT API (Flask) - serves the two models built by the clean pipeline.

    cd pipeline
    uv run api/app.py                  -> http://127.0.0.1:5000  (React app + API)

Endpoints
    GET  /                    the React app (client/dist); the HTML dashboard if it has not been built
    GET  /classic             the HTML dashboard (templates/dashboard.html)
    GET  /simple              one-page version: recovery form, hotspot table, maps
    GET  /api/dashboard/<p>   numbers for the charts (overview, when, where, bikes, recovery, models, map, team, hotspots)
    GET  /api/health          is the API up and are both models loaded (with fingerprints)?
    GET  /api/model           what each model is, how it was chosen, its TEST scores
    GET  /api/options         allowed input fields and the values seen in the training data
    POST /api/predict         a stolen-bike report (JSON) -> chance of recovery + priority tier
    GET  /api/hotspots?top=N  next month's forecast thefts per neighbourhood (model B)
    GET  /api/when?top=N      riskiest hours of the week (learned 2014-2022, checked 2023+)
    GET  /maps/<name>         the Folium maps made by steps 1, 7 and 8

Models (made by steps 7 and 8, loaded with pickle = deserialisation):
    outputs/model/model.pkl          recovery model, trained on the TRAINING bikes only
    outputs/model/hotspot_model.pkl  hotspot forecast
SAFETY: pickle can run code while loading, so each file's SHA-256 fingerprint is checked first,
and only these two files are ever loaded. Input is validated (types, ranges, allowed fields).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # the pipeline/ folder
import common as c  # noqa: E402
from predict import predict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_data  # noqa: E402


# --------------------------------------------------------------------------- loading (deserialisation)
def load_checked(name):
    pkl, sha_file = c.MODEL_DIR / f"{name}.pkl", c.MODEL_DIR / f"{name}.sha256"
    if not pkl.exists():
        raise SystemExit(f"{pkl} not found - run the pipeline first (python run_all.py in pipeline/).")
    expected = sha_file.read_text(encoding="utf-8").split()[0]
    actual = c.sha256(pkl)
    if actual != expected:
        raise SystemExit(f"REFUSING to load {pkl.name}: fingerprint does not match {sha_file.name}.")
    with open(pkl, "rb") as f:                                   # safe: fingerprint checked above
        return pickle.load(f), actual


RECOVERY, RECOVERY_SHA = load_checked("model")
HOTSPOT, HOTSPOT_SHA = load_checked("hotspot_model")

# values seen in the TRAINING bikes (for the form and for validation hints) + neighbourhood centres,
# so a user who picks a neighbourhood but gives no coordinates still gets a distance from downtown
_train = c.load_model_dataset().query("SPLIT == 'train'")
_raw = c.load_raw().set_index("OBJECTID").loc[_train["theft_id"]]
CENTRES = _train.groupby("NEIGHBOURHOOD")[["LATITUDE", "LONGITUDE"]].median().dropna()
CENTRE_BY_RAW = {name: (r.LATITUDE, r.LONGITUDE) for name, r in CENTRES.iterrows()}   # key = NEIGHBOURHOOD_158 text


def _top(series, n):
    return [str(v) for v in series.dropna().astype(str).str.strip().value_counts().head(n).index]


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
OPTIONS = {
    "BIKE_TYPE": _top(_raw["BIKE_TYPE"], 20), "BIKE_MAKE": _top(_raw["BIKE_MAKE"], 60),
    "BIKE_COLOUR": _top(_raw["BIKE_COLOUR"], 25), "PREMISES_TYPE": _top(_raw["PREMISES_TYPE"], 10),
    "LOCATION_TYPE": _top(_raw["LOCATION_TYPE"], 30), "DIVISION": sorted(_top(_raw["DIVISION"], 40)),
    "NEIGHBOURHOOD_158": sorted(CENTRE_BY_RAW), "OCC_MONTH": MONTHS, "OCC_DOW": DAYS,
}
NUMBERS = {"BIKE_COST": (0, 100_000), "BIKE_SPEED": (0, 99), "OCC_YEAR": (2014, 2035), "OCC_HOUR": (0, 23),
           "REPORT_DELAY_DAYS": (0, 36_500), "LAT_WGS84": c.TORONTO_BOX["lat"], "LONG_WGS84": c.TORONTO_BOX["lon"]}
TEXT = [f for f in c.INPUT_FIELDS if f not in NUMBERS]


def check_report(data):
    """Validate one report. Returns (clean report, list of errors). Empty values are treated as 'not given'."""
    if not isinstance(data, dict):
        return None, ["send a JSON object with police field names, e.g. {\"BIKE_TYPE\": \"RG\", \"BIKE_COST\": 800}"]
    errors, clean = [], {}
    for key in data:
        if key not in c.INPUT_FIELDS:
            errors.append(f"unknown field '{key}' (allowed: {', '.join(c.INPUT_FIELDS)})")
    for key in NUMBERS:
        v = data.get(key)
        if v in (None, ""):
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{key} must be a number")
            continue
        lo, hi = NUMBERS[key]
        if not lo <= v <= hi:
            errors.append(f"{key} must be between {lo} and {hi}")
        else:
            clean[key] = v
    for key in TEXT:
        v = data.get(key)
        if v in (None, ""):
            continue
        if not isinstance(v, str) or len(v) > 80:
            errors.append(f"{key} must be text (at most 80 characters)")
            continue
        v = v.strip()
        if key == "OCC_MONTH" and v.title() not in MONTHS:
            errors.append(f"OCC_MONTH must be one of {MONTHS}")
        elif key == "OCC_DOW" and v.title() not in DAYS:
            errors.append(f"OCC_DOW must be one of {DAYS}")
        else:
            clean[key] = v
    # neighbourhood given without coordinates -> use its centre (median theft location in training data)
    hood = clean.get("NEIGHBOURHOOD_158")
    if hood in CENTRE_BY_RAW and "LAT_WGS84" not in clean and "LONG_WGS84" not in clean:
        clean["LAT_WGS84"], clean["LONG_WGS84"] = CENTRE_BY_RAW[hood]
    return clean, errors


# --------------------------------------------------------------------------- app
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024            # a report is tiny; refuse large bodies
app.json.sort_keys = False


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    # Send only our origin (e.g. http://localhost:5000), never the full page address. OpenStreetMap's tile servers
    # refuse requests with no Referer ("Access blocked"), so "no-referrer" broke every map.
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return resp


DASH = dashboard_data.build()          # every chart's numbers, from the pipeline's outputs (built once)
DASH["hotspots"] = {"month": HOTSPOT["forecast_month"], "model": HOTSPOT["chosen"],
                    "test": {k: round(v, 4) for k, v in HOTSPOT["test_scores"].items()},
                    "forecast": HOTSPOT["forecast"].replace({np.nan: None}).to_dict(orient="records")}


REACT_DIST = Path(__file__).resolve().parents[2] / "client" / "dist"     # built React app (cd client && npm run build)


@app.get("/")
def react_app():
    """The React app when it has been built, otherwise the HTML dashboard."""
    if (REACT_DIST / "index.html").exists():
        return send_from_directory(REACT_DIST, "index.html")
    return render_template("dashboard.html")


@app.get("/assets/<path:name>")
def react_assets(name):
    return send_from_directory(REACT_DIST / "assets", name)          # send_from_directory refuses paths outside it


@app.get("/classic")
def dashboard():
    return render_template("dashboard.html")


@app.get("/simple")
def home():
    top = HOTSPOT["forecast"].head(10).to_dict(orient="records")
    when = HOTSPOT["when_risk"].head(5).to_dict(orient="records")
    return render_template("index.html", options=OPTIONS, hotspots=top, when=when, month=HOTSPOT["forecast_month"],
                           rec=RECOVERY, hot=HOTSPOT)


@app.get("/api/dashboard/<part>")
def dashboard_part(part):
    if part not in DASH:
        abort(404)
    return jsonify(DASH[part])


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "recovery_model": RECOVERY["model_name"], "recovery_sha256": RECOVERY_SHA,
                    "hotspot_model": HOTSPOT["chosen"], "hotspot_sha256": HOTSPOT_SHA})


@app.get("/api/model")
def model_info():
    ts = RECOVERY["test_scores"]
    return jsonify({
        "recovery": {"question": "Will this stolen bike be recovered?", "model": RECOVERY["model_name"],
                     "trained_on": RECOVERY.get("trained_on"), "trained_on_rows": RECOVERY.get("trained_on_rows"),
                     "average_recovery_rate_%": round(RECOVERY["base_rate"] * 100, 3),
                     "test_roc_auc": round(ts["roc_auc"], 3), "test_roc_auc_95%": [round(x, 3) for x in ts["roc_auc_95"]],
                     "forward_in_time_roc_auc": round(ts["forward_roc_auc"], 3), "test_tiers": ts["tiers"],
                     "how_chosen": "rule frozen before the test: best 5x3 grouped CV ROC-AUC, simpler model if within one SE"},
        "hotspot": {"question": "How many bikes will be stolen in each neighbourhood next month?",
                    "model": HOTSPOT["chosen"], "forecast_month": HOTSPOT["forecast_month"],
                    "test_scores": {k: round(v, 3) for k, v in HOTSPOT["test_scores"].items()}}})


@app.get("/api/options")
def options():
    return jsonify({"fields": c.INPUT_FIELDS, "numbers": {k: list(v) for k, v in NUMBERS.items()}, "choices": OPTIONS,
                    "note": "every field is optional; give what you know. Choices are the most common values in "
                            "the training data; other values are accepted."})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    report, errors = check_report(data)
    if errors:
        return jsonify({"error": "invalid report", "details": errors}), 400
    if not report:
        return jsonify({"error": "empty report", "details": ["give at least one field, e.g. BIKE_TYPE"]}), 400
    return jsonify({"input": report, **predict(report, RECOVERY)})


@app.get("/api/hotspots")
def hotspots():
    top = request.args.get("top", default=len(HOTSPOT["forecast"]), type=int)
    fc = HOTSPOT["forecast"].head(max(1, min(top, len(HOTSPOT["forecast"]))))
    return jsonify({"forecast_month": HOTSPOT["forecast_month"], "model": HOTSPOT["chosen"],
                    "note": "forecast NUMBER of reported thefts (more bikes parked = more thefts), not risk per bike",
                    "neighbourhoods": fc.replace({np.nan: None}).to_dict(orient="records")})


@app.get("/api/when")
def when():
    top = request.args.get("top", default=10, type=int)
    w = HOTSPOT["when_risk"].head(max(1, min(top, 168)))
    return jsonify({"learned_from": "thefts 2014-2022 (pattern checked on 2023+)",
                    "riskiest_hours": w.round(3).to_dict(orient="records")})


MAPS = {"thefts": "01_thefts_and_recoveries.html", "recovery": "07_predicted_chance.html",
        "hotspots": "08_hotspot_forecast.html"}


@app.get("/maps/<name>")
def maps(name):
    if name not in MAPS:                                          # only our own map files
        abort(404)
    return send_from_directory(c.MAPS, MAPS[name])


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"error": "not found", "endpoints": ["/", "/api/health", "/api/model", "/api/options",
                                                        "POST /api/predict", "/api/hotspots", "/api/when"]}), 404


@app.errorhandler(405)
def wrong_method(_e):
    return jsonify({"error": "method not allowed (predict uses POST with a JSON body)"}), 405


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "request too large"}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
