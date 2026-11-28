# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
MODEL DEPLOYMENT: Flask API (backend) + the React web app (client/, Sahil's front end)

WHAT IT DOES
    Loads the saved model (backend/model/model.pkl, saved with pickle by
    src/Bicycle_Theft_Model_Comparison_v2.py) and answers the question:
    "Is this stolen bike LIKELY to be recovered?"
    It also serves the built React app (client/dist) and the JSON data its screens show.

ENDPOINTS
    POST /api/predict       JSON in -> chance of recovery, LIKELY RECOVERED / UNLIKELY, priority tier
    GET  /api/health        quick check that the API and model are loaded
    GET  /api/options       choices for the prediction form
    GET  /api/model         every model we tested + LIVE numbers from the loaded model
    GET  /api/exploration   charts for the Overview / When / Where / Bikes / Recovery tabs
    GET  /api/cleaning      rows kept, leakage check, brand cleaning
    GET  /api/statistics    hypothesis tests + statistical logistic regression
    GET  /api/map           every located theft
    GET  /                  the React web app

HOW TO RUN (Anaconda Python - it has Flask, pandas and scikit-learn):
    python backend/app.py          -> http://127.0.0.1:5000   (this computer only)
    Postman: import backend/postman/Bicycle_Theft_API.postman_collection.json -> Run collection

SECURITY (why each choice was made)
    - Runs on 127.0.0.1 only (this computer), debug mode OFF (debug mode would let
      anyone who reaches it run code).
    - pickle can run code while loading, so the API only ever loads OUR model file,
      and first checks its SHA-256 fingerprint against backend/model/model.sha256.
      If the file was changed or swapped, the API refuses to start.
    - Only the 10 known fields are accepted; every value is checked (type, range,
      allowed characters). Anything else gets a clear 400 error.
    - Request size is limited (16 KB); error messages never show internal details.
    - Strict browser security headers: scripts only from this server, no framing, no referrer.
    - Nothing the user types is stored or logged.
"""

import hashlib
import json
import os
import pickle
import re
import sys
from datetime import date

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.metrics import roc_curve

# ---------------------------------------------------------------------------
# Paths: this file is in <project>/backend; the shared cleaning code is in <project>/src
# ---------------------------------------------------------------------------
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
import bike_features as bf  # noqa: E402  (same cleaning code the model was trained with)

MODEL_DIR = os.path.join(BACKEND_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
HASH_PATH = os.path.join(MODEL_DIR, "model.sha256")
FORM_OPTIONS_PATH = os.path.join(MODEL_DIR, "form_options.json")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
TEST_DATA_PATH = os.path.join(DATA_DIR, "test_raw.csv")
WEB_DATA_DIR = os.path.join(BACKEND_DIR, "web_data")          # written by backend/make_web_data.py
CLIENT_DIST = os.path.join(PROJECT_DIR, "client", "dist")     # built by: cd client && npm run build


# ---------------------------------------------------------------------------
# 1. Load the model safely (deserialisation with pickle)
# ---------------------------------------------------------------------------
def sha256_of(path):
    """Fingerprint of a file: any change to the file changes this value."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model():
    if not os.path.exists(HASH_PATH):
        raise SystemExit("backend/model/model.sha256 is missing - create it with:  python backend/app.py --trust-model")
    expected = open(HASH_PATH, encoding="utf-8").read().split()[0]
    if sha256_of(MODEL_PATH) != expected:
        raise SystemExit("REFUSING TO START: backend/model/model.pkl does not match model.sha256 "
                         "(the model file was changed or replaced).")
    with open(MODEL_PATH, "rb") as f:          # safe: fingerprint checked above
        return pickle.load(f)


if "--trust-model" in sys.argv:
    # Run once after replacing model.pkl: records the fingerprint of the model you just chose.
    with open(HASH_PATH, "w", encoding="utf-8") as f:
        f.write(sha256_of(MODEL_PATH) + "  model.pkl\n")
    print("Saved fingerprint of model.pkl to", HASH_PATH)
    sys.exit(0)

BUNDLE = load_model()
PIPELINE = BUNDLE["pipeline"]
THRESHOLD = float(BUNDLE["threshold"])
FEATURES = BUNDLE["features"]
FORM_OPTIONS = json.load(open(FORM_OPTIONS_PATH, encoding="utf-8"))   # most common values first
TEST_DATA = pd.read_csv(TEST_DATA_PATH, low_memory=False)   # held-out test reports only
CONFIG = json.load(open(os.path.join(DATA_DIR, "modelling_config.json"), encoding="utf-8"))

# The saved model says which cleaning it was trained with; new reports are cleaned the SAME way.
# (Any model saved in the same bundle format works here - the API does not care which algorithm it is.)
if BUNDLE.get("cleaning") == "v2":
    import bike_cleaning_v2 as cv2  # noqa: E402
    MAKE_MAP = pd.DataFrame(BUNDLE["make_map"])

    def clean(raw):
        """Version-2 cleaning: merged brand spellings, main colour + two-colour flag, default-hour flag."""
        return cv2.clean_features_v2(raw, MAKE_MAP)

    # Version 2 models only victim reports (theft, break and enter, robbery), so the test reports do too
    TEST_DATA = TEST_DATA[TEST_DATA["PRIMARY_OFFENCE"].astype(str).str.upper()
                          .str.contains(r"^(?:THEFT|B&E|ROBBERY)")]
    _train = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"), usecols=["RECOVERED", "SPLIT"])
    _train = _train[_train["SPLIT"] == "train"]
    BASE_RATE, ROWS_TRAIN = float(_train["RECOVERED"].mean()), int(len(_train))
else:
    MAKE_MAP = None

    def clean(raw):
        return bf.clean_features(raw)

    BASE_RATE = float(CONFIG["recovered_rate_train"])   # share of training bikes that were recovered
    ROWS_TRAIN = int(CONFIG["rows_train"])

# Score every held-out test report once at start-up (live numbers for the Models tab)
TEST_PROBS = PIPELINE.predict_proba(clean(TEST_DATA)[FEATURES])[:, 1]
TEST_REAL = (TEST_DATA["STATUS"] == "RECOVERED").to_numpy()
TEST_FLAG = TEST_PROBS >= THRESHOLD
TEST_SORTED = np.sort(TEST_PROBS)
HIGH_CUT = float(np.quantile(TEST_PROBS, 0.90))     # top 10% of test reports -> "High priority"
MEDIUM_CUT = float(np.quantile(TEST_PROBS, 0.70))   # next 20%               -> "Medium priority"


def _summary():
    tp = int((TEST_FLAG & TEST_REAL).sum()); fp = int((TEST_FLAG & ~TEST_REAL).sum())
    fn = int((~TEST_FLAG & TEST_REAL).sum()); tn = int((~TEST_FLAG & ~TEST_REAL).sum())
    return {"reports": len(TEST_DATA), "recovered": int(TEST_REAL.sum()), "tp": tp, "fp": fp, "fn": fn,
            "tn": tn, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "roc_auc": BUNDLE["test_scores"]["roc_auc"]}


TEST_SUMMARY = _summary()


def _gains():
    """How many recovered bikes are among the reports the model ranks highest (cumulative gains / lift).
    This is what ROC-AUC means in practice: better ranking puts more recovered bikes near the top."""
    order = np.argsort(-TEST_PROBS)
    real = TEST_REAL[order].astype(int)
    n, k = len(real), int(real.sum())
    rows = []
    for share in (0.05, 0.10, 0.20, 0.30, 0.50):
        top = int(round(n * share))
        found = int(real[:top].sum())
        rows.append({"share": share, "reports": top, "found": found, "found_pct": found / k,
                     "rate": found / top, "lift": (found / top) / (k / n)})
    return rows


GAINS = _gains()

# What the forest relies on most: importance of each encoded column, added up per original feature
FRIENDLY = {"BIKE_MAKE": "Brand", "LOG_BIKE_COST": "Cost of the bike", "OCC_MONTH": "Month of the theft",
            "OCC_YEAR": "Year of the theft", "BIKE_COLOUR": "Colour", "OCC_DOW": "Day of the week",
            "LOG_REPORT_DELAY": "Days until it was reported", "BIKE_TYPE": "Type of bike",
            "BIKE_GEARS": "Number of gears", "TIME_OF_DAY": "Time of day",
            "SPEED_IS_KMH": "E-bike speed given instead of gears", "MULTI_COLOUR": "Two colours",
            "HOUR_IS_DEFAULT": "Time recorded as 00:00 or 12:00"}


def _importance():
    names = PIPELINE.named_steps["prep"].get_feature_names_out()
    totals = {}
    for name, value in zip(names, PIPELINE.steps[-1][1].feature_importances_):
        col = name.split("__", 1)[1]
        feat = next(f for f in sorted(FEATURES, key=len, reverse=True) if col == f or col.startswith(f + "_"))
        feat = "TIME_OF_DAY" if feat in ("OCC_HOUR", "HOUR_SIN", "HOUR_COS") else feat
        totals[feat] = totals.get(feat, 0.0) + float(value)
    top = max(totals.values())
    return [{"name": FRIENDLY[f], "share": v, "width": v / top} for f, v in
            sorted(totals.items(), key=lambda kv: -kv[1])]


IMPORTANCE = _importance()

# ---------------------------------------------------------------------------
# 2. Input checking: the ONLY fields the API accepts, and their rules
# ---------------------------------------------------------------------------
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# letters, digits and the symbols real police codes use (e.g. "(UNK)", "KONA\"), max 40.
# Characters that could break a web page or code (< > " ` { } ;) are never allowed.
TEXT_OK = re.compile(r"^[A-Za-z0-9 .,&'()/\\+#-]{1,40}$")

TEXT_FIELDS = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR"]
NUMBER_FIELDS = {                     # field: (lowest, highest, whole numbers only?)
    "BIKE_COST": (0, 1_000_000, False),
    "BIKE_SPEED": (0, 100, True),     # gears (0-30) or a top speed in km/h (e-bikes)
    "OCC_HOUR": (0, 23, True),
    "OCC_YEAR": (2014, date.today().year, True),
    "REPORT_DELAY_DAYS": (0, 3650, True),
}
ALLOWED = TEXT_FIELDS + ["OCC_MONTH", "OCC_DOW"] + list(NUMBER_FIELDS)

# Plain-language names for the bike type codes (Toronto Police metadata)
BIKE_TYPE_NAMES = {"BM": "BMX", "EL": "Electric", "FO": "Folding", "MT": "Mountain", "OT": "Other",
                   "RC": "Racer", "RE": "Recumbent", "RG": "Regular", "SC": "Scooter", "TA": "Tandem",
                   "TO": "Touring", "TR": "Tricycle", "UN": "Unicycle"}
# Plain names for the common colour codes (other codes are shown as they are)
COLOUR_NAMES = {"BLK": "Black", "WHI": "White", "GRY": "Grey", "BLU": "Blue", "RED": "Red", "SIL": "Silver",
                "ONG": "Orange", "GRN": "Green", "YEL": "Yellow", "PNK": "Pink", "PLE": "Purple",
                "BRN": "Brown", "GLD": "Gold", "OTH": "Other", "DBL": "Dark blue", "LBL": "Light blue",
                "MRN": "Maroon", "TRQ": "Turquoise", "BGE": "Beige", "CRM": "Cream", "TAN": "Tan",
                "BRZ": "Bronze", "CHR": "Chrome", "MUL": "Multi-colour", "LGR": "Light green",
                "DGR": "Dark green", "BUR": "Burgundy", "COPR": "Copper", "PLM": "Plum"}


class BadInput(ValueError):
    """Raised when a value breaks the rules; the message is safe to show the user."""


def check_input(data):
    """Validate a dict of user values. Returns clean values (missing = None) or raises BadInput."""
    if not isinstance(data, dict):
        raise BadInput("Send a JSON object with the bike details.")
    unknown = sorted(set(data) - set(ALLOWED))
    if unknown:
        raise BadInput(f"Unknown field(s): {', '.join(unknown)}. Allowed: {', '.join(ALLOWED)}.")

    clean_values = {}
    for field in TEXT_FIELDS:
        v = data.get(field)
        if v in (None, ""):
            clean_values[field] = None
        elif not isinstance(v, str) or not TEXT_OK.match(v.strip()):
            raise BadInput(f"{field} must be text (letters, numbers, max 40 characters).")
        else:
            clean_values[field] = v.strip().upper()

    for field, allowed_values in (("OCC_MONTH", MONTHS), ("OCC_DOW", DAYS)):
        v = data.get(field)
        if v in (None, ""):
            clean_values[field] = None
        elif not isinstance(v, str) or v.strip().title() not in allowed_values:
            raise BadInput(f"{field} must be one of: {', '.join(allowed_values)}.")
        else:
            clean_values[field] = v.strip().title()

    for field, (low, high, whole) in NUMBER_FIELDS.items():
        v = data.get(field)
        if v in (None, ""):
            clean_values[field] = None
            continue
        if isinstance(v, bool):
            raise BadInput(f"{field} must be a number.")
        try:
            num = float(v)
        except (TypeError, ValueError):
            raise BadInput(f"{field} must be a number.") from None
        if not (low <= num <= high) or (whole and num != int(num)):
            kind = "a whole number" if whole else "a number"
            raise BadInput(f"{field} must be {kind} from {low} to {high}.")
        clean_values[field] = num
    return clean_values


# ---------------------------------------------------------------------------
# 3. Prediction: same cleaning as training -> saved pipeline -> threshold
# ---------------------------------------------------------------------------
def predict(values):
    raw = pd.DataFrame([values])
    probability = round(float(PIPELINE.predict_proba(clean(raw)[FEATURES])[0, 1]), 4)
    tier = ("High priority" if probability >= HIGH_CUT else
            "Medium priority" if probability >= MEDIUM_CUT else "Low priority")
    return {
        "model": BUNDLE["model_name"],
        "probability": probability,
        "threshold": round(THRESHOLD, 4),
        "prediction": "LIKELY RECOVERED" if probability >= THRESHOLD else "UNLIKELY",
        "flagged": probability >= THRESHOLD,
        "tier": tier,
        "percentile": float(np.searchsorted(TEST_SORTED, probability, side="right") / len(TEST_SORTED)),
        "times_average": probability / BASE_RATE,
        "base_rate": BASE_RATE,
        "test_reports": len(TEST_SORTED),
    }


# ---------------------------------------------------------------------------
# 4. Data for the React screens (pre-calculated by backend/make_web_data.py + live model numbers)
# ---------------------------------------------------------------------------
def _load_web(name):
    with open(os.path.join(WEB_DATA_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


WEB = {name: _load_web(name) for name in ("exploration", "cleaning", "statistics", "map_points", "models")}
HINTS = _load_web("form_hints")


def _live():
    fpr, tpr, _ = roc_curve(TEST_REAL, TEST_PROBS)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 300)).astype(int))
    s = TEST_SUMMARY
    return {"model": BUNDLE["model_name"], "threshold": THRESHOLD, "roc_auc": s["roc_auc"],
            "confusion": {"tn": s["tn"], "fp": s["fp"], "fn": s["fn"], "tp": s["tp"]},
            "roc": [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(fpr[keep], tpr[keep])],
            "importance": [{"name": f["name"], "value": round(100 * f["share"], 2)} for f in IMPORTANCE],
            "gains": GAINS, "base_rate": BASE_RATE, "train_rows": ROWS_TRAIN}


WEB["models"]["live"] = _live()


def _options():
    """Drop-down choices for the prediction form, with plain names next to the police codes."""
    make_names = dict(zip(MAKE_MAP["raw"], MAKE_MAP["clean"].fillna(""))) if MAKE_MAP is not None else {}

    def label(field, code):
        if field == "BIKE_TYPE":
            name = BIKE_TYPE_NAMES.get(code)
        elif field == "BIKE_COLOUR":
            name = COLOUR_NAMES.get(code)
        else:
            name = make_names.get(code)
            name = name.title() if name and name != code else None
        return f"{code} - {name}" if name else code

    categorical = {f: [{"value": v, "label": label(f, v)} for v in FORM_OPTIONS[f]] for f in TEXT_FIELDS}
    categorical["OCC_MONTH"] = [{"value": m, "label": m} for m in MONTHS]
    categorical["OCC_DOW"] = [{"value": d, "label": d} for d in DAYS]
    numeric = {f: {"min": lo, "max": hi, "whole": whole, "hint": HINTS.get(f)}
               for f, (lo, hi, whole) in NUMBER_FIELDS.items()}
    return {"categorical": categorical, "numeric": numeric}


OPTIONS = _options()

# ---------------------------------------------------------------------------
# 5. The Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024          # 16 KB is plenty for one bike
app.json.sort_keys = False                            # keep JSON answers in a readable order


@app.after_request
def security_headers(resp):
    # Scripts only from this server. Inline styles are needed by the chart and map libraries.
    # Map tiles are the one outside request: OpenStreetMap images for the Map tab.
    resp.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: https://tile.openstreetmap.org; connect-src 'self'; font-src 'self'; "
        "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/predict")
def api_predict():
    if not request.is_json:
        return jsonify(error="Send JSON with the header Content-Type: application/json"), 415
    data = request.get_json(silent=True)
    if data is None:
        return jsonify(error="The request body is not valid JSON."), 400
    try:
        values = check_input(data)
    except BadInput as e:
        return jsonify(error=str(e)), 400
    return jsonify(predict(values) | {"input": values})


@app.get("/api/health")
def health():
    return jsonify(status="ok", model=BUNDLE["model_name"], trained_on=BUNDLE["trained_on"],
                   threshold=round(THRESHOLD, 4), features=FEATURES)


@app.get("/api/options")
def options():
    return jsonify(OPTIONS)


def _data_endpoint(route, key):
    app.add_url_rule(route, endpoint=key, view_func=lambda: jsonify(WEB[key]))


_data_endpoint("/api/exploration", "exploration")
_data_endpoint("/api/cleaning", "cleaning")
_data_endpoint("/api/statistics", "statistics")
_data_endpoint("/api/map", "map_points")
_data_endpoint("/api/model", "models")


# ---- the built React app ----------------------------------------------------------------------
@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def client(path):
    if path.startswith("api/") or path == "api":
        # a real API address used with the wrong method (e.g. GET /api/predict) -> 405, anything else -> 404
        exists = any(rule.rule == "/" + path for rule in app.url_map.iter_rules())
        return wrong_method(None) if exists else not_found(None)
    if not os.path.isdir(CLIENT_DIST):
        return jsonify(message="Build the React app first:  cd client && npm run build"), 503
    full = os.path.realpath(os.path.join(CLIENT_DIST, path))
    if path and full.startswith(os.path.realpath(CLIENT_DIST) + os.sep) and os.path.isfile(full):
        return send_from_directory(CLIENT_DIST, path)
    return send_from_directory(CLIENT_DIST, "index.html")     # React handles its own tabs


# Errors: short, safe messages - never internal details
@app.errorhandler(400)
def bad_request(_e):
    return jsonify(error="Bad request."), 400


@app.errorhandler(404)
def not_found(_e):
    return jsonify(error="Not found. Use POST /api/predict or GET /api/health."), 404


@app.errorhandler(405)
def wrong_method(_e):
    return jsonify(error="Method not allowed for this address."), 405


@app.errorhandler(413)
def too_large(_e):
    return jsonify(error="Request too large."), 413


@app.errorhandler(500)
def server_error(_e):
    return jsonify(error="Something went wrong on the server."), 500


if __name__ == "__main__":
    print(f"Model: {BUNDLE['model_name']} (fingerprint OK) - open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
