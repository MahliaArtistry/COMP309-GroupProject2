# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Flask API for the bicycle-theft model.

This file does NOT calculate any statistics. It only serves what the two analysis scripts saved
in the "outputs" folder:
    Bicycle_Theft_Data_Exploration.py -> outputs/exploration.json, outputs/map_points.json
    Bicycle_Theft_Model_Building.py   -> outputs/model_results.json, outputs/form_options.json,
                                         outputs/model.pkl (the recommended model, saved with pickle)
    Bicycle_Theft_Feature_and_Balancing_Tests.py -> outputs/modelling_tests.json
    Bicycle_Theft_Folium_Maps.py      -> outputs/maps/*.html
Run those scripts first, then start this API:   uv run src/api.py

ENDPOINTS
    GET  /api/exploration   data-exploration numbers for the charts
    GET  /api/map           every theft location (for the interactive map)
    GET  /api/model         model scores, confusion matrices, ROC curves, recommendation
    GET  /api/options       choices for the prediction form
    GET  /api/tests         feature-combination and balancing-method checks
    GET  /maps/<file>       the Folium maps (HTML)
    POST /api/predict       JSON in -> probability that the bike is recovered
If the React app was built (client/dist) it is served at http://localhost:5000/ as well.
"""
import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
MAP_DIR = os.path.join(OUT_DIR, "maps")
# The saved model uses the cleaning step in src/team_modelling.py, so that file must be importable
sys.path.insert(0, os.path.join(ROOT, "src"))
DIST_DIR = os.path.join(ROOT, "client", "dist")

app = Flask(__name__, static_folder=None)
app.json.sort_keys = False      # keep the order the scripts wrote (models, form fields)


def load_json(name):
    """Read one of the JSON files made by the analysis scripts."""
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def missing_file(name):
    return jsonify(error=f"outputs/{name} not found - run the analysis scripts first "
                         "(Bicycle_Theft_Data_Exploration.py and Bicycle_Theft_Model_Building.py)."), 503


def json_endpoint(route, filename):
    def view():
        data = load_json(filename)
        return jsonify(data) if data is not None else missing_file(filename)
    view.__name__ = "get_" + filename.replace(".", "_")
    app.add_url_rule(route, view_func=view)


json_endpoint("/api/exploration", "exploration.json")
json_endpoint("/api/map", "map_points.json")
json_endpoint("/api/model", "model_results.json")
json_endpoint("/api/options", "form_options.json")
json_endpoint("/api/tests", "modelling_tests.json")


@app.get("/maps/<path:name>")
def folium_map(name):
    """The Folium maps made by Bicycle_Theft_Folium_Maps.py."""
    if not os.path.exists(os.path.join(MAP_DIR, name)):
        return jsonify(error=f"outputs/maps/{name} not found - run src/Bicycle_Theft_Folium_Maps.py first."), 404
    return send_from_directory(MAP_DIR, name)

# Deserialize (unpickle) the saved model once, when the API starts
MODEL = None
OPTIONS = load_json("form_options.json")
MODEL_PATH = os.path.join(OUT_DIR, "model.pkl")
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)


@app.post("/api/predict")
def predict():
    """Body: JSON object with any of the features; a missing / empty feature is treated as unknown."""
    if MODEL is None or OPTIONS is None:
        return missing_file("model.pkl")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a JSON object, e.g. {\"PREMISES_TYPE\": \"Outside\"}"), 400

    row = {}
    for col in OPTIONS["numeric"]:
        value = body.get(col)
        try:
            row[col] = float(value) if value not in (None, "") else np.nan
        except (TypeError, ValueError):
            return jsonify(error=f"{col} must be a number"), 400
    for col in OPTIONS["categorical"]:
        value = body.get(col)
        row[col] = str(value) if value not in (None, "") else "MISSING"

    X = pd.DataFrame([row])[OPTIONS["features"]]
    prob = float(MODEL.predict_proba(X)[0, 1])
    label = int(MODEL.predict(X)[0])
    return jsonify(probability=prob, recovered=bool(label), threshold=float(getattr(MODEL, "threshold", 0.5)),
                   prediction="Likely to be recovered" if label else "Unlikely to be recovered")


# ---- serve the built React app (production) -----------------------------------
@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def client(path):
    if not os.path.isdir(DIST_DIR):
        return jsonify(message="API is running. Start the React app with: cd client && npm run dev "
                               "(or build it with npm run build and reload this page).")
    if path and os.path.exists(os.path.join(DIST_DIR, path)):
        return send_from_directory(DIST_DIR, path)
    return send_from_directory(DIST_DIR, "index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
