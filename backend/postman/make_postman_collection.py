# -*- coding: utf-8 -*-
"""
Builds the Postman collection backend/postman/Bicycle_Theft_API.postman_collection.json

The brief asks us to test the API with TEST data that was never used to train the model.
So every "valid" request below is a real report from data/test_raw.csv (the held-out
test set). Each request has Postman tests that run automatically:
    - valid reports  -> status 200, a probability between 0 and 1, a LIKELY/UNLIKELY label
    - bad input      -> the API must REJECT it with a clear error (security checks)

Run:      python backend/postman/make_postman_collection.py
Postman:  Import -> the JSON file -> start the API (python backend/app.py) -> Run collection
"""
import json
import os

import pandas as pd

POSTMAN_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(POSTMAN_DIR))
TEST = pd.read_csv(os.path.join(PROJECT_DIR, "data", "test_raw.csv"), low_memory=False)
# Same rule as cleaning v2 and backend/app.py: only reports where a VICTIM reported the theft
# (police-initiated records such as "FTC WITH CONDITIONS" are not part of the model's data)
TEST = TEST[TEST["PRIMARY_OFFENCE"].astype(str).str.upper().str.contains(r"^(?:THEFT|B&E|ROBBERY)")]
DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"
OUT = os.path.join(POSTMAN_DIR, "Bicycle_Theft_API.postman_collection.json")
PREDICT = "/api/predict"


def body_from_row(row):
    """A test report -> the JSON fields the API accepts."""
    occ = pd.to_datetime(row["OCC_DATE"], format=DATE_FORMAT, errors="coerce")
    rep = pd.to_datetime(row["REPORT_DATE"], format=DATE_FORMAT, errors="coerce")
    delay = (rep - occ).days if pd.notna(occ) and pd.notna(rep) else None

    def num(v):
        return None if pd.isna(v) else (int(v) if float(v).is_integer() else float(v))

    def text(v):
        return None if pd.isna(v) else str(v)

    return {"BIKE_TYPE": text(row["BIKE_TYPE"]), "BIKE_MAKE": text(row["BIKE_MAKE"]),
            "BIKE_COLOUR": text(row["BIKE_COLOUR"]), "OCC_MONTH": row["OCC_MONTH"],
            "OCC_DOW": row["OCC_DOW"], "BIKE_COST": num(row["BIKE_COST"]),
            "BIKE_SPEED": num(row["BIKE_SPEED"]), "OCC_HOUR": num(row["OCC_HOUR"]),
            "OCC_YEAR": num(row["OCC_YEAR"]),
            "REPORT_DELAY_DAYS": None if delay is None or delay < 0 else int(delay)}


def request(name, method, path, body=None, tests=(), description="", content_type="application/json"):
    item = {"name": name, "request": {"method": method, "header": [], "description": description,
                                      "url": {"raw": "{{base_url}}" + path, "host": ["{{base_url}}"],
                                              "path": [p for p in path.split("/") if p]}},
            "event": [{"listen": "test", "script": {"type": "text/javascript", "exec": list(tests)}}]}
    if body is not None:
        item["request"]["header"] = [{"key": "Content-Type", "value": content_type}]
        item["request"]["body"] = {"mode": "raw", "raw": body if isinstance(body, str) else json.dumps(body, indent=2)}
    return item


VALID_TESTS = [
    "pm.test('status is 200', () => pm.response.to.have.status(200));",
    "const r = pm.response.json();",
    "pm.test('probability is between 0 and 1', () => { pm.expect(r.probability).to.be.within(0, 1); });",
    "pm.test('prediction is LIKELY RECOVERED or UNLIKELY', () => "
    "{ pm.expect(['LIKELY RECOVERED', 'UNLIKELY']).to.include(r.prediction); });",
    "pm.test('label matches the threshold', () => { pm.expect(r.prediction === 'LIKELY RECOVERED')"
    ".to.eql(r.probability >= r.threshold); });",
]


def rejected(status):
    return [f"pm.test('rejected with status {status}', () => pm.response.to.have.status({status}));",
            "pm.test('error message is given', () => { pm.expect(pm.response.json()).to.have.property('error'); });"]


# 3 recovered + 3 not recovered real test reports (fixed seed = same collection every time)
picks = pd.concat([TEST[TEST["STATUS"] == "RECOVERED"].sample(3, random_state=7),
                   TEST[TEST["STATUS"] != "RECOVERED"].sample(3, random_state=7)])
valid = []
for _, row in picks.iterrows():
    body = body_from_row(row)
    valid.append(request(f"Test report - real outcome {row['STATUS']} ({row['BIKE_MAKE']}, {row['OCC_YEAR']})",
                         "POST", PREDICT, body, VALID_TESTS,
                         "A real report from the held-out TEST data (never used in training). "
                         f"Real outcome: {row['STATUS']}."))

collection = {
    "info": {"name": "Bicycle Theft Recovery API (COMP309 Group Project 2)",
             "description": "Tests for backend/app.py. Start the API first: python backend/app.py. "
                            "Then Run collection. Valid requests use held-out test reports.",
             "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"},
    "variable": [{"key": "base_url", "value": "http://127.0.0.1:5000"}],
    "item": [
        request("Health check", "GET", "/api/health",
                tests=["pm.test('status is 200', () => pm.response.to.have.status(200));",
                       "pm.test('model is loaded', () => { pm.expect(pm.response.json().status).to.eql('ok'); });"]),
        {"name": "Predict - held-out test reports", "item": valid},
        {"name": "Security - bad input must be rejected", "item": [
            request("Hour out of range (25)", "POST", PREDICT, {"OCC_HOUR": 25}, rejected(400)),
            request("Negative cost", "POST", PREDICT, {"BIKE_COST": -100}, rejected(400)),
            request("Unknown field", "POST", PREDICT, {"PASSWORD": "x", "OCC_HOUR": 3}, rejected(400)),
            request("Script in a text field", "POST", PREDICT,
                    {"BIKE_MAKE": "<script>alert(1)</script>"}, rejected(400)),
            request("Not a month", "POST", PREDICT, {"OCC_MONTH": "Smarch"}, rejected(400)),
            request("Text instead of a number", "POST", PREDICT, {"BIKE_COST": "lots"}, rejected(400)),
            request("Broken JSON", "POST", PREDICT, '{"OCC_HOUR": 3', rejected(400)),
            request("Not JSON (wrong content type)", "POST", PREDICT, "OCC_HOUR=3", rejected(415),
                    content_type="text/plain"),
            request("Very large request", "POST", PREDICT, {"BIKE_MAKE": "A" * 20000}, rejected(413)),
        ]},
    ],
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(collection, f, indent=2)
print("saved", OUT, "-", len(valid), "test reports +", len(collection["item"][2]["item"]), "security checks")
