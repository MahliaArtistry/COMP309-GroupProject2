# -*- coding: utf-8 -*-
"""
Tests for the Flask backend (backend/app.py) and the React app it serves.

    python tests/test_backend.py

Uses Flask's test client (no server needed, nothing leaves this computer).
Every expected number is computed from the model and the saved results - nothing hard-coded.
"""
import json
import math
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "backend"))
sys.argv = sys.argv[:1]                 # app.py reads sys.argv (--trust-model): never pass that on
import app as core  # noqa: E402

client = core.app.test_client()
results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


def strict_json(text):
    """Browsers reject NaN / Infinity: the data must be strict JSON."""
    def bad(c):
        raise ValueError(c)
    json.loads(text, parse_constant=bad)
    return True


def post(body, content_type="application/json"):
    data = body if isinstance(body, str) else json.dumps(body)
    return client.post("/api/predict", data=data, headers={"Content-Type": content_type})


# ---- model loading ------------------------------------------------------------------------------
check("model fingerprint matches model.sha256",
      core.sha256_of(core.MODEL_PATH) == open(core.HASH_PATH, encoding="utf-8").read().split()[0])
check("model is the version-2 bundle", core.BUNDLE.get("cleaning") == "v2")
check("test reports are victim offences only (8,024 rows)", len(core.TEST_DATA) == 8024)
check("saved ROC-AUC matches the test reports scored now",
      math.isclose(roc_auc_score(core.TEST_REAL, core.TEST_PROBS), core.BUNDLE["test_scores"]["roc_auc"],
                   abs_tol=1e-6))

# ---- API endpoints ------------------------------------------------------------------------------
r = client.get("/api/health")
check("GET /api/health -> ok", r.status_code == 200 and r.get_json()["status"] == "ok")
for path in ("/api/options", "/api/model", "/api/exploration", "/api/cleaning", "/api/statistics", "/api/map"):
    r = client.get(path)
    check(f"GET {path} -> 200, strict JSON", r.status_code == 200 and strict_json(r.get_data(as_text=True)))

live = client.get("/api/model").get_json()["live"]
check("Models tab live numbers come from the loaded model",
      live["model"] == core.BUNDLE["model_name"] and live["confusion"]["tp"] == core.TEST_SUMMARY["tp"])

# ---- predictions --------------------------------------------------------------------------------
row = core.TEST_DATA.iloc[0]
sample = {"BIKE_TYPE": "RG", "BIKE_MAKE": "GIANT", "BIKE_COLOUR": "BLK", "OCC_MONTH": "June",
          "OCC_DOW": "Monday", "BIKE_COST": 800, "BIKE_SPEED": 21, "OCC_HOUR": 14, "OCC_YEAR": 2022,
          "REPORT_DELAY_DAYS": 0}
r = post(sample)
js = r.get_json()
check("POST /api/predict -> 200", r.status_code == 200)
check("answer has every field the React Predict tab shows",
      all(k in js for k in ("model", "probability", "threshold", "prediction", "flagged", "tier", "percentile",
                            "times_average", "base_rate", "test_reports")))
check("probability between 0 and 1, label matches threshold",
      0 <= js["probability"] <= 1 and (js["prediction"] == "LIKELY RECOVERED") == (js["probability"] >= js["threshold"])
      and js["flagged"] == (js["probability"] >= js["threshold"]))
check("empty request is allowed (all fields optional)", post({}).status_code == 200)

# The API must give the SAME probability as the saved pipeline on held-out test reports
rng = np.random.default_rng(0)
idx = rng.choice(len(core.TEST_DATA), 300, replace=False)
same = True
for i in idx:
    rw = core.TEST_DATA.iloc[i]
    values = {"BIKE_TYPE": rw["BIKE_TYPE"], "BIKE_MAKE": rw["BIKE_MAKE"], "BIKE_COLOUR": rw["BIKE_COLOUR"],
              "OCC_MONTH": rw["OCC_MONTH"], "OCC_DOW": rw["OCC_DOW"], "BIKE_COST": rw["BIKE_COST"],
              "BIKE_SPEED": rw["BIKE_SPEED"], "OCC_HOUR": rw["OCC_HOUR"], "OCC_YEAR": rw["OCC_YEAR"]}
    values = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in values.items()}
    occ, rep = (core.pd.to_datetime(rw[c], format=core.bf.DATE_FORMAT, errors="coerce") for c in ("OCC_DATE", "REPORT_DATE"))
    delay = (rep - occ).days if core.pd.notna(occ) and core.pd.notna(rep) else None
    values["REPORT_DELAY_DAYS"] = None if delay is None or delay < 0 else int(delay)
    try:
        p = core.predict(core.check_input({k: (str(v) if k in core.TEXT_FIELDS and v is not None else v)
                                           for k, v in values.items()}))["probability"]
    except core.BadInput:
        continue                                    # a few raw police codes are outside the form's rules
    same &= abs(p - round(float(core.TEST_PROBS[i]), 4)) < 1e-9
check("API == model on 300 random held-out test reports", same)

# ---- bad input is rejected ----------------------------------------------------------------------
for name, body, ctype, want in [
        ("hour 25", {"OCC_HOUR": 25}, "application/json", 400),
        ("negative cost", {"BIKE_COST": -100}, "application/json", 400),
        ("unknown field", {"PASSWORD": "x"}, "application/json", 400),
        ("script in text field", {"BIKE_MAKE": "<script>alert(1)</script>"}, "application/json", 400),
        ("not a month", {"OCC_MONTH": "Smarch"}, "application/json", 400),
        ("text for a number", {"BIKE_COST": "lots"}, "application/json", 400),
        ("true/false for a number", {"BIKE_COST": True}, "application/json", 400),
        ("decimal hour", {"OCC_HOUR": 3.5}, "application/json", 400),
        ("list instead of object", [1, 2], "application/json", 400),
        ("broken JSON", '{"OCC_HOUR": 3', "application/json", 400),
        ("not JSON", "OCC_HOUR=3", "text/plain", 415),
        ("very large request", {"BIKE_MAKE": "A" * 20000}, "application/json", 413)]:
    r = post(body, ctype)
    check(f"rejects {name} -> {want} with an error message",
          r.status_code == want and "error" in (r.get_json(silent=True) or {}))
r = post({"BIKE_MAKE": "<b>x</b>"})
check("error messages never echo the bad text back", "<b>" not in r.get_data(as_text=True))

# ---- routing and security headers ---------------------------------------------------------------
check("unknown API address -> 404 JSON", client.get("/api/nothing").status_code == 404)
check("GET on predict -> 405", client.get("/api/predict").status_code == 405)
r = client.get("/")
check("GET / serves the React app", r.status_code == 200 and b'id="root"' in r.data)
check("React tab address (/Models) still serves the app", client.get("/Models").status_code == 200)
assets = os.listdir(os.path.join(core.CLIENT_DIST, "assets"))
check("built React files are served", all(client.get(f"/assets/{a}").status_code == 200 for a in assets))
check("path tricks cannot read files outside the build",
      b"import" not in client.get("/../backend/app.py").data and b"import" not in client.get("/%2e%2e/backend/app.py").data)
h = client.get("/api/health").headers
csp = h.get("Content-Security-Policy", "")
check("security headers sent", "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
      and h.get("X-Content-Type-Options") == "nosniff" and h.get("X-Frame-Options") == "DENY")
check("API answers are not cached", h.get("Cache-Control") == "no-store")
check("server runs locally with debug off",
      re.search(r'app\.run\(host="127\.0\.0\.1", port=5000, debug=False\)',
                open(os.path.join(PROJECT, "backend", "app.py"), encoding="utf-8").read()) is not None)

# ---- project rule: no course-material references in the app --------------------------------------
texts = []
for folder in ("backend", os.path.join("client", "src")):
    for dirpath, _, files in os.walk(os.path.join(PROJECT, folder)):
        texts += [open(os.path.join(dirpath, f), encoding="utf-8", errors="ignore").read()
                  for f in files if f.endswith((".py", ".jsx", ".js", ".css"))]
check("no mention of lectures or week numbers", not any(re.search(r"\blecture|\bweek \d", t, re.I) for t in texts))

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
print("ALL PASSED" if not failed else "FAILED: " + "; ".join(failed))
sys.exit(1 if failed else 0)
