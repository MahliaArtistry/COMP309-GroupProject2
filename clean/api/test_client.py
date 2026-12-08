# -*- coding: utf-8 -*-
"""
TEST CLIENT - sends TEST bikes (never used to train the model) to the API, like a real user would.

    python app.py                              (in one terminal: start the API)
    python test_client.py                      (in another: 1,000 test bikes incl. every recovered one)
    python test_client.py --all                every test bike
    python test_client.py --inprocess          no server needed (Flask's built-in test client)

Checks:
  1. the API answers every request (HTTP 200) and rejects bad input (HTTP 400)
  2. the API's chance for each bike equals the chance step 7 computed offline for the same bike
     (proves the deployed, pickled model is the evaluated one)
  3. scores the API's answers: ROC-AUC and recovery rate per tier on these unseen bikes
Writes outputs/tables/api_test_client.csv
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:5000")
ap.add_argument("--n", type=int, default=1000, help="test bikes to send (every recovered one is always included)")
ap.add_argument("--all", action="store_true", help="send every test bike")
ap.add_argument("--inprocess", action="store_true", help="use Flask's test client instead of a running server")
args = ap.parse_args()

if args.inprocess:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app import app  # noqa: E402
    flask_client = app.test_client()


def call(method, path, body=None):
    if args.inprocess:
        r = flask_client.open(path, method=method, json=body)
        return r.status_code, r.get_json()
    req = urllib.request.Request(args.url + path, method=method, headers={"Content-Type": "application/json"},
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


# --- 1. the API is up, and refuses bad input
status, health = call("GET", "/api/health")
assert status == 200, f"API not reachable at {args.url} - start it with: python app.py"
print("health:", health["status"], "|", health["recovery_model"], "|", health["hotspot_model"])
bad = [({"BIKE_COST": "a lot"}, "text where a number is needed"), ({"OCC_HOUR": 30}, "hour out of range"),
       ({"COLOUR": "red"}, "unknown field"), ({}, "empty report")]
for body, what in bad:
    s, _ = call("POST", "/api/predict", body)
    print(f"  bad input ({what}) -> HTTP {s}", "OK" if s == 400 else "UNEXPECTED")
    assert s == 400

# --- 2. test bikes -> API
df = c.load_model_dataset()
test = df[df.SPLIT == "test"]
if not args.all and args.n < len(test):
    pos = test[test.RECOVERED == 1]
    neg = test[test.RECOVERED == 0].sample(args.n - len(pos), random_state=c.SEED)
    test = pd.concat([pos, neg])
raw = c.load_raw().set_index("OBJECTID").loc[test["theft_id"]]
occ = pd.to_datetime(raw["OCC_DATE"], format=c.DATE_FORMAT, errors="coerce")
rep = pd.to_datetime(raw["REPORT_DATE"], format=c.DATE_FORMAT, errors="coerce")
raw["REPORT_DELAY_DAYS"] = (rep - occ).dt.days.clip(lower=0)
in_box = (raw["LAT_WGS84"].between(*c.TORONTO_BOX["lat"]) & raw["LONG_WGS84"].between(*c.TORONTO_BOX["lon"]))


def report_for(theft_id):
    r = raw.loc[theft_id]
    out = {}
    for f in c.INPUT_FIELDS:
        v = r[f]
        if f in ("LAT_WGS84", "LONG_WGS84") and not in_box.loc[theft_id]:
            continue                                   # the police file's 0,0 placeholders are not locations
        if pd.isna(v):
            continue
        out[f] = v.item() if hasattr(v, "item") else v
    if "BIKE_COST" in out:
        out["BIKE_COST"] = min(max(out["BIKE_COST"], 0), 100_000)    # model caps at 15,000 anyway
    if "BIKE_SPEED" in out and not 0 <= out["BIKE_SPEED"] <= 99:
        out.pop("BIKE_SPEED") if out["BIKE_SPEED"] < 0 else out.update(BIKE_SPEED=99)
    return out


print(f"\nSending {len(test):,} test bikes ({int(test.RECOVERED.sum())} recovered) to the API...")
rows = []
for k, (tid, y) in enumerate(zip(test["theft_id"], test["RECOVERED"]), 1):
    s, d = call("POST", "/api/predict", report_for(tid))
    rows.append({"theft_id": tid, "RECOVERED": int(y), "http": s, "api_chance_%": d.get("chance_of_recovery_%"),
                 "api_tier": d.get("priority_tier"), "error": None if s == 200 else d})
    if k % 250 == 0:
        print(f"  {k:,} sent")
res = pd.DataFrame(rows)
ok = res["http"] == 200
print(f"HTTP 200 for {ok.sum():,} of {len(res):,} requests")

# --- 3. same answers as step 7 (offline), and scores on unseen bikes
offline = pd.read_csv(c.DATA / "test_predictions.csv")[["theft_id", "chance_calibrated", "tier"]]
res = res.merge(offline, on="theft_id", how="left")
res["offline_chance_%"] = res["chance_calibrated"] * 100
diff = (res["api_chance_%"] - res["offline_chance_%"]).abs()
same = diff <= 0.01                                    # API rounds to 2 decimals
print(f"API chance equals step 7's offline chance (within rounding) for {same.sum():,} of {ok.sum():,} bikes; "
      f"tier identical for {(res['api_tier'] == res['tier']).sum():,}")
if (~same & ok).any():
    print(f"  {(~same & ok).sum()} bikes differ - inspect them in outputs/tables/api_test_client.csv")

r = res[ok]
auc = roc_auc_score(r["RECOVERED"], r["api_chance_%"])
tiers = r.groupby("api_tier")["RECOVERED"].agg(bikes="size", recovered="sum").reindex(["High", "Medium", "Low"])
tiers["rate_%"] = (tiers["recovered"] / tiers["bikes"] * 100).round(2)
print(f"\nROC-AUC of the API's answers on these unseen test bikes: {auc:.3f}")
print("Recovery rate by the tier the API gave:\n" + tiers.to_string())
if not args.all:
    print("(sample keeps every recovered bike, so tier RATES are higher than in the full test set; ROC-AUC is not affected)")
res.drop(columns=["chance_calibrated"]).to_csv(c.TAB / "api_test_client.csv", index=False)
print("Saved outputs/tables/api_test_client.csv")

# Postman data file: 20 unseen test bikes (5 recovered) for request 9 of the collection
good = res[ok & same]
pick = pd.concat([good[good.RECOVERED == 1].head(5), good[good.RECOVERED == 0].head(15)])
data_file = Path(__file__).resolve().parent / "postman" / "test_bikes_data.json"
data_file.write_text(json.dumps([{"theft_id": int(t), "recovered": int(y), "offline_chance_pct": round(float(o), 2),
                                  "report": json.dumps(report_for(t))}
                                 for t, y, o in zip(pick.theft_id, pick.RECOVERED, pick["offline_chance_%"])], indent=1),
                     encoding="utf-8")
print(f"Saved {data_file.relative_to(c.HERE)} ({len(pick)} test bikes for the Postman Collection Runner)")
