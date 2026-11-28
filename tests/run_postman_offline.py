# -*- coding: utf-8 -*-
"""
Replays backend/postman/Bicycle_Theft_API.postman_collection.json against backend/app.py
(Flask test client, no server needed) and checks the same things the Postman tests check.

    python tests/run_postman_offline.py
"""
import json
import os
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "backend"))
sys.argv = sys.argv[:1]
import app as core  # noqa: E402

client = core.app.test_client()
col = json.load(open(os.path.join(PROJECT, "backend", "postman", "Bicycle_Theft_API.postman_collection.json"),
                     encoding="utf-8"))


def items(node):
    for it in node["item"]:
        yield from (items(it) if "item" in it else [it])


fails = 0
for it in items(col):
    req = it["request"]
    path = req["url"]["raw"].replace("{{base_url}}", "")
    headers = {h["key"]: h["value"] for h in req.get("header", [])}
    body = req.get("body", {}).get("raw")
    r = client.open(path, method=req["method"], data=body, headers=headers)
    tests = " ".join(it["event"][0]["script"]["exec"])
    want = 200
    for code in (400, 413, 415):
        if f"status({code})" in tests:
            want = code
    ok = r.status_code == want
    js = r.get_json(silent=True) or {}
    if ok and want == 200 and path == "/api/predict":
        p = js.get("probability")
        ok = (isinstance(p, (int, float)) and 0 <= p <= 1 and js.get("prediction") in ("LIKELY RECOVERED", "UNLIKELY")
              and (js["prediction"] == "LIKELY RECOVERED") == (p >= js["threshold"]))
    if ok and want == 200 and path == "/api/health":
        ok = js.get("status") == "ok"
    if ok and want != 200:
        ok = "error" in js
    fails += not ok
    extra = f"p={js.get('probability')} {js.get('prediction')}" if path == "/api/predict" and want == 200 else js.get("error", "")
    print(f"{'PASS' if ok else 'FAIL'}  {r.status_code}  {it['name'][:60]:60}  {str(extra)[:60]}")
print("\nALL PASSED" if not fails else f"\n{fails} FAILED")
sys.exit(1 if fails else 0)
