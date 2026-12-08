# -*- coding: utf-8 -*-
"""
PREDICT - how likely is a stolen bike to be recovered?  (uses the model saved by step 7)

Examples (run from the pipeline/ folder):
    python predict.py --example
    python predict.py --json "{\"BIKE_TYPE\": \"RG\", \"BIKE_MAKE\": \"GIANT\", \"BIKE_COST\": 800,
                               \"OCC_YEAR\": 2025, \"OCC_MONTH\": \"June\", \"OCC_DOW\": \"Monday\",
                               \"OCC_HOUR\": 14, \"REPORT_DELAY_DAYS\": 0}"

Every field is optional; give what the victim knows. Allowed fields: see common.INPUT_FIELDS.
The answer is a calibrated chance, how it compares with the average stolen bike, and a
priority tier (High = top 10% of reports, Medium = next 20%, Low = the rest).

SAFETY: pickle can run code while loading, so the model's SHA-256 fingerprint is checked first.
"""
import argparse
import json
import pickle

import common as c


def load_model():
    expected = (c.MODEL_DIR / "model.sha256").read_text(encoding="utf-8").split()[0]
    if c.sha256(c.MODEL_DIR / "model.pkl") != expected:
        raise SystemExit("REFUSING: model.pkl does not match model.sha256 (file changed or replaced).")
    with open(c.MODEL_DIR / "model.pkl", "rb") as f:          # safe: fingerprint checked above
        return pickle.load(f)


def predict(report, bundle):
    raw = c.report_to_frame(report)
    X = c.clean_features(raw, bundle["make_map"])[c.all_columns(bundle["features"])]
    # the model was trained on rows read from the SQLite warehouse, where a blank text value is None;
    # give a new report's blanks the same form so it is encoded exactly like the training/test rows
    feats = bundle["features"]
    for col in dict.fromkeys(feats["cat"] + feats["te"] + feats.get("freq", [])):
        X[col] = X[col].astype(object).where(X[col].notna(), None)
    chance = float(bundle["model"].predict_proba(X)[0, 1])
    cut = bundle["tier_cutoffs"]
    tier = "High" if chance >= cut["high"] else "Medium" if chance >= cut["medium"] else "Low"
    tier_rates = {t["tier"]: t for t in bundle["test_scores"]["tiers"]}
    used = [f for f in c.INPUT_FIELDS if f in report]
    return {"chance_of_recovery_%": round(chance * 100, 2),
            "times_the_average_bike": round(chance / bundle["base_rate"], 2),
            "average_stolen_bike_%": round(bundle["base_rate"] * 100, 2),
            "priority_tier": tier,
            "tier_track_record": f"{tier}-priority test bikes were recovered {tier_rates[tier]['rate_%']:.2f}% of the time "
                                 f"({tier_rates[tier]['recovered']:.0f} of {tier_rates[tier]['bikes']:.0f})",
            "fields_used": used, "fields_missing": [f for f in c.INPUT_FIELDS if f not in report],
            "model": bundle["model_name"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chance that a reported stolen bike is recovered")
    ap.add_argument("--json", help="the report as JSON (police field names)")
    ap.add_argument("--example", action="store_true", help="run three example reports")
    args = ap.parse_args()
    bundle = load_model()
    reports = [json.loads(args.json)] if args.json else [
        {"BIKE_TYPE": "RG", "BIKE_MAKE": "GIANT", "BIKE_COLOUR": "BLK", "BIKE_COST": 800, "BIKE_SPEED": 21,
         "OCC_YEAR": 2025, "OCC_MONTH": "June", "OCC_DOW": "Monday", "OCC_HOUR": 14, "REPORT_DELAY_DAYS": 0},
        {"BIKE_TYPE": "EL", "BIKE_MAKE": "DAYMAK", "BIKE_COST": 1800, "BIKE_SPEED": 32,
         "OCC_YEAR": 2025, "OCC_MONTH": "August", "OCC_DOW": "Saturday", "OCC_HOUR": 22, "REPORT_DELAY_DAYS": 0},
        {"BIKE_TYPE": "MT", "BIKE_MAKE": "SUPERCYCLE", "BIKE_COST": 150, "OCC_YEAR": 2025,
         "OCC_MONTH": "October", "OCC_DOW": "Tuesday", "OCC_HOUR": 9, "REPORT_DELAY_DAYS": 20}]
    if not args.json and not args.example:
        print("No --json given: running the examples (see --help).")
    for r in reports:
        print("\nREPORT:", json.dumps(r))
        print(json.dumps(predict(r, bundle), indent=2))
