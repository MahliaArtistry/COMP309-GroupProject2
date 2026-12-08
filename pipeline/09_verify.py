# -*- coding: utf-8 -*-
"""
STEP 9 - VERIFY (Reinaldo's discipline, automated)
Re-checks, from the saved files, that every rule of the pipeline really held:
same raw data everywhere, warehouse quality, no leaky rows, no report on both sides of the split,
choices frozen BEFORE the test was opened, the split unchanged since the freeze, and the saved
model unchanged since it was saved. Then fingerprints every output (SHA256SUMS.txt).

The same rules are checked for the hotspot model (step 8).
Run after steps 1-8. Exit code 1 if any check fails.
"""
from datetime import datetime
import pickle
import sys

import numpy as np
import pandas as pd

import common as c

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})


log = c.load_json(c.RUN_LOG)
raw_sha = c.sha256(c.RAW_CSV)
check("every step ran on the same raw file", all(e["dataset_sha256"] == raw_sha for e in log), f"sha256 {raw_sha[:12]}...")
steps_done = {e["step"] for e in log}
need = {"01_exploration", "02_cleaning", "03_warehouse", "04_split_and_transform", "05_feature_decisions", "06_models",
        "07_evaluation", "08_hotspots"}
check("all 8 steps have run",need <= steps_done, f"missing: {sorted(need - steps_done)}" if need - steps_done else "")

with c.warehouse() as con:
    dq = pd.read_sql("SELECT * FROM dq_results", con)
    leaky = con.execute("SELECT COUNT(*) FROM vw_model_dataset v JOIN silver_thefts s USING(theft_id) "
                        "WHERE s.RECORD_TYPE <> 'theft report' OR s.STATUS = 'UNKNOWN'").fetchone()[0]
check("warehouse: no failed critical data-quality check", not ((dq.level == "critical") & (dq.result == "FAIL")).any(),
      f"{int((dq.result == 'PASS').sum())} passed")
check("LEAK: no found/seized, police-initiated or UNKNOWN row in the model data", leaky == 0, f"{leaky} found")

df = c.load_model_dataset()
tr, te = set(df.loc[df.SPLIT == "train", "EVENT_UNIQUE_ID"]), set(df.loc[df.SPLIT == "test", "EVENT_UNIQUE_ID"])
check("no police report on both sides of the split", not (tr & te), f"{len(tr & te)} shared")
check("every modelling row is in train or test", df["SPLIT"].isin(["train", "test"]).all())

frozen = c.load_json(c.FROZEN)
frozen_sha = c.sha256(c.FROZEN)
check("split unchanged since the choices were frozen", frozen["split_sha256"] == c.sha256(c.DATA / "split.csv"))
tl = c.load_json(c.DATA / "test_log.json")
mine = [e for e in tl if e["frozen_sha256"] == frozen_sha]
check("the test was opened with the current frozen choice", len(mine) >= 1, f"{len(mine)} run(s)")
check("choices were frozen BEFORE the test was opened",
      all(datetime.fromisoformat(e["opened"]) > datetime.fromisoformat(frozen["frozen_at"]) for e in mine),
      f"frozen {frozen['frozen_at']}, first test {mine[0]['opened'] if mine else '-'}")
check("the test was never opened under a different frozen choice", len(mine) == len(tl),
      f"{len(tl) - len(mine)} other run(s) in test_log.json")

decisions = pd.read_csv(c.TAB / "05_column_decisions.csv")
check("all 35 raw columns have a written decision", set(decisions["raw_column"]) == set(c.load_raw().columns))

expected = (c.MODEL_DIR / "model.sha256").read_text(encoding="utf-8").split()[0]
check("model.pkl unchanged since it was saved", c.sha256(c.MODEL_DIR / "model.pkl") == expected)
with open(c.MODEL_DIR / "model.pkl", "rb") as f:
    bundle = pickle.load(f)
check("saved model belongs to the current frozen choice", bundle["frozen_sha256"] == frozen_sha)
check("deployed model was trained on training bikes only (test bikes are unseen for the API)",
      bundle.get("trained_on_rows") == int((df.SPLIT == "train").sum()),
      f"{bundle.get('trained_on_rows')} rows vs {int((df.SPLIT == 'train').sum())} training bikes")
sample = df.sample(500, random_state=c.SEED)
p = bundle["model"].predict_proba(sample[c.all_columns(bundle["features"])])[:, 1]
check("saved model gives valid probabilities", bool(((p >= 0) & (p <= 1)).all()))
check("saved model's average chance is realistic (0.3%-2%)", 0.003 < p.mean() < 0.02, f"{p.mean() * 100:.2f}%")

# --- hotspot model (step 8): same discipline ---
hot_frozen = c.load_json(c.DATA / "hotspot_frozen.json")
hot_sha = c.sha256(c.DATA / "hotspot_frozen.json")
check("hotspot: data unchanged since the choice was frozen",
      hot_frozen["counts_sha256"] == c.sha256(c.DATA / "hotspot_counts.csv"))
hot_log = c.load_json(c.DATA / "hotspot_test_log.json")
hot_mine = [e for e in hot_log if e["frozen_sha256"] == hot_sha]
check("hotspot: choice frozen BEFORE its test months were opened",
      len(hot_mine) >= 1 and all(datetime.fromisoformat(e["opened"]) > datetime.fromisoformat(hot_frozen["frozen_at"])
                                 for e in hot_mine), f"{len(hot_mine)} run(s)")
check("hotspot: test never opened under a different frozen choice", len(hot_mine) == len(hot_log),
      f"{len(hot_log) - len(hot_mine)} other run(s)")
with c.warehouse() as con:
    n_theft = con.execute("SELECT COUNT(*) FROM fact_theft WHERE record_type = 'theft report' AND "
                          "(exclusion_reason IS NULL OR exclusion_reason = 'outcome UNKNOWN')").fetchone()[0]
counts_sum = int(pd.read_csv(c.DATA / "hotspot_counts.csv", index_col=0).to_numpy().sum())
check("hotspot: counts use only real theft reports (no found/seized or police-initiated rows)", counts_sum <= n_theft,
      f"{counts_sum:,} counted of {n_theft:,} theft reports")
hot_expected = (c.MODEL_DIR / "hotspot_model.sha256").read_text(encoding="utf-8").split()[0]
check("hotspot_model.pkl unchanged since it was saved", c.sha256(c.MODEL_DIR / "hotspot_model.pkl") == hot_expected)
with open(c.MODEL_DIR / "hotspot_model.pkl", "rb") as f:
    hot = pickle.load(f)
check("hotspot model belongs to the current frozen choice", hot["frozen_sha256"] == hot_sha)
fc = hot["forecast"]
check("hotspot forecast: one non-negative value per neighbourhood",
      fc["NEIGHBOURHOOD"].is_unique and bool((fc["forecast"] >= 0).all()), f"{len(fc)} neighbourhoods")

res = pd.DataFrame(checks)
c.section("VERIFICATION")
print(res.to_string(index=False))
res.to_csv(c.TAB / "09_verification.csv", index=False)
failed = int((res.result == "FAIL").sum())
print(f"\n{len(res) - failed} of {len(res)} checks passed.")
c.log_run("09_verify", checks=len(res), failed=failed)

# fingerprint every output LAST, so nothing changes after it is hashed
files = sorted(f for f in c.OUT.rglob("*") if f.is_file() and f.name != "SHA256SUMS.txt")
(c.OUT / "SHA256SUMS.txt").write_text("".join(f"{c.sha256(f)}  {f.relative_to(c.OUT).as_posix()}\n" for f in files),
                                      encoding="utf-8")
print(f"Fingerprinted {len(files)} output files -> outputs/SHA256SUMS.txt")
sys.exit(1 if failed else 0)
