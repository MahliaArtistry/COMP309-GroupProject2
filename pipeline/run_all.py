# -*- coding: utf-8 -*-
"""Run the whole clean pipeline in order (about 25 minutes). Stops at the first step that fails.
    python pipeline/run_all.py            -> steps 1-9, then example predictions
    python pipeline/run_all.py 6          -> start at step 6 (earlier outputs must exist)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_exploration.py", "02_cleaning.py", "03_warehouse.py", "04_split_and_transform.py",
         "05_feature_decisions.py", "06_models.py", "07_evaluation.py", "08_hotspots.py", "09_verify.py"]
start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for script in STEPS[start - 1:]:
    print(f"\n######## {script}", flush=True)
    if subprocess.run([sys.executable, "-W", "ignore", script], cwd=HERE).returncode != 0:
        sys.exit(f"STOPPED: {script} failed")
subprocess.run([sys.executable, "-W", "ignore", "predict.py", "--example"], cwd=HERE)
