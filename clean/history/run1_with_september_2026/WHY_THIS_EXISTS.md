# Run 1 (kept for honesty)

The full pipeline (steps 1-9) was first run on 2026-12-07 with **September 2026 included**.
The data file ends on 2026-09-30, so September 2026 is an incomplete month:
thefts from its last days are reported later (not in the file), and its bikes had only days to be recovered.

The hotspot model (step 8) already dropped that month. For consistency, and because a partly observed
month biases the recovery label, the recovery model's data was changed to whole months only
(January 2014 - August 2026), and the pipeline was re-run from step 1 (run 2 = the official results).

Nothing else was changed between run 1 and run 2: same features, candidates, settings and selection rules.
The decision to re-run was made for the data reason above, NOT because of run 1's test scores,
and run 2 was declared the official run before its results were seen.

Run 1 test results (both test sets were opened once in run 1; files in this folder):

| Model | Run 1 test result |
|---|---|
| Recovery: Random Forest (chosen) | ROC-AUC 0.592 (95% 0.506-0.669); High tier 1.80% recovered = 2.4x average |
| Recovery: Logistic Regression | ROC-AUC 0.626 |
| Hotspot: Poisson regression (chosen) | top 10% of neighbourhoods held 52% of thefts; MAE 0.88 |
