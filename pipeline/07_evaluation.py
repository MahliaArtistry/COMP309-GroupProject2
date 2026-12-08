# -*- coding: utf-8 -*-
"""
STEP 7 - MODEL SCORING AND EVALUATION (the test bikes are used here, once)
Professor's checklist: model scoring and evaluation; select and recommend the best model.

TEST LOCK: this step only runs if step 6 froze its choices (frozen_selection.json) and the split
has not changed since. Every run is logged in outputs/data/test_log.json with the fingerprint of
the frozen file, so anyone can check the choice came BEFORE the test (step 8 does).

1. Every frozen model (3 models x 2 feature sets) + a baseline, scored on the test bikes:
   ROC-AUC with 95% interval, average precision, share of recoveries in the top 10%,
   accuracy / precision / recall / F1 / confusion matrix at the frozen top-10% cut-off.
2. The chosen model, calibrated: is its "chance of recovery" realistic? (Brier score,
   calibration table, priority tiers with observed recovery rates)
3. Forward in time: learn from 2014-2022, predict 2023-2026 (how the model is really used).
4. What drives the prediction (permutation importance) + Folium map of predicted chance.
5. FINAL MODEL: the chosen, calibrated pipeline trained on the TRAINING bikes only - the exact model
   the test scores describe - saved for the API, so test bikes sent to the API were never used to train it.

Input : warehouse view, split.csv, frozen_selection.json
Output: outputs/model/model.pkl (+ .sha256), outputs/data/test_predictions.csv, test_log.json,
        outputs/tables/07_*, outputs/figures/07_*, outputs/maps/07_predicted_chance.html
"""
# %% Setup + TEST LOCK
from datetime import datetime
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

import common as c

if not c.FROZEN.exists():
    raise SystemExit("TEST LOCK: run step 6 first - no frozen_selection.json, so the test set stays closed.")
frozen = c.load_json(c.FROZEN)
if frozen["split_sha256"] != c.sha256(c.DATA / "split.csv"):
    raise SystemExit("TEST LOCK: split.csv changed after the choices were frozen - re-run step 6.")
frozen_sha = c.sha256(c.FROZEN)
test_log_path = c.DATA / "test_log.json"
test_log = c.load_json(test_log_path) if test_log_path.exists() else []
earlier = [e for e in test_log if e["frozen_sha256"] != frozen_sha]
if earlier:
    print(f"NOTE: the test set was opened {len(earlier)} time(s) before with a DIFFERENT frozen choice - "
          "this is recorded in test_log.json.")

df = c.load_model_dataset()
train, test = df[df.SPLIT == "train"].reset_index(drop=True), df[df.SPLIT == "test"].reset_index(drop=True)
y_tr, y_te = train["RECOVERED"].to_numpy(), test["RECOVERED"].to_numpy()
CHOSEN = frozen["chosen"]["model"]
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest"]
SETS = list(frozen["feature_sets"])
findings = []
print(f"Test bikes: {len(y_te):,} ({y_te.sum()} recovered). Frozen at {frozen['frozen_at']}; chosen: {CHOSEN} (final features)")

# %% 1. Every frozen model on the test bikes
c.section("1. TEST SCORES (every frozen model, used once)")
probs, fitted, rows = {}, {}, []
for set_name in SETS:
    for m in MODELS:
        key = f"{set_name} | {m}"
        pipe, cols = c.frozen_pipeline(frozen, set_name, m)
        fitted[key] = (pipe.fit(train[c.all_columns(cols)], y_tr), cols)
        probs[key] = pipe.predict_proba(test[c.all_columns(cols)])[:, 1]
base = DummyClassifier(strategy="prior").fit(train[["OCC_YEAR"]], y_tr)
probs["baseline | always 'not recovered'"] = base.predict_proba(test[["OCC_YEAR"]])[:, 1]

for key, p in probs.items():
    cut = frozen["flag_cutoff_top10"].get(key, 0.5)
    flag = (p >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, flag, labels=[0, 1]).ravel()
    lo, hi = c.bootstrap_ci(y_te, p) if key.startswith(("final", "with")) else (0.5, 0.5)
    rows.append({"feature_set": key.split(" | ")[0], "model": key.split(" | ")[1], "roc_auc": roc_auc_score(y_te, p),
                 "roc_auc_low": lo, "roc_auc_high": hi, "avg_precision": average_precision_score(y_te, p),
                 "top10_capture": c.top_share(y_te, p), "cutoff": cut, "accuracy": accuracy_score(y_te, flag),
                 "precision": precision_score(y_te, flag, zero_division=0), "recall": recall_score(y_te, flag),
                 "f1": f1_score(y_te, flag, zero_division=0), "TN": tn, "FP": fp, "FN": fn, "TP": tp})
scores = pd.DataFrame(rows)
print(scores.drop(columns=["cutoff"]).round(3).to_string(index=False))
c.save_table(scores.round(4), "07_test_scores", index=False)
ch = scores[(scores.feature_set == "final") & (scores.model == CHOSEN)].iloc[0]
bl = scores[scores.feature_set == "baseline"].iloc[0]
findings.append(f"Baseline (always 'not recovered'): accuracy {bl.accuracy * 100:.1f}%, finds 0 of {y_te.sum()} recovered "
                f"bikes, ROC-AUC 0.500 -> accuracy is the wrong measure here.")
findings.append(f"CHOSEN {CHOSEN} (frozen before the test): test ROC-AUC {ch.roc_auc:.3f} (95% {ch.roc_auc_low:.3f}-"
                f"{ch.roc_auc_high:.3f}), average precision {ch.avg_precision:.4f} = {ch.avg_precision / y_te.mean():.1f}x random; "
                f"its top 10% holds {ch.top10_capture * 100:.0f}% of the recovered bikes.")
findings.append(f"Flagging the top 10% (frozen cut-off): {int(ch.TP)} of {y_te.sum()} recovered bikes found, "
                f"{int(ch.FP):,} false alarms (precision {ch.precision * 100:.1f}%, recall {ch.recall * 100:.0f}%).")
for m in MODELS:
    a = scores[(scores.feature_set == "final") & (scores.model == m)].iloc[0]
    b = scores[(scores.feature_set == "with detailed place") & (scores.model == m)].iloc[0]
    findings.append(f"{m}: test ROC-AUC {a.roc_auc:.3f} with final features vs {b.roc_auc:.3f} with detailed place added.")

# paired bootstrap: is the chosen model really better than the others on these test bikes?
rng = np.random.default_rng(c.SEED)
idx = [i for i in (rng.integers(0, len(y_te), len(y_te)) for _ in range(2000)) if y_te[i].sum() > 0]
pairs = []
for other in [f"final | {m}" for m in MODELS if m != CHOSEN] + [f"with detailed place | {CHOSEN}"]:
    d = [roc_auc_score(y_te[i], probs[f"final | {CHOSEN}"][i]) - roc_auc_score(y_te[i], probs[other][i]) for i in idx]
    pairs.append({"chosen": CHOSEN, "versus": other, "auc_difference": np.mean(d), "low": np.percentile(d, 2.5),
                  "high": np.percentile(d, 97.5), "clear_difference": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)})
pairs = pd.DataFrame(pairs).round(4)
print("\nPaired bootstrap (chosen minus other):\n" + pairs.to_string(index=False))
c.save_table(pairs, "07_paired_differences", index=False)
findings.append("Paired test differences (chosen minus other, 95% interval): " + "; ".join(
    f"vs {r.versus}: {r.auc_difference:+.3f} ({r.low:+.3f} to {r.high:+.3f})" for r in pairs.itertuples()) + ".")

# %% 2. Calibrated chance + priority tiers (the answer a user sees)
c.section("2. IS THE 'CHANCE OF RECOVERY' REALISTIC? (calibrated chosen model)")
pipe, cols = c.frozen_pipeline(frozen, "final", CHOSEN)
cal = CalibratedClassifierCV(pipe, method="sigmoid", cv=c.grouped_folds(y_tr, train["EVENT_UNIQUE_ID"].to_numpy(), seed=c.SEED + 10))
cal.fit(train[c.all_columns(cols)], y_tr)
p_cal = cal.predict_proba(test[c.all_columns(cols)])[:, 1]
raw_chosen = probs[f"final | {CHOSEN}"]
brier = {"raw model": c.brier(y_te, raw_chosen), "calibrated model": c.brier(y_te, p_cal),
         "everyone gets the average": c.brier(y_te, np.full(len(y_te), y_tr.mean()))}
print("Brier score (lower = better probabilities):", {k: round(v, 6) for k, v in brier.items()})
bins = pd.qcut(p_cal, 5, duplicates="drop")
calib = pd.DataFrame({"p": p_cal, "y": y_te}).groupby(bins, observed=True).agg(
    bikes=("y", "size"), predicted_chance_pct=("p", lambda s: s.mean() * 100), actual_rate_pct=("y", lambda s: s.mean() * 100))
print(calib.round(3).to_string())
c.save_table(calib.round(4), "07_calibration")

cut = frozen["chosen"]["tiers"]["cutoffs"]
tier = np.where(p_cal >= cut["high"], "High", np.where(p_cal >= cut["medium"], "Medium", "Low"))
tiers = pd.DataFrame({"tier": tier, "y": y_te}).groupby("tier")["y"].agg(bikes="size", recovered="sum").reindex(["High", "Medium", "Low"])
tiers["rate_%"] = tiers["recovered"] / tiers["bikes"] * 100
ci = [c.wilson(k, n) for k, n in zip(tiers["recovered"], tiers["bikes"])]
tiers["low_%"], tiers["high_%"] = [a[0] * 100 for a in ci], [a[1] * 100 for a in ci]
tiers["times_average"] = tiers["rate_%"] / (y_te.mean() * 100)
tiers["share_of_recovered_%"] = tiers["recovered"] / y_te.sum() * 100
print("\nPriority tiers on the test bikes (cut-offs frozen from training):\n" + tiers.round(2).to_string())
c.save_table(tiers.round(3), "07_tiers_test")
findings.append(f"Calibrated chance: average {p_cal.mean() * 100:.2f}% vs actual {y_te.mean() * 100:.2f}%. Brier "
                f"{brier['calibrated model']:.5f} vs {brier['everyone gets the average']:.5f} for 'everyone gets the average' "
                "-> individual percentages are only slightly better than the average; use the TIERS.")
findings.append("Test tiers: " + "; ".join(f"{t} {r.bikes:,} bikes, {r.recovered} recovered = {r['rate_%']:.2f}% "
                                         f"({r.times_average:.1f}x average)" for t, r in tiers.iterrows()) + ".")

# %% 3. Forward in time: learn 2014-2022, predict 2023-2026
c.section("3. FORWARD IN TIME (train <= 2022, test 2023+)")
past, future = df[df.OCC_YEAR < c.FUTURE_FROM], df[df.OCC_YEAR >= c.FUTURE_FROM]
fwd = []
for set_name in SETS:
    for m in MODELS:
        pipe, cols = c.frozen_pipeline(frozen, set_name, m)
        p = pipe.fit(past[c.all_columns(cols)], past["RECOVERED"]).predict_proba(future[c.all_columns(cols)])[:, 1]
        lo, hi = c.bootstrap_ci(future["RECOVERED"].to_numpy(), p)
        fwd.append({"feature_set": set_name, "model": m, "roc_auc": roc_auc_score(future["RECOVERED"], p), "low": lo, "high": hi,
                    "top10_capture": c.top_share(future["RECOVERED"].to_numpy(), p)})
fwd = pd.DataFrame(fwd)
print(f"past: {len(past):,} bikes ({past.RECOVERED.sum()} recovered); future: {len(future):,} ({future.RECOVERED.sum()} recovered)")
print(fwd.round(3).to_string(index=False))
c.save_table(fwd.round(4), "07_forward_in_time", index=False)
f_ch = fwd[(fwd.feature_set == "final") & (fwd.model == CHOSEN)].iloc[0]
findings.append(f"Forward in time (learn 2014-2022, predict {future.RECOVERED.sum()} recoveries in 2023-2026): {CHOSEN} "
                f"ROC-AUC {f_ch.roc_auc:.3f} ({f_ch.low:.3f}-{f_ch.high:.3f}); "
                + "; ".join(f"{r.model} ({r.feature_set}) {r.roc_auc:.3f}" for r in fwd.itertuples() if not (r.feature_set == "final" and r.model == CHOSEN)) + ".")

# %% 4. Charts
c.section("4. CHARTS")
COLOURS = dict(zip(MODELS, [c.BLUE, c.ORANGE, c.AQUA]))
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for m in MODELS:
    fpr, tpr, _ = roc_curve(y_te, probs[f"final | {m}"])
    axes[0].plot(fpr, tpr, color=COLOURS[m], label=f"{m} ({roc_auc_score(y_te, probs[f'final | {m}']):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, probs[f"final | {m}"])
    axes[1].plot(rc, pr, color=COLOURS[m], label=f"{m} (AP {average_precision_score(y_te, probs[f'final | {m}']):.3f})")
axes[0].plot([0, 1], [0, 1], color=c.GREY, ls="--", lw=1.2, label="random guessing (0.500)")
axes[0].set_xlabel("false alarm rate")
axes[0].set_ylabel("share of recovered bikes found")
axes[0].set_title("ROC curves - test bikes, final features")
axes[1].axhline(y_te.mean(), color=c.GREY, ls="--", lw=1.2, label=f"random guessing ({y_te.mean():.3f})")
axes[1].set_xlabel("recall")
axes[1].set_ylabel("precision")
axes[1].set_title("Precision-recall curves")
for ax in axes:
    ax.legend(loc="upper right" if ax is axes[1] else "lower right")
c.save_fig("07_roc_pr_curves")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, m in zip(axes, MODELS):
    r = scores[(scores.feature_set == "final") & (scores.model == m)].iloc[0]
    mat = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(mat, cmap="Blues", vmax=mat.max() * 1.3)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center", color=c.INK, fontsize=12)
    ax.set_xticks([0, 1], ["not flagged", "flagged (top 10%)"])
    ax.set_yticks([0, 1], ["not recovered", "recovered"])
    ax.set_title(f"{m}\nfound {int(r.TP)} of {int(r.TP + r.FN)}, {int(r.FP):,} false alarms")
c.save_fig("07_confusion_matrices")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(calib["predicted_chance_pct"], calib["actual_rate_pct"], "o-", color=c.BLUE, label="calibrated model")
lim = max(calib["predicted_chance_pct"].max(), calib["actual_rate_pct"].max()) * 1.15
axes[0].plot([0, lim], [0, lim], color=c.GREY, ls="--", lw=1.2, label="perfect")
axes[0].set_xlabel("predicted chance (%)")
axes[0].set_ylabel("actual recovery rate (%)")
axes[0].set_title("Calibration - 5 groups of test bikes")
axes[0].legend()
axes[1].bar(tiers.index, tiers["rate_%"], color=c.BLUE, width=0.55,
            yerr=[tiers["rate_%"] - tiers["low_%"], tiers["high_%"] - tiers["rate_%"]], ecolor=c.GREY, capsize=4)
axes[1].axhline(y_te.mean() * 100, color=c.ORANGE, ls="--", lw=1.2, label="average")
for i, (t, r) in enumerate(tiers.iterrows()):
    axes[1].text(i, r["high_%"], f"{int(r['recovered'])}/{int(r['bikes']):,}", ha="center", va="bottom", color=c.INK)
axes[1].set_ylabel("% recovered (95% interval)")
axes[1].set_title("Priority tiers on the test bikes")
axes[1].legend()
c.save_fig("07_calibration_and_tiers")

fig, ax = plt.subplots(figsize=(9, 3.8))
for k, (set_name, colour) in enumerate(zip(SETS, [c.BLUE, c.ORANGE])):
    r = fwd[fwd.feature_set == set_name]
    ax.errorbar(r["roc_auc"], np.arange(3) + (k - 0.5) * 0.25, xerr=[r["roc_auc"] - r["low"], r["high"] - r["roc_auc"]],
                fmt="o", color=colour, ecolor=colour, capsize=3, label=f"{set_name} features")
ax.set_yticks(range(3), MODELS)
ax.axvline(0.5, color=c.GREY, ls="--", lw=1.2)
ax.set_xlabel("ROC-AUC on 2023-2026 thefts (95% interval)")
ax.set_title("Forward in time: learn from 2014-2022, predict 2023-2026")
ax.legend(loc="lower right")
c.save_fig("07_forward_in_time")

# %% 5. What drives the chosen model? (permutation importance on the test bikes)
c.section("5. WHAT DRIVES THE PREDICTION")
model_c, cols_c = fitted[f"final | {CHOSEN}"]
pi = permutation_importance(model_c, test[c.all_columns(cols_c)], y_te, scoring="roc_auc", n_repeats=10,
                            random_state=c.SEED, n_jobs=1)
imp = pd.DataFrame({"feature": c.all_columns(cols_c), "auc_drop": pi.importances_mean, "sd": pi.importances_std}
                   ).sort_values("auc_drop", ascending=False)
print(imp.round(4).to_string(index=False))
c.save_table(imp.round(4), "07_feature_importance", index=False)
fig, ax = plt.subplots(figsize=(8, 5))
t = imp.iloc[::-1]
ax.barh(t["feature"], t["auc_drop"], xerr=t["sd"], color=[c.BLUE if v > 0 else c.GREY for v in t["auc_drop"]],
        ecolor=c.GREY, height=0.6)
ax.axvline(0, color=c.INK_2, lw=1)
ax.set_xlabel("ROC-AUC lost when the feature is shuffled")
ax.set_title(f"What drives the {CHOSEN}")
c.save_fig("07_feature_importance")
findings.append("Most important (permutation, test): " + ", ".join(f"{r.feature} ({r.auc_drop:+.3f})" for r in imp.head(5).itertuples()) + ".")

# %% 6. Folium map: predicted chance by neighbourhood (test bikes)
c.section("6. FOLIUM PREDICTION MAP")
import folium  # noqa: E402

geo = test.assign(chance=p_cal, tier=tier).dropna(subset=["LATITUDE", "LONGITUDE", "NEIGHBOURHOOD"])
hood = geo.groupby("NEIGHBOURHOOD").agg(lat=("LATITUDE", "mean"), lon=("LONGITUDE", "mean"), bikes=("chance", "size"),
                                        mean_chance=("chance", "mean"), recovered=("RECOVERED", "sum"))
lo_c, hi_c = hood["mean_chance"].quantile([0.05, 0.95])
ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
m = folium.Map(location=list(c.DOWNTOWN), zoom_start=12, tiles="OpenStreetMap")
layer = folium.FeatureGroup(name="Average predicted chance by neighbourhood (darker = higher)")
for name, r in hood.iterrows():
    k = int(np.clip((r.mean_chance - lo_c) / max(hi_c - lo_c, 1e-9), 0, 0.999) * len(ramp))
    folium.CircleMarker([r.lat, r.lon], radius=4 + 14 * np.sqrt(r.bikes / hood["bikes"].max()), color=ramp[k], weight=1,
                        fill=True, fill_color=ramp[k], fill_opacity=0.8,
                        tooltip=f"{name}: {int(r.bikes)} test bikes, predicted {r.mean_chance * 100:.2f}% on average, "
                                f"{int(r.recovered)} actually recovered").add_to(layer)
layer.add_to(m)
rec = folium.FeatureGroup(name="Test bikes that were actually recovered")
for _, r in geo[geo.RECOVERED == 1].iterrows():
    folium.CircleMarker([r.LATITUDE, r.LONGITUDE], radius=6, color=c.ORANGE, fill=True, fill_opacity=0.95,
                        tooltip=f"recovered - model said {r.chance * 100:.2f}% ({r.tier} priority)").add_to(rec)
rec.add_to(m)
high = folium.FeatureGroup(name="High-priority test bikes", show=False)
for _, r in geo[geo.tier == "High"].iterrows():
    folium.CircleMarker([r.LATITUDE, r.LONGITUDE], radius=2, color=c.BLUE, fill=True, fill_opacity=0.6).add_to(high)
high.add_to(m)
folium.LayerControl(collapsed=False).add_to(m)
m.save(c.MAPS / "07_predicted_chance.html")
print("  map saved: outputs/maps/07_predicted_chance.html")

# %% 7. Save predictions, log the test, save the FINAL model for users
c.section("7. SAVE")
pred = pd.DataFrame({"theft_id": test["theft_id"], "EVENT_UNIQUE_ID": test["EVENT_UNIQUE_ID"], "RECOVERED": y_te,
                     "chance_calibrated": p_cal, "tier": tier, **{f"score | {k}": v for k, v in probs.items()}})
pred.to_csv(c.DATA / "test_predictions.csv", index=False)

# the deployed model IS the evaluated one (`cal`, trained on training bikes only): what the API answers is
# exactly what the test scores describe, and the test bikes can be sent to the API as unseen data
cols = c.frozen_pipeline(frozen, "final", CHOSEN)[1]
bundle = {"model": cal, "model_name": f"{CHOSEN} (calibrated)", "features": cols,
          "make_map": pd.read_csv(c.DATA / "make_map.csv", keep_default_na=False, na_values=[""]),
          "tier_cutoffs": cut, "base_rate": float(y_tr.mean()), "trained_on_rows": int(len(train)),
          "trained_on": "training bikes only (the test bikes were never used to fit it)",
          "frozen_sha256": frozen_sha, "test_scores": {"roc_auc": float(ch.roc_auc), "roc_auc_95": [float(ch.roc_auc_low), float(ch.roc_auc_high)],
                                                      "forward_roc_auc": float(f_ch.roc_auc), "tiers": tiers.round(4).reset_index().to_dict(orient="records")},
          "created": datetime.now().isoformat(timespec="seconds")}
with open(c.MODEL_DIR / "model.pkl", "wb") as f:
    pickle.dump(bundle, f)
(c.MODEL_DIR / "model.sha256").write_text(c.sha256(c.MODEL_DIR / "model.pkl") + "  model.pkl\n", encoding="utf-8")
print(f"Saved outputs/model/model.pkl ({CHOSEN}, calibrated, trained on the {len(train):,} training bikes only) + model.sha256")

test_log.append({"opened": datetime.now().isoformat(timespec="seconds"), "frozen_sha256": frozen_sha,
                 "frozen_at": frozen["frozen_at"], "chosen": CHOSEN, "test_roc_auc": float(ch.roc_auc)})
c.save_json(test_log, test_log_path)
findings.append(f"Deployed model: {CHOSEN} + sigmoid calibration trained on the {len(train):,} training bikes only - "
                "the same model the test scores above describe, so test bikes sent to the API are unseen data.")
c.write_findings("07", findings)
c.log_run("07_evaluation", chosen=CHOSEN, test_roc_auc=float(ch.roc_auc), forward_roc_auc=float(f_ch.roc_auc),
          frozen_sha256=frozen_sha, model_sha256=c.sha256(c.MODEL_DIR / "model.pkl"))
