# Toronto Bicycle Theft Recovery Prediction

COMP309 Group Project #2 · Reinaldo's recovery comparison

This study estimates how well models can rank Toronto Police Service bicycle-theft records by their recorded recovery status. It evaluates source-derived candidates from Reinaldo, Anthony, Sahil and Mahlia on the same snapshot and event-level partitions. [REPORT.md](REPORT.md) contains the results and charts. [CONTEXT.md](CONTEXT.md) records the source commits, cohort definition, data preparation and evaluation protocol.

Start with [SUMMARY.md](SUMMARY.md) for the cross-validation and holdout comparison, metric leaders and final model decision.

## Data

Use the Toronto Police Service **Bicycle Thefts** CSV already in the parent contribution's `data/` directory. The script verifies the exact bytes before training.

- File: `Bicycle_Thefts_Open_Data.csv`
- SHA-256: `0f3f225bf9407b23063bf4e59a11389e82b3809c3626f999f16a3fe623e7f988`
- Publisher: Toronto Police Service. [Toronto Open Data catalogue](https://open.toronto.ca/dataset/bicycle-thefts/) · [Dataset schema and publisher notes](https://services.arcgis.com/S9th0jAJ7bqgIRjw/ArcGIS/rest/services/Bicycle_Thefts_Open_Data/FeatureServer/0)

If you have a standalone copy of this folder, supply the snapshot with `--dataset` or extract the byte-identical copy from the repository's history. From the repository root, this command creates a ZIP with the pinned CSV at its original path.

```powershell
git archive --format=zip --output=bicycle-snapshot.zip 8d4e528e57329c72564b0e5cd20a304aa7131cd1 Reinaldo_COMP309_GroupProject2_Contribution/data/Bicycle_Thefts_Open_Data.csv
```

The live catalogue offers refreshed files. Use the pinned historical bytes to reproduce these results. A checkout that normalizes line endings in the historical CSV may fail the checksum. Extract the ZIP to preserve the bytes.

## Setup and run

From this folder in an Anaconda prompt with the existing `comp309` environment:

```powershell
conda activate comp309
python -m pip install -r requirements.txt
python run_comparison.py
python verify_results.py runs/latest --compare results
```

The tested stack is Python 3.12.16. If the input CSV is elsewhere, run `python run_comparison.py --dataset "path/to/Bicycle_Thefts_Open_Data.csv" --output runs/latest`. Pass the same `--dataset` when verifying a standalone run. A full run fits four-fold CV, trains the three analysis variants, saves eight figures, and bootstraps the holdouts. The command `python figures.py results` rebuilds the model comparison and dataset cleaning charts from the saved study tables.

### Spyder

In Spyder, open **Tools → Preferences → Python interpreter**, select the interpreter in your `comp309` environment, and restart the IPython console. Enter `import sys` and then `print(sys.executable)` to confirm. Open `run_comparison.py`, use the script's directory as its working directory, and press **F5**. For a standalone folder, set `--dataset "path/to/Bicycle_Thefts_Open_Data.csv"` in the file's per-file run arguments. The comparison runs the same Python code in a terminal and in Spyder.

The Spyder console also accepts this command from the script directory.

```ipython
%runfile run_comparison.py --wdir
```

## Layout

| Path | Purpose |
| --- | --- |
| `run_comparison.py` | Spyder and command-line entry point |
| `study_data.py`, `event_splits.csv` | Snapshot checks, exclusions, report features, event partitions and CV folds |
| `model_specs.py` | Attributed estimator configurations used on the shared pipeline |
| `evaluation.py`, `figures.py` | Metrics, paired bootstrap, diagnostics and charts |
| `verify_results.py` | Independently checks persisted predictions, metrics, group assignments and reruns |
| `results/` | Checked results from the published run, including compressed row-level outputs |
| `runs/latest/` | Default destination for reproductions |
| `SUMMARY.md`, `CONTEXT.md`, `REPORT.md` | Complete model comparison, methodology, lineage, figures and limits |

## Reading the results

- **AP (average precision)** summarizes the precision–recall curve as precision weighted by recall increments. The majority baseline's AP equals holdout prevalence. **ROC-AUC** summarizes discrimination across thresholds and is 0.5 for a constant score.
- **Accuracy** is the share of all rows classified correctly. **Balanced accuracy** averages sensitivity and specificity. **Precision** divides true recoveries flagged by all flags. **Recall** divides recoveries flagged by all observed recoveries. **F1** takes the harmonic mean of precision and recall.
- **Threshold flags** use each model's validation-frozen cutoff. **Top 10%** uses exactly `floor(n/10)` rows per model within a cohort. **Lift** divides top-10% precision by that holdout's recovery prevalence. All score columns contain uncalibrated ranking scores.
- Review the AP interval and the paired differences alongside the observed point estimates. The primary, full-cohort and no-delay versions have distinct evaluation questions. Their rows remain assigned to the same event partitions.

## Key results

The December 7 branch refresh adds three settings each from Anthony and Mahlia. Anthony · Histogram gradient boosting led by validation AP (0.01595). Reinaldo · Random forest led holdout AP (0.02073). Among current branch configurations, Reinaldo · Logistic regression led validation AP (0.01422). The updated study includes all 22 trained variants, two baselines and three cohorts. [Full comparison](SUMMARY.md) · [Report and figures](REPORT.md)
