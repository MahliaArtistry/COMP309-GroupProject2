# Reinaldo — COMP309 Group Project #2 Individual Contribution

## What I completed

I independently explored the Toronto Police Service bicycle theft dataset, implemented leakage-aware preprocessing, and compared a majority baseline, Logistic Regression, an entropy Decision Tree and Random Forest. I tested unweighted and balanced class-weight settings, selected parameters on validation average precision and thresholds on validation F1, and evaluated the untouched test partition. I also created two interactive Folium maps using the repaired OpenFreeMap Positron basemap.

The project contains 41,411 source rows and 35 columns. Binary modelling excludes 654 UNKNOWN outcomes, leaving 40,757 rows and 407 recovered bicycles. Event IDs remain in one partition. Preprocessing fits training data only. No partition is resampled. The maps retain 41,042 valid geographic rows after excluding 369 zero-coordinate rows.

## Start here

1. Extract this ZIP completely to any ordinary folder. Open the extracted folder containing this README; do not run scripts from inside a ZIP viewer.
2. To view results without Python, read `Reinaldo_Presentation_Summary.md`, `Reinaldo_Model_Report.md` and `model_comparison.csv`.
3. For the interactive maps, open `maps/index.html` in Microsoft Edge, Chrome or Firefox. Internet and WebGL are required for OpenFreeMap and map libraries. Pan, zoom and toggle status layers; click clusters for detail. The static map PNGs work offline.

## Environment and execution

Use Python **3.12**. The original experiment was executed in the comp309 environment. The scripts now locate inputs relative to themselves and do not require the original computer or its folders. `requirements.txt` records the measured package versions; other versions can produce different numerical results.

From a terminal opened in this extracted folder:

```powershell
# If using Anaconda, activate the existing environment first:
conda activate comp309

# Install only if those packages are absent from your selected environment:
python -m pip install -r requirements.txt

# Run the complete exploration and model comparison:
python Reinaldo_ML_Analysis.py

# Generate the Folium maps and restore the map section in the full report:
python Reinaldo_Folium_Maps.py

# Independently check data, saved metrics, maps, figures and local links:
python verify_package.py
```

Alternatively, create a separate environment with `conda create -n comp309_reinaldo python=3.12`, activate it, and install the requirements. In Spyder, select the same environment, open the script and press F5. The working directory does not affect input discovery. Figures save without blocking plot windows.

Both scripts default to `data/Bicycle_Thefts_Open_Data.csv`; `--dataset PATH` is available. The map's dataset-integrity check intentionally expects the included snapshot. Running the analysis replaces generated results in this extracted copy. It does not change the included dataset. Run the ML script before the map script because the ML script regenerates the full report. The short presentation summary documents the original measured run and is not automatically rewritten.

## Actual model results

All rows below use the frozen validation-selected thresholds. Precision, recall and F1 refer to RECOVERED.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 99.08% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.0092 |
| Logistic Regression | 95.64% | 1.73% | 6.67% | 0.0275 | 0.6015 | 0.0133 |
| Decision Tree | 94.44% | 5.23% | 29.33% | 0.0887 | 0.6428 | 0.0376 |
| Random Forest | 98.20% | 8.24% | 9.33% | 0.0875 | 0.6671 | 0.0441 |

Random Forest was selected using validation AP. Its test threshold found 7 of 75 recoveries with 78 false alarms. Decision Tree found 22 recoveries with 399 false alarms and had slightly higher test F1. Random Forest is not best on every metric. Test recovered prevalence was 0.9233%, also the constant-score baseline AP. Standard threshold-0.5 results are in `default_threshold_comparison.csv`; do not select a new threshold from the test data.

## Files included

| Location | Contents |
| --- | --- |
| `Reinaldo_ML_Analysis.py` | Full exploration, preprocessing, all model experiments, evaluation, figures and full report generation |
| `Reinaldo_Folium_Maps.py` | Coordinate validation, weighted heatmap, status clusters, map PNGs and methodology |
| `verify_package.py`, `package_validation.json` | Portable independent verification and its result |
| `data/` | Exact original CSV snapshot, byte-identical apart from its shorter filename |
| `DATA_SOURCE.md` | Official source/download pages, attribution, snapshot SHA-256 and reuse notes |
| `model_comparison.csv` | Main held-out test model comparison |
| Other root CSV/JSON files | Default thresholds, candidates, frozen selection, split assignments, test predictions, importance and sanitized run metadata |
| `figures/` | All 11 model/exploration PNG charts, including four confusion matrices, ROC and PR curves |
| `exploration/` | Eight descriptive and feature/leakage audit CSV tables |
| `classification_reports/` | Four text reports and four matching JSON reports |
| `maps/` | Two fixed interactive HTML maps, map guide, two presentation PNGs, two fresh browser previews, aggregate CSVs and methodology |
| `Reinaldo_Model_Report.md` | Full English report with map methodology and measured results |
| `Reinaldo_Presentation_Summary.md` | Short English report and presentation script |
| `PACKAGE_CONTENTS.txt`, `SHA256SUMS.txt` | Final file listing and integrity hashes |

No serialized model files were present in the completed work, so none are included. The full executable pipelines and frozen settings allow reproduction; this package makes no deployment-readiness claim.

## Map provider and interpretation

The HTMLs use **OpenFreeMap Positron**, not the blocked OpenStreetMap public raster endpoint. Visible OpenFreeMap/OpenMapTiles/OpenStreetMap attribution is retained. OpenFreeMap permits no-key public-instance use: https://openfreemap.org/ and https://openfreemap.org/tos/. Its Leaflet integration is documented at https://openfreemap.org/quick_start/. Internet, WebGL and external service availability are necessary; no uptime guarantee is provided. No proxy or spoofed headers are used.

Heat weights preserve all valid records. The status map displays 40,002 STOLEN and 402 RECOVERED rows in 2,124 status/grid markers; 638 valid UNKNOWN rows are excluded from that comparison. Numbers mean bicycle rows, not unique events. Police coordinates are approximate and privacy-protected. Density is not exposure-adjusted theft risk or recovery probability, and RECOVERED points indicate theft occurrence locations rather than necessarily recovery locations.

## Important limitations

The models have low recovered-class precision and recall, one fixed group-separated split, and only 75 recovered test records. Snapshot outcomes, unequal recovery follow-up, UNKNOWN exclusions and historical drift limit reliability. These are descriptive and predictive college experiments, not causal findings or a reliable production system. Improvements require time-ordered/group-aware validation and better initial-report features. The previous supplied LR results used different partitions/features and are not a controlled comparison with this experiment.

## Packaging notes

This is a clean, portable copy. Only data lookup, input-integrity auditing and package documentation were adapted; feature preparation, splits, model parameters, thresholds and map overlays were retained. Original prediction and comparison CSVs are preserved. Caches, old blocked-map HTMLs, before/backup folders, stale browser logs, machine-specific manifests and unused duplicates were excluded. Fresh browser previews show the extracted maps without personal or local file paths in browser headers; the map guide links only files that are included.
