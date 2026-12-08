# Toronto Bicycle Theft Recovery Prediction

COMP309 Group Project #2 · Reinaldo's contribution · 7 December 2026

## Findings

**For the current branch submissions, select Reinaldo's logistic regression.** It led that group's validation AP at **0.01422**. On the 7,958-row primary test set, it reached **0.01453 AP** and ranked **13 of 56** recorded recoveries in the top 795.

Across all 22 variants, including the earlier models, Anthony's earlier histogram gradient boosting led validation AP at **0.01595**. Its holdout AP was **0.01195**, its ROC-AUC was **0.59880**, and it ranked 11 recoveries in the top 795.

Reinaldo's random forest had the highest observed test AP (**0.02073**). Mahlia's 200-tree forest led test ROC-AUC (**0.68652**), and her earlier logistic regression captured the most recoveries at the fixed budget (**15 of 56**). Reinaldo's forest led Anthony's earlier boosting by **0.00877 AP**, with a paired 95% interval of **−0.00266 to +0.04900**. The interval includes zero.

Anthony's branch supplied three fixed configurations. Mahlia's clean branch supplied the three class-weighted recovery configurations for her documented final feature set. All six were fitted on the shared features and event partitions. Four grouped training folds measured each fixed setting. The table shows each earlier result followed by the refreshed configuration's result. The 300-tree v3 base forest is the earlier reference for Mahlia's new 300-tree forest. [Source commits and adaptation details](CONTEXT.md)

| Recovery model | Validation AP | Holdout AP | Holdout ROC-AUC | Recoveries in top 795 |
| --- | --- | --- | --- | --- |
| Anthony · Random forest (new branch) | 0.01219 → 0.01157 | 0.01365 → 0.01201 | 0.60733 → 0.63539 | 7 → 9 of 56 |
| Anthony · Histogram gradient boosting (new branch) | 0.01595 → 0.01208 | 0.01195 → 0.01322 | 0.59880 → 0.58048 | 11 → 10 of 56 |
| Anthony · K-nearest neighbors (new branch) | 0.00723 → 0.00725 | 0.00901 → 0.00905 | 0.58425 → 0.58355 | 10 → 10 of 56 |
| Mahlia · Logistic regression (clean branch) | 0.01027 → 0.01271 | 0.01319 → 0.01900 | 0.61763 → 0.62683 | 15 → 8 of 56 |
| Mahlia · Decision tree (clean branch) | 0.00866 → 0.00836 | 0.00979 → 0.00823 | 0.58336 → 0.51882 | 14 → 8 of 56 |
| Mahlia · Random forest (clean branch) | 0.01114 → 0.01124 | 0.01781 → 0.01977 | 0.68035 → 0.66917 | 12 → 12 of 56 |

Anthony's updated forest reached 0.63539 ROC-AUC versus 0.60733 for his earlier configuration. Its AP fell from 0.01365 to 0.01201, while its top 795 captured 9 recoveries versus 7.

## Data and evaluation

The Toronto Police Service export had 41,411 rows and 35 fields, with 407 recovered, 40,350 stolen and 654 unknown status entries before cleaning. Filtering occurrence years before 2014 removed 59 rows. Restricting to known outcomes then removed 652 rows. All remaining rows had event IDs. Exact deduplication across fields other than `OBJECTID` removed 503 rows and yielded **40,197 known-outcome** rows, 401 recovered. The primary theft-report proxy retained **39,771 rows**, 290 recovered. The 426 rows outside the proxy included 111 recoveries. Raw `PROPERTY - FOUND` alone contained 42 recovered, 19 stolen and 404 unknown rows. It and related post-outcome codes explain why offence is unsuitable as an input.

The target is the bicycle's recorded status at snapshot time. The primary cohort uses theft, break-and-enter and robbery offence prefixes as a report-origin proxy. The export has no reporter type. Feature choices, source commits and timestamp assumptions are documented in [CONTEXT.md](CONTEXT.md). Toronto Police describes locations as approximate and published reports as preliminary. [Toronto Police Service schema and notes](https://services.arcgis.com/S9th0jAJ7bqgIRjw/ArcGIS/rest/services/Bicycle_Thefts_Open_Data/FeatureServer/0)

| Cohort | Partition | Bike rows | Events | Recovered | Prevalence |
| --- | --- | --- | --- | --- | --- |
| Primary | Train | 23,864 | 21,786 | 178 | 0.75% |
| Primary | Validation | 7,949 | 7,262 | 56 | 0.70% |
| Primary | Test | 7,958 | 7,262 | 56 | 0.70% |
| Full | Train | 24,126 | 21,998 | 243 | 1.01% |
| Full | Validation | 8,031 | 7,333 | 81 | 1.01% |
| Full | Test | 8,040 | 7,333 | 77 | 0.96% |

The delay-free analysis uses the exact primary rows and event assignments.

The 22 model variants share identical event assignments and common input fields. Four grouped training folds evaluated 61 parameter configurations plus two baselines. Validation AP selected one model per cohort and a separate cutoff was frozen for every model before holdout scoring. Anthony's SMOTE uses only fold-training or final-training rows. The held-out class distribution is natural. The bootstrap resamples events in paired draws and gives pointwise 95% intervals. Historical source runs used their own cohorts and are recorded separately in [native_runs.csv](results/native_runs.csv).

![Original and cleaned dataset row counts and class distributions for the raw, full and primary cohorts](results/figures/dataset_cleaning.png)

![Data quality and distributions](results/figures/data_quality.png)

## Primary holdout ranking

All ranking metrics use the same test rows. The random baseline is one deterministic random ranking. Prevalence is the expected chance precision, and the observed random result can fluctuate with the small positive count. AP uses recall increments. The precision–recall figure expands the low-precision range on its vertical axis.

![Model comparison bar charts for average precision, ROC-AUC and top 10% recall](results/figures/model_comparison.png)

The dotted lines show primary-holdout prevalence for AP, 0.50 for ROC-AUC and the expected approximate 10% recall from random selection at the review budget.

| Model | Validation AP | Test AP | ROC-AUC | Top 10% TP | Top precision | Top recall | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reinaldo · Random forest | 0.01074 | 0.02073 | 0.66463 | 14 | 1.76% | 25.00% | 2.50× |
| Mahlia · Random forest (clean branch) | 0.01124 | 0.01977 | 0.66917 | 12 | 1.51% | 21.43% | 2.15× |
| Mahlia · Logistic regression (clean branch) | 0.01271 | 0.01900 | 0.62683 | 8 | 1.01% | 14.29% | 1.43× |
| Mahlia · Random forest (v3 base) | 0.01114 | 0.01781 | 0.68035 | 12 | 1.51% | 21.43% | 2.15× |
| Mahlia · Random forest (v1) | 0.01123 | 0.01757 | 0.68652 | 12 | 1.51% | 21.43% | 2.15× |
| Mahlia · Soft vote (v3 base) | 0.01162 | 0.01579 | 0.66914 | 11 | 1.38% | 19.64% | 1.97× |
| Mahlia · Histogram gradient boosting (v3) | 0.01088 | 0.01477 | 0.65767 | 10 | 1.26% | 17.86% | 1.79× |
| Reinaldo · Logistic regression | 0.01422 | 0.01453 | 0.61023 | 13 | 1.64% | 23.21% | 2.32× |
| Anthony · Random forest | 0.01219 | 0.01365 | 0.60733 | 7 | 0.88% | 12.50% | 1.25× |
| Anthony · Logistic regression | 0.01135 | 0.01359 | 0.61394 | 10 | 1.26% | 17.86% | 1.79× |
| Sahil · Logistic regression | 0.01085 | 0.01331 | 0.61658 | 11 | 1.38% | 19.64% | 1.97× |
| Anthony · Histogram gradient boosting (new branch) | 0.01208 | 0.01322 | 0.58048 | 10 | 1.26% | 17.86% | 1.79× |
| Mahlia · Logistic regression | 0.01027 | 0.01319 | 0.61763 | 15 | 1.89% | 26.79% | 2.68× |
| Anthony · Random forest (new branch) | 0.01157 | 0.01201 | 0.63539 | 9 | 1.13% | 16.07% | 1.61× |
| **Anthony · Histogram gradient boosting** | 0.01595 | 0.01195 | 0.59880 | 11 | 1.38% | 19.64% | 1.97× |
| Reinaldo · Decision tree | 0.00884 | 0.01167 | 0.62707 | 11 | 1.38% | 19.64% | 1.97× |
| Sahil · Decision tree | 0.00834 | 0.01073 | 0.56663 | 11 | 1.38% | 19.64% | 1.97× |
| Mahlia · Decision tree | 0.00866 | 0.00979 | 0.58336 | 14 | 1.76% | 25.00% | 2.50× |
| Anthony · K-nearest neighbors (new branch) | 0.00725 | 0.00905 | 0.58355 | 10 | 1.26% | 17.86% | 1.79× |
| Anthony · K-nearest neighbors | 0.00723 | 0.00901 | 0.58425 | 10 | 1.26% | 17.86% | 1.79× |
| Mahlia · Decision tree (clean branch) | 0.00836 | 0.00823 | 0.51882 | 8 | 1.01% | 14.29% | 1.43× |
| Anthony · Decision tree | 0.00747 | 0.00715 | 0.50360 | 7 | 0.88% | 12.50% | 1.25× |
| Majority baseline | 0.00704 | 0.00704 | 0.50000 | 5 | 0.63% | 8.93% | 0.89× |
| Random ranking baseline | 0.00598 | 0.00624 | 0.45588 | 3 | 0.38% | 5.36% | 0.54× |

![Precision–recall curves by contributor](results/figures/precision_recall.png)

![ROC curves by contributor](results/figures/roc.png)

![Paired average precision differences from the validation-selected model](results/figures/paired_ap.png)

## Primary threshold results

Each cutoff applies the strict score comparison learned on validation. The confusion matrix and threshold metrics therefore use a different number of flags from the fixed 795-row ranking budget. For example, Reinaldo's forest threshold flagged 758 rows with 14 true positives and 744 false positives. Its fixed budget flagged 795 rows with 14 true positives and 781 rows carrying the stolen label.

| Model | Flags | Accuracy | Balanced accuracy | Precision | Recall | F1 | TP | FP | TN | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reinaldo · Random forest | 758 | 90.12% | 57.79% | 1.85% | 25.00% | 3.44% | 14 | 744 | 7158 | 42 |
| Mahlia · Random forest (clean branch) | 711 | 90.66% | 56.29% | 1.69% | 21.43% | 3.13% | 12 | 699 | 7203 | 44 |
| Mahlia · Logistic regression (clean branch) | 719 | 90.46% | 52.64% | 1.11% | 14.29% | 2.06% | 8 | 711 | 7191 | 48 |
| Mahlia · Random forest (v3 base) | 699 | 90.79% | 55.47% | 1.57% | 19.64% | 2.91% | 11 | 688 | 7214 | 45 |
| Mahlia · Random forest (v1) | 696 | 90.85% | 56.39% | 1.72% | 21.43% | 3.19% | 12 | 684 | 7218 | 44 |
| Mahlia · Soft vote (v3 base) | 722 | 90.47% | 54.42% | 1.39% | 17.86% | 2.57% | 10 | 712 | 7190 | 46 |
| Mahlia · Histogram gradient boosting (v3) | 717 | 90.54% | 54.46% | 1.39% | 17.86% | 2.59% | 10 | 707 | 7195 | 46 |
| Reinaldo · Logistic regression | 723 | 90.51% | 56.22% | 1.66% | 21.43% | 3.08% | 12 | 711 | 7191 | 44 |
| Anthony · Random forest | 738 | 90.17% | 50.73% | 0.81% | 10.71% | 1.51% | 6 | 732 | 7170 | 50 |
| Anthony · Logistic regression | 709 | 90.64% | 54.51% | 1.41% | 17.86% | 2.61% | 10 | 699 | 7203 | 46 |
| Sahil · Logistic regression | 707 | 90.66% | 54.52% | 1.41% | 17.86% | 2.62% | 10 | 697 | 7205 | 46 |
| Anthony · Histogram gradient boosting (new branch) | 817 | 89.28% | 53.82% | 1.22% | 17.86% | 2.29% | 10 | 807 | 7095 | 46 |
| Mahlia · Logistic regression | 732 | 90.47% | 58.86% | 2.05% | 26.79% | 3.81% | 15 | 717 | 7185 | 41 |
| Anthony · Random forest (new branch) | 753 | 90.04% | 52.43% | 1.06% | 14.29% | 1.98% | 8 | 745 | 7157 | 48 |
| **Anthony · Histogram gradient boosting** | 792 | 89.62% | 54.88% | 1.39% | 19.64% | 2.59% | 11 | 781 | 7121 | 45 |
| Reinaldo · Decision tree | 595 | 92.10% | 56.13% | 1.85% | 19.64% | 3.38% | 11 | 584 | 7318 | 45 |
| Sahil · Decision tree | 581 | 92.27% | 56.21% | 1.89% | 19.64% | 3.45% | 11 | 570 | 7332 | 45 |
| Mahlia · Decision tree | 684 | 90.95% | 54.66% | 1.46% | 17.86% | 2.70% | 10 | 674 | 7228 | 46 |
| Anthony · K-nearest neighbors (new branch) | 744 | 90.17% | 53.38% | 1.21% | 16.07% | 2.25% | 9 | 735 | 7167 | 47 |
| Anthony · K-nearest neighbors | 764 | 89.95% | 54.16% | 1.31% | 17.86% | 2.44% | 10 | 754 | 7148 | 46 |
| Mahlia · Decision tree (clean branch) | 549 | 92.52% | 51.02% | 0.91% | 8.93% | 1.65% | 5 | 544 | 7358 | 51 |
| Anthony · Decision tree | 330 | 95.20% | 49.71% | 0.61% | 3.57% | 1.04% | 2 | 328 | 7574 | 54 |
| Majority baseline | 0 | 99.30% | 50.00% | 0.00% | 0.00% | 0.00% | 0 | 0 | 7902 | 56 |
| Random ranking baseline | 774 | 89.65% | 47.80% | 0.39% | 5.36% | 0.72% | 3 | 771 | 7131 | 53 |

![Confusion matrices at the validation-frozen thresholds](results/figures/confusion_matrices.png)

## Sensitivity and interpretation

| Cohort | Test rows / recoveries | Validation selection | Selected test AP / AUC | Selected top TP / k | Highest observed test AP | Paired AP difference 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Full known outcome | 8,040 / 77 | **Mahlia · Soft vote (v3 base)** | 0.03481 / 0.72257 | 22 / 804 | Mahlia · Histogram gradient boosting (v3) (0.03723) | Mahlia · Histogram gradient boosting (v3) minus selection, -0.00199 to +0.00893 |
| Primary without report delay | 7,958 / 56 | **Anthony · Histogram gradient boosting (new branch)** | 0.00927 / 0.57101 | 9 / 795 | Mahlia · Logistic regression (clean branch) (0.03105) | Mahlia · Logistic regression (clean branch) minus selection, -0.00241 to +0.08532 |

The full cohort adds offence categories with a higher recovery rate. A change in AP reflects cohort composition, prevalence and training examples. The delay-free analysis uses the same primary rows and omits log report delay. It reuses the primary training CV settings.

The validation permutation chart shows Anthony · Histogram gradient boosting. The largest mean AP drops were log bike cost (0.00417), bike make (0.00325), log report delay (0.00305). Each estimate uses two permutations and describes how the fitted model uses the feature. [Logistic-model coefficients](results/logistic_coefficients.csv)

![Validation permutation importance for the selected model](results/figures/validation_importance.png)

## Recommendation and limits

The refresh reuses the published test split. The source branches developed their settings on other partitions of the same underlying export, so the results describe a retrospective comparison. The shared selection uses validation AP and the shared test is scored after selection. A fresh cohort would be needed to confirm the new estimates.

The dataset records bicycle status at the snapshot date. It has no standard recovery follow-up horizon, the label can change and the model scores are uncalibrated. The snapshot ends in September 2026 and the event split mixes years. The offence-based cohort is a report-origin proxy. The small positive count makes AP sensitive to a few highly ranked records, and precision at the review budget limits case-level use.

[Comparison summary and metric leaders](SUMMARY.md) · [Holdout metrics for all cohorts](results/test_metrics.csv) · [Paired event-bootstrap intervals](results/paired_event_bootstrap.csv) · [Frozen validation choices](results/selection_frozen.json)
