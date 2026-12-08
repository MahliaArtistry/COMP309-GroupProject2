# COMP309 Group Project #2 summary

## Final model decision

**For the current branch submissions, select Reinaldo's logistic regression.** It led that group's validation AP at **0.01422**. On the 7,958-row primary test set, it reached **0.01453 AP** and ranked **13 of 56** recorded recoveries in the top 795.

Across all 22 variants, including the earlier models, Anthony's earlier histogram gradient boosting led validation AP at **0.01595**. Its holdout AP was **0.01195**, its ROC-AUC was **0.59880**, and it ranked 11 recoveries in the top 795.

Reinaldo's random forest had the highest observed test AP (**0.02073**). Mahlia's 200-tree forest led test ROC-AUC (**0.68652**), and her earlier logistic regression captured the most recoveries at the fixed budget (**15 of 56**). Reinaldo's forest led Anthony's earlier boosting by **0.00877 AP**, with a paired 95% interval of **−0.00266 to +0.04900**. The interval includes zero.

## Dataset, preparation and training

- **Dataset and target.** The pinned Toronto Police Service Bicycle Thefts export has 41,411 bicycle rows and 35 fields. `RECOVERED` is the positive label and `STOLEN` is the negative label at the snapshot date. The export's latest records are from September 2026. The recorded status can change over time. [Dataset catalogue](https://open.toronto.ca/dataset/bicycle-thefts/)
- **Cleaning and cohort.** Keeping occurrences from 2014 onward removed 59 rows. Excluding unknown outcomes removed another 652. All remaining rows had event IDs. Removing 503 exact duplicates, ignoring the row ID during duplicate detection, left 40,197 rows with 401 recoveries. The primary analysis retained 39,771 rows with 290 recoveries using theft, break-and-enter and robbery offence codes as a report-origin proxy. The export has no reporter-type field. The full-cohort sensitivity tested the broader known-outcome group. [Cleaning counts](results/cohort_exclusions.csv)
- **Feature selection.** The common inputs were occurrence year, hour, month and weekday, plus bicycle type, make and positive log cost, location and premises descriptions, and log days from occurrence to report. The input list reflects potential availability when a report is filed. The pipeline excludes `STATUS`, `PRIMARY_OFFENCE`, identifiers, raw coordinates, bike speed and free-text bike model. Negative or unreadable delays and nonpositive costs count as missing. The delay-free analysis checks reliance on a field that can reflect reporting timing or later administrative updates. [Feature decisions](results/feature_decisions.csv)
- **Class imbalance and preprocessing.** Recoveries represented 0.73% of the primary cleaned cohort and 0.70% of the primary holdout. Numeric fields use median imputation and standardization. Categorical fields use a missing category and one-hot encoding, grouping categories seen in fewer than 1% of fit rows. All learned preprocessing uses only data in the corresponding training fit. Anthony's variants use training-only SMOTE. Other variants use unweighted fits or class weights learned from training labels, depending on configuration. Validation and test retain natural class prevalence.
- **Data splitting.** Approximately 60% of events went to training, 20% to validation and 20% to test. Every row with the same `EVENT_UNIQUE_ID` stays together. The primary split has 23,864 training rows (178 recoveries), 7,949 validation rows (56 recoveries) and 7,958 test rows (56 recoveries). The cohorts share the same frozen event assignments. [Split summary](results/split_summary.csv)
- **Model training and selection.** Four event-grouped folds within training evaluated 61 source-derived parameter configurations across 22 model variants, plus the two baselines. Mean fold AP selected each variant's configuration, with mean fold ROC-AUC as the first tiebreaker. The fitted variants were compared on validation by AP, and the score cutoffs were frozen before holdout scoring. Threshold metrics use each frozen cutoff. Top 10% recall uses exactly 795 primary holdout rows per model, with the same label-independent tie rule. [Fold scores](results/cv_folds.csv) · [Frozen thresholds and choices](results/selection_frozen.json)

![Original and cleaned dataset sizes and class distributions](results/figures/dataset_cleaning.png)

## Complete primary-cohort comparison

The CV columns use the selected or fixed parameter configuration for each variant and report the mean of four training folds. The AP spread is the standard deviation across those folds. The bold row is the validation AP leader across all 22 variants. Accuracy, precision, recall, F1, ROC-AUC, AP and top 10% recall are holdout results. Precision, recall and F1 correspond to the validation-frozen cutoff.

| Model | CV AP ± SD | CV ROC-AUC | Validation AP | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Top 10% recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reinaldo · Logistic regression | 0.01290 ± 0.00142 | 0.62922 | 0.01422 | 90.51% | 1.66% | 21.43% | 3.08% | 0.61023 | 0.01453 | 23.21% (13/56) |
| Reinaldo · Decision tree | 0.01110 ± 0.00231 | 0.58592 | 0.00884 | 92.10% | 1.85% | 19.64% | 3.38% | 0.62707 | 0.01167 | 19.64% (11/56) |
| Reinaldo · Random forest | 0.01476 ± 0.00379 | 0.64180 | 0.01074 | 90.12% | 1.85% | 25.00% | 3.44% | 0.66463 | 0.02073 | 25.00% (14/56) |
| Anthony · Logistic regression | 0.01253 ± 0.00262 | 0.63086 | 0.01135 | 90.64% | 1.41% | 17.86% | 2.61% | 0.61394 | 0.01359 | 17.86% (10/56) |
| Anthony · Decision tree | 0.01159 ± 0.00077 | 0.60116 | 0.00747 | 95.20% | 0.61% | 3.57% | 1.04% | 0.50360 | 0.00715 | 12.50% (7/56) |
| Anthony · Random forest | 0.01294 ± 0.00212 | 0.63128 | 0.01219 | 90.17% | 0.81% | 10.71% | 1.51% | 0.60733 | 0.01365 | 12.50% (7/56) |
| Anthony · K-nearest neighbors | 0.00999 ± 0.00121 | 0.57958 | 0.00723 | 89.95% | 1.31% | 17.86% | 2.44% | 0.58425 | 0.00901 | 17.86% (10/56) |
| **Anthony · Histogram gradient boosting** | 0.01188 ± 0.00212 | 0.61929 | 0.01595 | 89.62% | 1.39% | 19.64% | 2.59% | 0.59880 | 0.01195 | 19.64% (11/56) |
| Anthony · Random forest (new branch) | 0.01260 ± 0.00223 | 0.62533 | 0.01157 | 90.04% | 1.06% | 14.29% | 1.98% | 0.63539 | 0.01201 | 16.07% (9/56) |
| Anthony · Histogram gradient boosting (new branch) | 0.01107 ± 0.00096 | 0.59486 | 0.01208 | 89.28% | 1.22% | 17.86% | 2.29% | 0.58048 | 0.01322 | 17.86% (10/56) |
| Anthony · K-nearest neighbors (new branch) | 0.00990 ± 0.00105 | 0.57939 | 0.00725 | 90.17% | 1.21% | 16.07% | 2.25% | 0.58355 | 0.00905 | 17.86% (10/56) |
| Sahil · Logistic regression | 0.01285 ± 0.00215 | 0.63684 | 0.01085 | 90.66% | 1.41% | 17.86% | 2.62% | 0.61658 | 0.01331 | 19.64% (11/56) |
| Sahil · Decision tree | 0.01110 ± 0.00238 | 0.58723 | 0.00834 | 92.27% | 1.89% | 19.64% | 3.45% | 0.56663 | 0.01073 | 19.64% (11/56) |
| Mahlia · Logistic regression | 0.01305 ± 0.00203 | 0.63266 | 0.01027 | 90.47% | 2.05% | 26.79% | 3.81% | 0.61763 | 0.01319 | 26.79% (15/56) |
| Mahlia · Decision tree | 0.01201 ± 0.00397 | 0.59863 | 0.00866 | 90.95% | 1.46% | 17.86% | 2.70% | 0.58336 | 0.00979 | 25.00% (14/56) |
| Mahlia · Random forest (v1) | 0.01510 ± 0.00456 | 0.62991 | 0.01123 | 90.85% | 1.72% | 21.43% | 3.19% | 0.68652 | 0.01757 | 21.43% (12/56) |
| Mahlia · Random forest (v3 base) | 0.01493 ± 0.00413 | 0.63379 | 0.01114 | 90.79% | 1.57% | 19.64% | 2.91% | 0.68035 | 0.01781 | 21.43% (12/56) |
| Mahlia · Histogram gradient boosting (v3) | 0.01894 ± 0.01162 | 0.64117 | 0.01088 | 90.54% | 1.39% | 17.86% | 2.59% | 0.65767 | 0.01477 | 17.86% (10/56) |
| Mahlia · Soft vote (v3 base) | 0.01809 ± 0.00924 | 0.65338 | 0.01162 | 90.47% | 1.39% | 17.86% | 2.57% | 0.66914 | 0.01579 | 19.64% (11/56) |
| Mahlia · Logistic regression (clean branch) | 0.01245 ± 0.00282 | 0.62687 | 0.01271 | 90.46% | 1.11% | 14.29% | 2.06% | 0.62683 | 0.01900 | 14.29% (8/56) |
| Mahlia · Decision tree (clean branch) | 0.00898 ± 0.00214 | 0.54600 | 0.00836 | 92.52% | 0.91% | 8.93% | 1.65% | 0.51882 | 0.00823 | 14.29% (8/56) |
| Mahlia · Random forest (clean branch) | 0.01496 ± 0.00382 | 0.64074 | 0.01124 | 90.66% | 1.69% | 21.43% | 3.13% | 0.66917 | 0.01977 | 21.43% (12/56) |
| Majority baseline | 0.00746 ± 0.00030 | 0.50000 | 0.00704 | 99.30% | 0.00% | 0.00% | 0.00% | 0.50000 | 0.00704 | 8.93% (5/56) |
| Random ranking baseline | 0.00773 ± 0.00131 | 0.49524 | 0.00598 | 89.65% | 0.39% | 5.36% | 0.72% | 0.45588 | 0.00624 | 5.36% (3/56) |

[Full-precision holdout metrics for all cohorts](results/test_metrics.csv) · [Selected CV configurations](results/cv_selected.csv) · [All candidate CV summaries](results/cv_candidates.csv)

![Comparison bars for holdout AP, ROC-AUC and top-10% recall](results/figures/model_comparison.png)

The dotted lines show the holdout prevalence for AP, 0.50 for ROC-AUC and the approximate 10% recall expected from random selection at the review budget. The [full report](REPORT.md) also displays ROC and precision–recall curves, confusion matrices and feature importance.

## Metric leaders

| Metric | Observed leader | Score |
| --- | --- | --- |
| Mean training CV AP | Mahlia · Histogram gradient boosting (v3) | 0.01894 |
| Mean training CV ROC-AUC | Mahlia · Soft vote (v3 base) | 0.65338 |
| Validation AP (selection rule) | Anthony · Histogram gradient boosting | 0.01595 |
| Holdout accuracy among trained models | Anthony · Decision tree | 95.20% |
| Holdout precision at the cutoff | Mahlia · Logistic regression | 2.05% |
| Holdout recall at the cutoff | Mahlia · Logistic regression | 26.79% |
| Holdout F1 at the cutoff | Mahlia · Logistic regression | 3.81% |
| Holdout balanced accuracy at the cutoff | Mahlia · Logistic regression | 58.86% |
| Holdout ROC-AUC | Mahlia · Random forest (v1) | 0.68652 |
| Holdout AP | Reinaldo · Random forest | 0.02073 |
| Holdout top 10% recall | Mahlia · Logistic regression | 26.79% |

The majority baseline had 99.30% accuracy and zero cutoff true positives. In this rare-outcome task, use AP and the fixed review-budget results when assessing how well a model surfaces recoveries.

## Version-by-version results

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

The refresh reuses the published test split. The source branches developed their settings on other partitions of the same underlying export, so the results describe a retrospective comparison. The shared selection uses validation AP and the shared test is scored after selection. A fresh cohort would be needed to confirm the new estimates.

## Strengths and weaknesses of the earlier candidates

The observations below describe the 16-model comparison before the new branch configurations were added. The refresh reran those models on the same event assignments.

| Contributor and model | Observed strength | Observed weakness |
| --- | --- | --- |
| Reinaldo · Logistic regression | Second on validation AP (0.01422) and selected in the delay-free analysis | Primary holdout ROC-AUC was 0.61023 and top-10% recall was 23.21% |
| Reinaldo · Decision tree | Higher ROC-AUC than his logistic model and a cutoff with 92.10% accuracy | Its 0.01167 AP and 19.64% top-10% recall trailed his logistic model and forest |
| Reinaldo · Random forest | Highest holdout AP and 14 recoveries in 795 reviews | Validation AP was 0.01074 and its holdout AP lead had a wide paired interval |
| Anthony · Logistic regression | Highest primary holdout ROC-AUC among his models and highest AP in the delay-free holdout | It found 10 recoveries in the primary top 10% and had 1.41% cutoff precision |
| Anthony · Decision tree | Highest trained-model accuracy at 95.20% | Its cutoff caught 2 recoveries and ROC-AUC was near chance at 0.50360 |
| Anthony · Random forest | Highest primary holdout AP among his variants (0.01365) | It flagged 738 bikes at the cutoff with 6 recoveries and captured 7 in the top 10% |
| Anthony · K-nearest neighbors | Captured 10 recoveries at the cutoff and in the top 10% | AP of 0.00901 and ROC-AUC of 0.58425 showed limited ranking performance |
| Anthony · Histogram gradient boosting | Highest validation AP and the project selection under the frozen protocol | Holdout ROC-AUC was 0.59880 and top-10% recall was 19.64% |
| Sahil · Logistic regression | Higher holdout ROC-AUC and AP than his decision tree | It captured 10 recoveries at the cutoff, with 1.41% precision |
| Sahil · Decision tree | Its cutoff found 11 recoveries with 570 false positives, compared with 10 recoveries and 697 false positives for his logistic model | Its ROC-AUC was 0.56663 and AP was 0.01073 |
| Mahlia · Logistic regression | Led cutoff precision, recall, F1 and balanced accuracy, plus top-10% recall | ROC-AUC of 0.61763 and AP of 0.01319 were below her forest variants |
| Mahlia · Decision tree | Captured 14 recoveries in the fixed top 10% | Its frozen cutoff captured 10, and its AP was 0.00979 |
| Mahlia · Random forest (v1, 200 trees) | Highest observed holdout ROC-AUC (0.68652) | Captured 12 in the top 10%, compared with 15 for her logistic model |
| Mahlia · Random forest (v3 base, 300 trees) | Second-highest observed holdout AP (0.01781) | ROC-AUC was below her 200-tree version and the two captured the same 12 at the review budget |
| Mahlia · Histogram gradient boosting (v3) | Led mean training CV AP and the full-cohort holdout AP | CV AP varied considerably across folds and primary validation AP was only 0.01088 |
| Mahlia · Soft vote (v3 base) | Led mean training CV ROC-AUC and was selected by validation in the full cohort | Primary holdout top-10% recall was 19.64%, below both of her forests |

## Sensitivity analyses and interpretation

| Cohort | Holdout rows / recoveries | Validation selection (test AP) | Highest test AP | Highest test ROC-AUC | Highest top 10% recall |
| --- | --- | --- | --- | --- | --- |
| Primary theft-report proxy | 7,958 / 56 | Anthony · Histogram gradient boosting (0.01195) | Reinaldo · Random forest (0.02073) | Mahlia · Random forest (v1) (0.68652) | Mahlia · Logistic regression (15/56 (26.79%)) |
| Full known outcome | 8,040 / 77 | Mahlia · Soft vote (v3 base) (0.03481) | Mahlia · Histogram gradient boosting (v3) (0.03723) | Mahlia · Random forest (clean branch) (0.73401) | Reinaldo · Decision tree (29/77 (37.66%)) |
| Primary without report delay | 7,958 / 56 | Anthony · Histogram gradient boosting (new branch) (0.00927) | Mahlia · Logistic regression (clean branch) (0.03105) | Mahlia · Random forest (clean branch) (0.65918) | Mahlia · Decision tree (13/56 (23.21%)) |

The full cohort uses broader offence coverage and a different recovery prevalence. The delay-free analysis uses the same primary rows and removes report delay. The original native-source records describe a separate set of evaluations. [Complete results](results/test_metrics.csv) · [Original native runs](results/native_runs.csv)
