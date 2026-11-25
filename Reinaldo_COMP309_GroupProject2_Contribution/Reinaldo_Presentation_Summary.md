# Bicycle Theft Recovery Prediction — Short English Report

**Student:** Reinaldo · **Course:** COMP309 Group Project #2

## Objective and dataset

My task was to predict whether a stolen bicycle was recorded as recovered. I inspected the existing Python program and the Toronto bicycle theft CSV. The original dataset has 41,411 records and 35 columns: 40,350 STOLEN, 407 RECOVERED and 654 UNKNOWN. I excluded UNKNOWN, leaving 40,757 records with about 1% recovered.

I found 4,187 records that repeat an earlier event ID. These may represent different bicycles in the same event, so I kept their labels and assigned each entire event to one partition. BIKE_MODEL is 40.19% missing. The data also contains a negative bicycle cost and implausible gear counts. PRIMARY_OFFENCE includes outcome-related values such as PROPERTY - FOUND, so I excluded it to reduce leakage.

## My method

I created shared event-separated training, validation and test partitions, approximately 60% / 20% / 20%. They contain 24,480 / 8,154 / 8,123 bicycle records and 253 / 79 / 75 recovered examples. Preprocessing uses training-only scikit-learn Pipelines: numeric median imputation and scaling, categorical missing-value filling and one-hot encoding. Predictors describe occurrence time, bicycle characteristics and theft location. Identifiers, outcome-related fields and reporting timestamps are excluded.

I ran thirteen experiments: a majority-class baseline plus unweighted and class-weighted Logistic Regression, entropy Decision Tree and Random Forest candidates. Class weighting changes training penalties. **No partition was resampled.** Validation average precision selected the model settings and recommended family. Validation F1 selected classification thresholds. All decisions were frozen before final test predictions.

## Actual test results

Precision, recall and F1 refer to RECOVERED; these results use the validation-selected thresholds.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 99.08% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.0092 |
| Logistic Regression | 95.64% | 1.73% | 6.67% | 0.0275 | 0.6015 | 0.0133 |
| Decision Tree | 94.44% | 5.23% | 29.33% | 0.0887 | 0.6428 | 0.0376 |
| Random Forest | 98.20% | 8.24% | 9.33% | 0.0875 | 0.6671 | 0.0441 |

The final selected Logistic Regression is unweighted; the tree and forest use balanced class weights. The baseline's high accuracy finds no recoveries, demonstrating why accuracy is misleading. Test recovery prevalence is 0.9233%, which is also the baseline average precision.

## Interpretation and recommendation

Random Forest was selected by validation average precision (0.02932 versus 0.02855 for the tree). It also has the highest test average precision, about 4.77 times test prevalence. However, its threshold of 0.53417 finds only **7 of 75 recoveries**, misses 68, and creates **78 false alarms**. Class-weighted scores are not calibrated recovery probabilities.

The Decision Tree finds **22 of 75 recoveries**, but creates **399 false alarms**. Its test F1 is slightly higher than the forest's. This illustrates the precision-recall trade-off; Random Forest is not best on every metric. At the separate standard threshold of 0.5, Random Forest recall is 13.33% and F1 is 0.0962, showing that validation threshold tuning does not guarantee a better test F1. I did not retune after inspecting the test set.

I recommend Random Forest for further research under the chosen ranking objective. **None of these results establishes deployment readiness.** There are only 75 recovered test records and one fixed split. Snapshot labels, unequal recovery follow-up, historical changes and excluded unknown outcomes limit reliability. Future work should use time-ordered evaluation, repeated event-aware validation and better initial-report features. These results cannot be directly compared with the previous run as a controlled improvement because the partitions and feature preparation differ.

## Short presentation script

“My contribution was a reproducible comparison of four approaches. I prevented event leakage, fitted preprocessing only on training data, and compared class weighting without resampling the test set. Random Forest had the strongest average precision, but still missed most recoveries. The Decision Tree found more recoveries at the cost of more false alarms. My charts explain why 99% baseline accuracy is misleading and why these models need further validation.”

Demonstrate the executable script in Spyder, then show the class distribution, precision-recall curve, confusion matrices and model comparison CSV. The full report and audit files provide the detailed settings and evidence.
