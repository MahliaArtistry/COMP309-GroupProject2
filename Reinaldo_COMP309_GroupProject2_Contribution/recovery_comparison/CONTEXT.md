# Study context and reproducibility

## Source lineage

The verified group repository is [MahliaArtistry/COMP309-GroupProject2](https://github.com/MahliaArtistry/COMP309-GroupProject2). GitHub's branch listing and local commit history identified Reinaldo's branch as `ReinaldoPangWeIZhu-patch-1`. The comparison was added to that branch's existing contribution. These were the source tips and historical commits inspected before publishing the analysis.

| Source | Branch or role | Commit | Original files inspected |
| --- | --- | --- | --- |
| Reinaldo | `ReinaldoPangWeIZhu-patch-1` | `8d4e528e57329c72564b0e5cd20a304aa7131cd1` | `Reinaldo_COMP309_GroupProject2_Contribution/Reinaldo_ML_Analysis.py`, original report and map assets, and `data/Bicycle_Thefts_Open_Data.csv` within that contribution |
| Anthony | Historical modeling commit reachable from shared history | `8b8a8b4749f2c225b1b0336fd440a778437c4ae0` | `Anthony_COMP309_GroupProject2_Contribution/`: `Bicycle_Theft_Data_Prep.py`, `model_utils.py`, five `Student*.py` model files, and `Bicycle_Theft_Compare_Models.py` |
| Sahil | `Sahil_edits` | `fec40ba945a7e914a8941b5ab0dd5d253228ba02` | `src/Bicycle_Theft_Model_Building.py`, `pyproject.toml`, and the same snapshot in `data/` |
| Mahlia | `Mahlia's-model`, also `v2-analysis` | `908571156e195967a19eb0dc357c58101717e11d` | `src/Bicycle_Theft_Data_Modelling.py`, `Bicycle_Theft_Model_Building.py`, `Bicycle_Theft_Model_Comparison_v2.py`, `Bicycle_Theft_Model_Improvement_v2.py`, `Bicycle_Theft_Model_Improvement_v3.py`, `bike_features.py`, `bike_cleaning_v2.py`, and `bike_model_v2.py`, plus the data and pinned package requirements |
| Shared final checkpoint | Historical integration by Anthony | `a3c6e5fa728b92b6fa6a217c9c60fc56ca552c7d` | `FINAL_COMP309_GroupProject2/src/`, moved to `src/` on current main |
| Shared presentation branch | `main` | `feadbc22337ba594813034ca3fbb55feae051203` | `src/team_modelling.py`, `src/Bicycle_Theft_Model_Building.py` and the tracked output inventory |

Sahil's pinned tree contains `outputs/model.pkl`. Mahlia's contains `backend/model/model.pkl`, saved with scikit-learn 1.7.2. The integrated tree also contains `outputs/model.pkl`. The experiment retrains from source-derived settings on the common split, so none of those previously trained objects supplies holdout scores. Anthony's individual scripts generate their trained objects locally.

Clone or fetch the repository with GitHub access, then inspect pinned objects even if a branch moves. Avoid a shallow clone for Anthony's commit. For example:

```powershell
git fetch origin
git show 8b8a8b4749f2c225b1b0336fd440a778437c4ae0:Anthony_COMP309_GroupProject2_Contribution/Student3_Random_Forest.py
git archive --format=zip --output=mahlia-source.zip 908571156e195967a19eb0dc357c58101717e11d src data requirements.txt
```

The individual source archives and the local copies used earlier matched the raw CRLF checksum in [README.md](README.md). The integrated and main snapshots store LF endings. After newline normalization, their SHA-256 matches the study snapshot's normalized value, `d2335d67984f417a5f9e6313aa6d7c9bdaefb00ee70426b0fc112f20c2ab9704`. The study inspected the final team source for attribution and protocol differences. Reinaldo's existing analyses and maps retain their original paths. This addition credits teammates' estimator choices without redistributing their source or model binaries.

## Two kinds of runs

The original scripts were exercised in separate, disposable source copies. Their own cohorts, row splits, objectives and thresholds apply to those native runs. See [results/native_runs.csv](results/native_runs.csv) for execution evidence and [REPORT.md](REPORT.md) for the common results. The shared experiment reconstructs estimator settings in `model_specs.py` and fits each model from scratch on an identical eligible training pool. Each model receives the same input fields and fold-fitted representation. Variants keep source-derived model and balancing choices where indicated.

To exercise the originals, extract each pinned tree to a scratch directory and use Python 3.12 in `comp309`. Run Reinaldo's `Reinaldo_ML_Analysis.py` from his contribution directory. Run Anthony's data prep, Student1–Student5 scripts, then `Bicycle_Theft_Compare_Models.py` from his contribution directory. From Sahil's archive root, run `python src/Bicycle_Theft_Model_Building.py`. From Mahlia's archive root, run the v1 model-building script and the v2/v3 improvement scripts. Preserve the prepared `data/` files from Mahlia's ref. For the v2/v3 scripts, create `figures/v2/` and `backend/model/` in a source-only extraction. The v2 plotting call in scikit-learn 1.9 also needs a float view of the requested partial-dependence column. Convert the plotting sample only, after fitting and evaluation.

| Candidate IDs | Settings carried forward | Main changes under the common protocol |
| --- | --- | --- |
| `r_lr`, `r_dt`, `r_rf` | Liblinear logistic regression, entropy tree and 150-tree forest with original weighted and unweighted grids | Shared features including report delay in the report-time experiment, common grouped CV and validation budget |
| `a_lr`, `a_dt`, `a_rf`, `a_knn`, `a_gb` | Five Student estimators with 1:1 training SMOTE and rounding of synthetic one-hot bits | Within-fold imputation and encoding, AP search, and bounded tree and boosting grids. Boosting uses fixed iterations to avoid an internal row split. |
| `s_lr`, `s_dt` | Balanced logistic regression and balanced decision tree, source regularization grid and selected depth/leaf pairs | Common features, event splits, known outcomes and AP tuning |
| `m_lr`, `m_dt`, `m_rf` | Mahlia v1 logistic, tree and 200-tree forest settings, with the v2 logistic iteration limit and one v2 forest leaf-size option | Reduced source-derived grids, common features and original class-weight options |
| `m_rf_v3`, `m_gb`, `m_vote` | 300-tree base random forest, v3 histogram boosting settings, and equal soft vote of LR/RF/HGB | Common features with the base configurations. The extended experiments in her source evaluate model text, location encodings, date weighting and open cases. |

The adapted models test source configurations under a common feature and split protocol. AP differences reflect the combined estimator and imbalance strategy. To isolate an algorithm effect, a matched experiment would also hold the imbalance strategy fixed.

## Data and target

The input is a single Toronto Police Service public export with 41,411 bicycle rows and 35 fields. `RECOVERED` is the positive outcome and `STOLEN` is the negative outcome at snapshot time. The code keeps occurrence year 2014 onward, filters to those two outcomes, drops empty event IDs, and removes exact duplicate rows across all columns except the object identifier. It keeps the lowest `OBJECTID` per duplicate set. Multiple distinct bike rows can share an event or have different labels within that event. Modelling and metrics use bike rows. Partitioning and uncertainty use events.

The primary cohort uses the same offence code families as Mahlia's theft-victim proxy. A normalized `PRIMARY_OFFENCE` beginning with `THEFT`, `B&E` or `ROBBERY` qualifies. Codes such as `PROPERTY - FOUND`, `PROPERTY - RECOVERED`, possession offences and other nonmatching codes fall outside the proxy. The public export contains no reporter type or reliable owner-report flag. Codes can change after reporting, and bicycle thefts can appear under other offences. The proxy may exclude genuine victim reports and include reports initiated by others. The full known-outcome comparison retains all offence codes and uses the same event assignments. Both pipelines exclude offence codes as features.

## Freeze and fitting order

1. Assign full-cohort events, then use those frozen assignments for every analysis. `event_splits.csv` contains each event's approximately 60/20/20 train/validation/test partition and a common four-fold training CV assignment. Event-level strata combine primary membership, any primary recovery and any full-cohort recovery. The two partition seeds are 20261207 and 20261208. Training CV uses 20261209. The verifier reconstructs the assignment once and compares its canonical SHA-256 to the shipped manifest.
2. Use occurrence year, hour, month and weekday, plus bike type, make, positive log cost, location and premises descriptions, and log days from occurrence to report. Parse dates as UTC for the difference. Negative or unparseable delays and nonpositive cost become missing. Raw dates, identifiers, offence, status, coordinates, bike speed and free-text bike model are excluded from model inputs. The no-delay analysis removes delay and therefore uses neither raw date. See the field-level decisions and missingness CSVs for details.
3. Within each training fold, learn numeric median imputation and standardization, constant categorical missing filling, and one-hot categories with a 1% rare-category threshold. Apply SMOTE after training transformation for Anthony's variants only, using the fold's training rows. Round synthetic categorical bits as in his source. Rounding can yield imperfect one-hot combinations. Validation and holdout retain real rows at natural prevalence. Class weights for other candidates derive from the labels in that fit. `threadpoolctl` limits numerical threads and RF uses one job for reproducibility.
4. Rank hyperparameters within each candidate by mean four-fold **training** CV AP, then mean fold AUC and stable grid order. Refit selected hyperparameters on each cohort's training partition. Rank each cohort's fitted models by validation AP, then validation ROC-AUC and model ID. The sensitivities reuse the primary training CV configurations and fit their own training rows, imputation, encodings and validation cutoff. Model scores are rounded to 12 decimal places consistently across rankings, CV and thresholds. `selection_frozen.json` persists all decisions before transforming or scoring any holdout rows. Holdout transformations come from the preprocessor fitted on training rows.
5. Freeze a strict score cutoff at the first score outside the validation budget. A tie at the cutoff can leave the budget partly unfilled. Test flags can land above or below 10% as score distributions change. Separately rank exactly `floor(n/10)` rows on each holdout, breaking score ties by BLAKE2b hashes of public `OBJECTID` with a fixed salt. A second salt generates the reproducible uniform random ranking score. The negative majority baseline assigns zero scores and zero threshold flags. Its exact top-k column uses the same label-independent tie rule.
6. Evaluate all configurations on frozen holdouts. Paired percentile intervals resample entire event groups with replacement 1,500 times, multiplying each selected event's row weights as a unit. The same draw is used for all models within a cohort. Subtract that cohort's validation winner's score from each model's score. Uncertainty is conditional on the fitted models, observed holdout and snapshot. The intervals are pointwise.

Report delay can be known after a report is filed if the original timestamps are recorded. It is unavailable at theft time and may reflect a delayed or revised administrative record, or recovery preceding the recorded report. Other reported bike details and costs can also change. The snapshot has no reliable field history or follow-up horizon to validate prospective scoring. The date ablation addresses one timing dependency and the full-data sensitivity exposes the influence of the offence filter. Both are descriptive internal checks.

## Run record

`results/run_metadata.json` stores dependency versions, the snapshot hash, event manifest hash and CV candidate count. `results/selection_frozen.json`, all fold scores, compressed validation and holdout rows, per-model scores and flags, class and feature audits, and paired bootstrap intervals support independent inspection. All candidate scores are uncalibrated. The output metadata and scripts use portable paths.

The terminal run used the Anaconda `comp309` interpreter, Python 3.12.16. The repeat used Spyder 6.1.5's console kernel stack (`spyder-kernels` 3.1.6) with the same interpreter. The verifier independently recomputed 54 holdout metric rows, validated predicted flags and exact top-k counts, and matched all 32 original study files across the two runs. Gzip comparisons use the decompressed CSV contents. The summary adds two charts generated from those verified tables.

The native runs completed for Reinaldo's three models, Anthony's five Student models, Sahil's two models and Mahlia's v1 suite and later v2/v3 experiments. Mahlia's v2 original completed model selection and holdout scoring before scikit-learn 1.9 stopped at a plotting call. The successful rerun used a float view only at that plotting call and created the output directories ahead of time. v3's source run also used those directories. The group repository's historical code and models stayed in their source commits.
