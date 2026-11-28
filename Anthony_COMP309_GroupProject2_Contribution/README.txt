COMP309 Group Project 2 - Bicycle Theft in Toronto
=====================================================

SETUP (once per laptop)
    pip install -r requirements.txt
    Keep every file in this one folder, together with the dataset CSV.

RUN ORDER (open each file in Spyder and press F5)
    1. Bicycle_Theft_Data_Exploration.py   Data exploration: charts in figures/, Folium maps in maps/
    2. Bicycle_Theft_Data_Prep.py          Cleaning, feature selection, train/test split,
                                           BALANCING with SMOTE -> saves prepared/prepared_data.pkl
    3. Bicycle_Theft_Feature_and_Balancing_Tests.py
                                           Proves our choices: tests 7 feature combinations and
                                           5 balancing methods with cross-validation (about 2 minutes)
    4. Each student runs their own model:
         Student1_Logistic_Regression.py   (about 10 seconds)
         Student2_Decision_Tree.py         (about 30 seconds)
         Student3_Random_Forest.py         (about 1-2 minutes)
         Student4_KNN.py                   (about 30 seconds)
         Student5_Gradient_Boosting.py     (about 2-3 minutes)
       Each one tunes its model, tests it, and saves it to models/ (pickle).
    5. Bicycle_Theft_Compare_Models.py     Compares all models, picks the best,
                                           saves best_model.pkl + model_columns.json for the Flask API

    model_utils.py holds the steps every model shares (don't run it directly).
    Write your name at the top of your Student file.

CHECKPOINT 2 (Dec 1) - WHERE EACH REQUIREMENT IS
    Data modelling
      Missing data, categories, scaling ........ Bicycle_Theft_Data_Prep.py sections 1 and 4
      Feature selection ........................ Data_Prep section 2 (dropped columns + mutual information)
                                                 + Feature_and_Balancing_Tests Test 1 (7 combinations)
      Train / test split ....................... Data_Prep section 3 (80/20, stratified)
      Imbalanced classes ....................... Data_Prep section 5 (SMOTE, before/after chart)
                                                 + Feature_and_Balancing_Tests Test 2 (5 methods)
    Predictive model building .................. Student1 to Student5 files (LR + DT required, plus RF, KNN, GB)
    Model scoring and evaluation ............... each Student file (scores, confusion matrix, ROC)
                                                 + Bicycle_Theft_Compare_Models.py (side by side, best model)

RESULTS (test set: 8,040 real thefts, 80 recovered)
    Model                 ROC-AUC   Recall   Precision
    Random Forest          0.744    21.2%    14.8%     <- best model
    Gradient Boosting      0.741    17.5%    14.7%
    Logistic Regression    0.726    66.3%     2.2%
    Decision Tree          0.672    48.8%     2.0%
    KNN                    0.649    50.0%     1.9%
    (Your numbers can differ very slightly on a different scikit-learn version.)

NOTES
    * best_model.pkl must be loaded by the Flask API on the SAME scikit-learn version it was
      trained with - if Flask gives an error loading it, re-run steps 2-4 on that laptop.
    * model_columns.json lists the 14 inputs the API needs, plus an example request for POSTMAN.
