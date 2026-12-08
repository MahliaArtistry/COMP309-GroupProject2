"""Source-derived estimator settings for the common pipeline. See CONTEXT.md."""

from dataclasses import dataclass

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Model:
    key: str
    author: str
    name: str
    estimator: object
    options: tuple
    balance: str = "none"


def forest(trees, **params):
    return RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=1, **params)


def gradient(**params):
    return HistGradientBoostingClassifier(random_state=42, early_stopping=False, **params)


def specs():
    original_rf = dict(max_depth=12, min_samples_leaf=50)
    original_gb = dict(learning_rate=.05, max_iter=200, max_leaf_nodes=15,
                       min_samples_leaf=50, l2_regularization=1.0)
    return (
        Model("r_lr", "Reinaldo", "Logistic regression",
              LogisticRegression(solver="liblinear", max_iter=3000, random_state=42),
              tuple(dict(C=c, class_weight=w) for c in (.1, 1.) for w in (None, "balanced"))),
        Model("r_dt", "Reinaldo", "Decision tree",
              DecisionTreeClassifier(criterion="entropy", min_samples_leaf=30, random_state=42),
              tuple(dict(max_depth=d, class_weight=w) for d in (4, 8) for w in (None, "balanced"))),
        Model("r_rf", "Reinaldo", "Random forest", forest(150),
              tuple(dict(max_depth=d, min_samples_leaf=l, class_weight=w)
                    for d, l in ((8, 10), (None, 5)) for w in (None, "balanced"))),
        Model("a_lr", "Anthony", "Logistic regression", LogisticRegression(max_iter=2000),
              tuple(dict(C=c) for c in (.001, .01, .1, 1, 10)), "smote_round"),
        Model("a_dt", "Anthony", "Decision tree", DecisionTreeClassifier(random_state=42),
              tuple(dict(max_depth=d, min_samples_leaf=l, criterion=c)
                    for d, l, c in ((4, 50, "gini"), (8, 50, "gini"),
                                    (8, 20, "entropy"), (12, 100, "entropy"))), "smote_round"),
        Model("a_rf", "Anthony", "Random forest", forest(200),
              tuple(dict(max_depth=d, min_samples_leaf=l) for d in (10, 20) for l in (5, 20)),
              "smote_round"),
        Model("a_knn", "Anthony", "K-nearest neighbors", KNeighborsClassifier(n_jobs=1),
              tuple(dict(n_neighbors=k, weights=w) for k in (15, 51, 101)
                    for w in ("uniform", "distance")), "smote_round"),
        Model("a_gb", "Anthony", "Histogram gradient boosting", gradient(),
              tuple(dict(learning_rate=r, max_depth=d, max_iter=i)
                    for r, d, i in ((.05, 3, 200), (.1, 3, 400), (.05, 6, 200), (.1, 6, 400))),
              "smote_round"),
        # Published settings from Anthony's personal branch at 3a826c5.
        Model("a_latest_rf", "Anthony", "Random forest (new branch)", forest(200),
              (dict(max_depth=20, min_samples_leaf=20),), "smote_round"),
        Model("a_latest_gb", "Anthony", "Histogram gradient boosting (new branch)", gradient(),
              (dict(learning_rate=.05, max_depth=3, max_iter=200),), "smote_round"),
        Model("a_latest_knn", "Anthony", "K-nearest neighbors (new branch)", KNeighborsClassifier(n_jobs=1),
              (dict(n_neighbors=101, weights="uniform"),), "smote_round"),
        Model("s_lr", "Sahil", "Logistic regression",
              LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
              tuple(dict(C=c) for c in (.001, .01, .1, 1))),
        Model("s_dt", "Sahil", "Decision tree", DecisionTreeClassifier(class_weight="balanced", random_state=42),
              tuple(dict(max_depth=d, min_samples_leaf=l) for d, l in ((3, 50), (5, 20), (8, 50), (12, 100)))),
        Model("m_lr", "Mahlia", "Logistic regression",
              LogisticRegression(max_iter=4000),
              tuple(dict(C=c, class_weight=w) for c, w in ((.01, None), (.1, None), (1, "balanced")))),
        Model("m_dt", "Mahlia", "Decision tree", DecisionTreeClassifier(random_state=42),
              tuple(dict(max_depth=d, min_samples_leaf=l, criterion=c, class_weight=w)
                    for d, l, c, w in ((3, 50, "gini", None), (5, 20, "gini", "balanced"),
                                       (8, 50, "entropy", None)))),
        Model("m_rf", "Mahlia", "Random forest (v1)", forest(200),
              tuple(dict(max_depth=d, min_samples_leaf=l, class_weight=w)
                    for d, l, w in ((None, 5, None), (12, 20, "balanced_subsample"), (12, 50, None)))),
        Model("m_rf_v3", "Mahlia", "Random forest (v3 base)", forest(300, **original_rf), ({},)),
        Model("m_gb", "Mahlia", "Histogram gradient boosting (v3)", gradient(**original_gb), ({},)),
        Model("m_vote", "Mahlia", "Soft vote (v3 base)",
              VotingClassifier([
                  ("lr", LogisticRegression(C=.1, max_iter=4000)),
                  ("rf", forest(300, **original_rf)), ("gb", gradient(**original_gb))
              ], voting="soft"), ({},)),
        # Mahlia's clean pipeline (4793e12) uses these settings for its final recovery features.
        Model("m_clean_lr", "Mahlia", "Logistic regression (clean branch)", LogisticRegression(max_iter=5000),
              (dict(C=.01, class_weight="balanced"),)),
        Model("m_clean_dt", "Mahlia", "Decision tree (clean branch)", DecisionTreeClassifier(random_state=42),
              (dict(criterion="entropy", max_depth=12, min_samples_leaf=100, class_weight="balanced"),)),
        Model("m_clean_rf", "Mahlia", "Random forest (clean branch)", forest(300),
              (dict(max_depth=8, min_samples_leaf=30, class_weight="balanced"),)),
    )
