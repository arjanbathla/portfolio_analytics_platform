import numpy as np
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from backend.evaluation.metrics import classification_report_pr
from backend.pipeline.splits import walk_forward_splits

def make_classifiers():
    return [
        ("xgboost", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, eval_metric="logloss",
                                  tree_method="hist", n_jobs=2)),
        ("lightgbm", LGBMClassifier(n_estimators=300, num_leaves=31,
                                    learning_rate=0.05, subsample=0.8, n_jobs=2,
                                    verbose=-1)),
        ("random_forest", RandomForestClassifier(n_estimators=300, max_depth=8,
                                                 class_weight="balanced", n_jobs=2)),
    ]

def tune(name, estimator, X, y, n_splits=3):
    grids = {
        "xgboost": {"max_depth": [3, 4, 6], "learning_rate": [0.03, 0.05, 0.1]},
        "lightgbm": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.05, 0.1]},
        "random_forest": {"max_depth": [6, 8, 12], "n_estimators": [200, 400]},
    }
    if name not in grids:
        raise ValueError(f"unknown classifier: {name!r}")
    search = RandomizedSearchCV(
        estimator, grids[name], n_iter=4, scoring="average_precision",
        cv=TimeSeriesSplit(n_splits=n_splits), random_state=0, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_

def evaluate_classifiers(X, y, n_splits=5):
    out = {}
    for name, est in make_classifiers():
        precs, recs, aucs, rates = [], [], [], []
        for tr, te in walk_forward_splits(len(X), n_splits):
            est.fit(X[tr], y[tr])
            proba = est.predict_proba(X[te])[:, 1]
            rep = classification_report_pr(y[te], proba, threshold=0.5)
            precs.append(rep["precision"]); recs.append(rep["recall"])
            aucs.append(rep["pr_auc"]); rates.append(rep["positive_rate"])
        out[name] = {"precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
                     "pr_auc": float(np.mean(aucs)), "positive_rate": float(np.mean(rates))}
    return out
