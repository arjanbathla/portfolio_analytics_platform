import numpy as np
from backend.models.classifier import make_classifiers, evaluate_classifiers

def test_classifier_names():
    names = {c[0] for c in make_classifiers()}
    assert {"xgboost", "lightgbm", "random_forest"}.issubset(names)

def test_evaluate_classifiers_reports_pr():
    rng = np.random.RandomState(0)
    X = rng.randn(400, 6)
    y = (rng.rand(400) < 0.15).astype(int)  # ~15% positive (rare)
    rep = evaluate_classifiers(X, y, n_splits=3)
    for name in ("xgboost", "lightgbm", "random_forest"):
        assert {"precision", "recall", "pr_auc", "positive_rate"}.issubset(rep[name])
