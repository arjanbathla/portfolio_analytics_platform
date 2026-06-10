import numpy as np
from backend.evaluation.metrics import regression_report, classification_report_pr, mae

def test_mae_basic():
    assert abs(mae(np.array([1.0, 2.0]), np.array([1.5, 2.5])) - 0.5) < 1e-9

def test_regression_report_keys():
    y = np.array([0.01, -0.02, 0.0, 0.03])
    p = np.zeros_like(y)
    r = regression_report(y, p)
    assert {"r2", "mae", "rmse"}.issubset(r)

def test_classification_report_pr_keys():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    r = classification_report_pr(y, proba, threshold=0.5)
    assert {"precision", "recall", "f1", "pr_auc", "positive_rate", "pr_curve"}.issubset(r)
