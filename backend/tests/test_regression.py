import numpy as np
from backend.models.regression import make_regressors, evaluate_regressors

def test_make_regressors_have_names():
    regs = make_regressors()
    names = {r.name for r in regs}
    assert {"linear", "ridge", "lasso"}.issubset(names)

def test_evaluate_returns_metrics_and_naive():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 5)
    y = rng.randn(200) * 0.01  # near-random returns
    report = evaluate_regressors(X, y, n_splits=3)
    assert "naive" in report
    for k in ("linear", "ridge", "lasso", "naive"):
        assert {"r2", "mae", "rmse"}.issubset(report[k])
