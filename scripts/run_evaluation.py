import json, time
import numpy as np
import joblib
from backend.config import (ARTIFACTS_DIR, get_tickers, CV_SPLITS, TEST_FRACTION,
                            DOWNTURN_THRESHOLD, DOWNTURN_HORIZON, RETURN_HORIZON)
from backend.pipeline.dataset import build_panel
from backend.pipeline.features import FEATURE_COLS
from backend.pipeline.data import get_ohlcv
from backend.models.regression import evaluate_regressors, make_regressors
from backend.models.classifier import evaluate_classifiers, make_classifiers
from backend.models.forecast import evaluate_forecasts

def main(tickers=None, forecast_tickers=None):
    tickers = tickers or get_tickers()
    panel = build_panel(tickers)
    X = panel[FEATURE_COLS].to_numpy()
    y_ret = panel["target_ret"].to_numpy()
    y_dn = panel["downturn"].astype(int).to_numpy()

    reg = evaluate_regressors(X, y_ret, n_splits=CV_SPLITS)
    clf = evaluate_classifiers(X, y_dn, n_splits=CV_SPLITS)

    n_test = int(len(X) * TEST_FRACTION)

    # serialize best regressor (lowest mae excluding naive), fit on the time-ordered train split
    best_reg_name = min((k for k in reg if k != "naive"), key=lambda k: reg[k]["mae"])
    best_reg = next(m for m in make_regressors() if m.name == best_reg_name)
    best_reg.fit(X[:-n_test], y_ret[:-n_test])
    joblib.dump({"model": best_reg, "features": FEATURE_COLS, "name": best_reg_name},
                ARTIFACTS_DIR / "regressor.pkl")

    # serialize best classifier (highest pr_auc), fit on the time-ordered train split
    best_clf_name = max(clf, key=lambda k: clf[k]["pr_auc"])
    best_clf = dict(make_classifiers())[best_clf_name]
    best_clf.fit(X[:-n_test], y_dn[:-n_test])
    joblib.dump({"model": best_clf, "features": FEATURE_COLS, "name": best_clf_name,
                 "threshold": DOWNTURN_THRESHOLD, "horizon": DOWNTURN_HORIZON},
                ARTIFACTS_DIR / "classifier.pkl")

    if forecast_tickers is None:
        forecast_tickers = tickers[:5]
    forecasts = {}
    for t in forecast_tickers:
        try:
            close = get_ohlcv(t)["Close"].to_numpy()
            forecasts[t] = evaluate_forecasts(close, horizon=30)
        except Exception as e:
            print(f"forecast skip {t}: {e}")

    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {"return_horizon": RETURN_HORIZON, "downturn_horizon": DOWNTURN_HORIZON,
                   "downturn_threshold": DOWNTURN_THRESHOLD, "cv_splits": CV_SPLITS,
                   "n_rows": int(len(panel)), "n_tickers": int(panel["ticker"].nunique())},
        "regression": reg,
        "downturn": {"class_balance": float(np.mean(y_dn)), "best_model": best_clf_name,
                     "models": clf},
        "forecast": forecasts,
        "best_regressor": best_reg_name,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("wrote metrics.json")
    return metrics

if __name__ == "__main__":
    main()
