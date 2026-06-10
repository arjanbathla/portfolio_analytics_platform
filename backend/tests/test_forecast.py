import numpy as np, pytest
from backend.models.forecast import (forecast_arima, evaluate_forecasts,
                                     forecast_prophet, forecast_lstm)

def _series(n=200):
    rng = np.random.RandomState(0)
    return np.cumsum(rng.randn(n)) + 100

def test_arima_forecast_length():
    s = _series()
    fc = forecast_arima(s[:-30], horizon=30)
    assert len(fc) == 30

def test_evaluate_forecasts_includes_naive():
    s = _series()
    rep = evaluate_forecasts(s, horizon=30)
    assert "naive" in rep and "mae" in rep["naive"]
    for m in rep:
        assert "beats_naive" in rep[m]

def _installed(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None

def test_lazy_models_return_none_when_absent():
    # the core contract: missing heavy libs degrade to None, never crash the import
    s = _series()
    if not _installed("prophet"):
        assert forecast_prophet(s[:-30], 30) is None
    if not _installed("tensorflow"):
        assert forecast_lstm(s[:-30], 30) is None

def test_unavailable_model_reports_in_evaluate():
    s = _series()
    rep = evaluate_forecasts(s, horizon=30)
    for name in ("prophet", "lstm"):
        if not _installed("prophet" if name == "prophet" else "tensorflow"):
            assert rep[name]["available"] is False
            assert rep[name]["mae"] is None
