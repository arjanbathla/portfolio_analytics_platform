import numpy as np, pytest
from backend.models.forecast import forecast_arima, evaluate_forecasts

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
