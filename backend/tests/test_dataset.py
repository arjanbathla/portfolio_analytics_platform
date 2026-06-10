import numpy as np, pandas as pd
from backend.pipeline import dataset
from backend.pipeline.features import FEATURE_COLS

def _toy_ohlcv(*a, **k):
    n = 120
    close = pd.Series(100 + np.cumsum(np.random.RandomState(0).randn(n)), dtype=float)
    return pd.DataFrame({"Open": close, "High": close+1, "Low": close-1,
                         "Close": close, "Volume": np.arange(1, n+1, dtype=float)},
                        index=pd.date_range("2020-01-01", periods=n, freq="B"))

def test_build_ticker_clean(monkeypatch):
    monkeypatch.setattr(dataset, "get_ohlcv", _toy_ohlcv)
    out = dataset.build_ticker("X")
    assert not out[FEATURE_COLS].isna().any().any()
    assert set(out["downturn"].unique()).issubset({0, 1})
    assert (out["ticker"] == "X").all()
