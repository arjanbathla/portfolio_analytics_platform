import numpy as np, pandas as pd
import scripts.run_evaluation as runner
from backend.pipeline.features import FEATURE_COLS

def _toy_panel(tickers=None):
    rng = np.random.RandomState(0)
    n = 300
    df = pd.DataFrame({c: rng.randn(n) for c in FEATURE_COLS},
                      index=pd.date_range("2018-01-01", periods=n, freq="B"))
    df["target_ret"] = rng.randn(n) * 0.01
    df["downturn"] = (rng.rand(n) < 0.15).astype(int)
    df["ticker"] = "X"
    return df

def _toy_close(ticker):
    rng = np.random.RandomState(1)
    return pd.DataFrame({"Close": np.cumsum(rng.randn(120)) + 100},
                        index=pd.date_range("2018-01-01", periods=120, freq="B"))

def test_runner_writes_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_panel", _toy_panel)
    monkeypatch.setattr(runner, "get_ohlcv", _toy_close)
    monkeypatch.setattr(runner, "ARTIFACTS_DIR", tmp_path)
    m = runner.main(tickers=["X"], forecast_tickers=["X"])
    assert "regression" in m and "downturn" in m and "forecast" in m
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "regressor.pkl").exists()
    assert (tmp_path / "classifier.pkl").exists()
