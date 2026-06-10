import pandas as pd
import pytest
from backend.pipeline import data

def test_cache_roundtrip(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100]},
        index=pd.to_datetime(["2020-01-02"]),
    )
    df.index.name = "Date"
    p = tmp_path / "ohlcv_TEST.parquet"
    df.to_parquet(p)
    monkeypatch.setattr(data, "_cache_path", lambda t: str(p))
    out = data.get_ohlcv("TEST", use_cache=True)
    assert list(out.columns) == data.COLUMNS
    assert len(out) == 1

@pytest.mark.live
def test_live_download():
    df = data.get_ohlcv("AAPL", start="2023-01-01", end="2023-02-01", use_cache=False)
    assert not df.empty
    assert set(data.COLUMNS).issubset(df.columns)
