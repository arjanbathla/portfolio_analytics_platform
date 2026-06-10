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

def test_download_flattens_and_writes(tmp_path, monkeypatch):
    # mock yfinance so we cover the download -> flatten -> write path offline
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["X"]])
    raw = pd.DataFrame([[10, 12, 9, 11, 1000]], columns=cols,
                       index=pd.to_datetime(["2020-01-02"]))
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: raw)
    p = tmp_path / "ohlcv_X.parquet"
    monkeypatch.setattr(data, "_cache_path", lambda t: str(p))
    out = data.get_ohlcv("X", use_cache=False)
    assert list(out.columns) == data.COLUMNS
    assert p.exists()  # cache was written

@pytest.mark.live
def test_live_download(tmp_path, monkeypatch):
    # write to a temp cache so the live download never clobbers the real parquet cache
    monkeypatch.setattr(data, "_cache_path", lambda t: str(tmp_path / f"ohlcv_{t}.parquet"))
    df = data.get_ohlcv("AAPL", start="2023-01-01", end="2023-02-01", use_cache=False)
    assert not df.empty
    assert set(data.COLUMNS).issubset(df.columns)
