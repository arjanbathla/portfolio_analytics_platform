import numpy as np
import pandas as pd

FEATURE_COLS = [
    "sma_5", "sma_10", "sma_20", "sma_50",
    "ema_12", "ema_26",
    "vol_10", "vol_20", "atr_14",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "mom_10",
    "ret_lag_1", "ret_lag_5", "ret_lag_10",
    "vol_z_20",
]

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    ret = close.pct_change(fill_method=None)  # don't forward-fill gaps into fake 0% returns

    for w in (5, 10, 20, 50):
        out[f"sma_{w}"] = close.rolling(w).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    out["vol_10"] = ret.rolling(10).std()
    out["vol_20"] = ret.rolling(20).std()
    out["atr_14"] = _atr(out, 14)

    out["rsi_14"] = _rsi(close, 14)

    macd = out["ema_12"] - out["ema_26"]
    out["macd"] = macd
    out["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["mom_10"] = close - close.shift(10)

    out["ret_lag_1"] = ret
    out["ret_lag_5"] = close.pct_change(5, fill_method=None)
    out["ret_lag_10"] = close.pct_change(10, fill_method=None)

    vol = out["Volume"]
    out["vol_z_20"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    return out
