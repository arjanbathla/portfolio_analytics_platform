import pandas as pd
import yfinance as yf
from backend.config import ARTIFACTS_DIR, START_DATE, END_DATE

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

def _cache_path(ticker: str) -> str:
    return str(ARTIFACTS_DIR / f"ohlcv_{ticker}.parquet")

def get_ohlcv(ticker: str, start: str = START_DATE, end: str = END_DATE,
              use_cache: bool = True) -> pd.DataFrame:
    path = _cache_path(ticker)
    if use_cache:
        try:
            return pd.read_parquet(path)
        except (FileNotFoundError, OSError):
            pass
    df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                     progress=False)
    if df.empty:
        raise ValueError(f"no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS].copy()
    df.index.name = "Date"
    df.to_parquet(path)
    return df

def load_all(tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            out[t] = get_ohlcv(t)
        except Exception as e:  # keep going if one ticker fails
            print(f"skip {t}: {e}")
    return out
