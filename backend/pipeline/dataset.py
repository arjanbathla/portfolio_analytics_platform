import pandas as pd
from backend.config import (get_tickers, RETURN_HORIZON, DOWNTURN_HORIZON,
                            DOWNTURN_THRESHOLD)
from backend.pipeline.data import get_ohlcv
from backend.pipeline.features import add_features, FEATURE_COLS
from backend.pipeline.labels import add_targets

def build_ticker(ticker: str) -> pd.DataFrame:
    df = get_ohlcv(ticker)
    df = add_features(df)
    df = add_targets(df, RETURN_HORIZON, DOWNTURN_HORIZON, DOWNTURN_THRESHOLD)
    df["ticker"] = ticker
    return df.dropna(subset=FEATURE_COLS + ["target_ret", "downturn"])

def build_panel(tickers: list[str] | None = None) -> pd.DataFrame:
    tickers = tickers or get_tickers()
    frames = []
    for t in tickers:
        try:
            frames.append(build_ticker(t))
        except Exception as e:
            print(f"skip {t}: {e}")
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames).sort_index()
    return panel
