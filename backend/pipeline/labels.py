import pandas as pd

def add_targets(df: pd.DataFrame, return_horizon: int, downturn_horizon: int,
                downturn_threshold: float) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["target_ret"] = close.shift(-return_horizon) / close - 1.0
    fwd = close.shift(-downturn_horizon) / close - 1.0
    out["fwd_ret"] = fwd
    # nullable Int64 so the NA rows (no full forward window) stay NA, not silently 0
    out["downturn"] = (fwd < downturn_threshold).where(fwd.notna(), other=pd.NA).astype("Int64")
    return out
