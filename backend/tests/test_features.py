import numpy as np
import pandas as pd
from backend.pipeline.features import add_features, FEATURE_COLS

def _toy():
    close = np.array([10, 11, 12, 11, 13, 14, 13, 15, 16, 15, 17, 18, 17, 19, 20],
                     dtype=float)
    df = pd.DataFrame({
        "Open": close, "High": close + 1, "Low": close - 1,
        "Close": close, "Volume": np.arange(1, len(close) + 1, dtype=float) * 100,
    }, index=pd.date_range("2020-01-01", periods=len(close), freq="B"))
    return df

def test_sma_matches_manual():
    df = add_features(_toy())
    assert abs(df["sma_5"].iloc[4] - 11.4) < 1e-9

def test_return_lag1_matches_manual():
    df = add_features(_toy())
    assert abs(df["ret_lag_1"].iloc[1] - 0.1) < 1e-9

def test_no_lookahead_features_use_only_past():
    df = _toy()
    f_full = add_features(df)
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] = 999.0
    f_mod = add_features(df2)
    t = len(df) - 2  # even the row right before the mutated one must be unaffected
    common = [c for c in FEATURE_COLS if c in f_full.columns]
    pd.testing.assert_series_equal(
        f_full[common].iloc[t], f_mod[common].iloc[t], check_names=False)

def test_feature_count_at_least_15():
    df = add_features(_toy())
    present = [c for c in FEATURE_COLS if c in df.columns]
    assert len(present) >= 15

def test_dropna_no_nans_in_feature_cols():
    df = add_features(_toy()).dropna(subset=FEATURE_COLS)
    assert not df[FEATURE_COLS].isna().any().any()
