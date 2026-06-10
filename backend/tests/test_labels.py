import pandas as pd
from backend.pipeline.labels import add_targets

def test_next_day_return_target():
    close = pd.Series([10, 11, 12], dtype=float,
                      index=pd.date_range("2020-01-01", periods=3, freq="B"))
    df = pd.DataFrame({"Close": close})
    out = add_targets(df, return_horizon=1, downturn_horizon=1, downturn_threshold=-0.02)
    assert abs(out["target_ret"].iloc[0] - 0.1) < 1e-9
    assert pd.isna(out["target_ret"].iloc[-1])

def test_downturn_label_threshold():
    close = pd.Series([100, 97, 99], dtype=float,
                      index=pd.date_range("2020-01-01", periods=3, freq="B"))
    df = pd.DataFrame({"Close": close})
    out = add_targets(df, return_horizon=1, downturn_horizon=1, downturn_threshold=-0.02)
    assert out["downturn"].iloc[0] == 1
    assert out["downturn"].iloc[1] == 0
