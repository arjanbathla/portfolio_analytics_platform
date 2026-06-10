import numpy as np
import pandas as pd
from backend.pipeline.splits import time_train_test_split, walk_forward_splits

def _df():
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    return pd.DataFrame({"x": np.arange(100), "Date": idx}).set_index("Date")

def test_train_before_test_in_time():
    df = _df()
    train, test = time_train_test_split(df, test_fraction=0.2)
    assert train.index.max() < test.index.min()
    assert len(test) == 20

def test_walk_forward_train_indices_precede_test():
    df = _df()
    for tr, te in walk_forward_splits(len(df), n_splits=5):
        assert tr.max() < te.min()
