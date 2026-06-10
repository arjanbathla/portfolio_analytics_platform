import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

def time_train_test_split(df: pd.DataFrame, test_fraction: float):
    df = df.sort_index()
    n_test = int(len(df) * test_fraction)
    return df.iloc[:-n_test], df.iloc[-n_test:]

def walk_forward_splits(n_samples: int, n_splits: int):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    return list(tscv.split(np.arange(n_samples)))
