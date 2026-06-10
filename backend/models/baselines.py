import numpy as np

def naive_return_pred(n: int) -> np.ndarray:
    # random walk: best guess of next return is 0
    return np.zeros(n)

def naive_price_forecast(last_value: float, horizon: int) -> np.ndarray:
    # tomorrow = today, flat
    return np.full(horizon, last_value, dtype=float)
