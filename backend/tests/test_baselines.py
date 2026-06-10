import numpy as np
from backend.models.baselines import naive_return_pred, naive_price_forecast

def test_naive_return_zero():
    assert np.all(naive_return_pred(5) == 0)

def test_naive_price_flat():
    out = naive_price_forecast(123.0, 3)
    assert out.tolist() == [123.0, 123.0, 123.0]
