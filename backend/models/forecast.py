import numpy as np
from backend.models.baselines import naive_price_forecast
from backend.evaluation.metrics import mae

def forecast_arima(series, horizon, order=(5, 1, 0)):
    from statsmodels.tsa.arima.model import ARIMA
    res = ARIMA(series, order=order).fit()
    return np.asarray(res.forecast(horizon))

def forecast_sarima(series, horizon, order=(1, 1, 1), seasonal=(0, 0, 0, 0)):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    res = SARIMAX(series, order=order, seasonal_order=seasonal,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.asarray(res.forecast(horizon))

def forecast_prophet(series, horizon):
    try:
        from prophet import Prophet
    except Exception:
        return None
    import pandas as pd
    df = pd.DataFrame({"ds": pd.date_range("2000-01-01", periods=len(series), freq="B"),
                       "y": series})
    m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    m.fit(df)
    future = m.make_future_dataframe(periods=horizon, freq="B")
    return m.predict(future)["yhat"].values[-horizon:]

def forecast_lstm(series, horizon, lookback=20, epochs=10):
    try:
        import tensorflow as tf
        from tensorflow import keras
    except Exception:
        return None
    s = np.asarray(series, dtype="float32")
    mu, sd = s.mean(), s.std() + 1e-8
    sn = (s - mu) / sd
    X, y = [], []
    for i in range(len(sn) - lookback):
        X.append(sn[i:i+lookback]); y.append(sn[i+lookback])
    X = np.array(X)[..., None]; y = np.array(y)
    model = keras.Sequential([keras.layers.Input((lookback, 1)),
                              keras.layers.LSTM(32), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
    window = sn[-lookback:].tolist(); preds = []
    for _ in range(horizon):
        p = model.predict(np.array(window[-lookback:])[None, :, None], verbose=0)[0, 0]
        preds.append(p); window.append(p)
    return np.array(preds) * sd + mu

def evaluate_forecasts(series, horizon=30):
    series = np.asarray(series, dtype=float)
    train, test = series[:-horizon], series[-horizon:]
    naive = naive_price_forecast(train[-1], horizon)
    naive_mae = mae(test, naive)
    out = {"naive": {"mae": float(naive_mae), "beats_naive": False}}
    candidates = {
        "arima": lambda: forecast_arima(train, horizon),
        "sarima": lambda: forecast_sarima(train, horizon),
        "prophet": lambda: forecast_prophet(train, horizon),
        "lstm": lambda: forecast_lstm(train, horizon),
    }
    for name, fn in candidates.items():
        err = None
        try:
            pred = fn()
        except Exception as e:  # a model that errors is different from one not installed
            print(f"{name} failed: {e}")
            pred, err = None, str(e)
        if pred is None:
            # available False = library not installed (err None) OR it errored (err set)
            out[name] = {"mae": None, "beats_naive": None, "available": False, "error": err}
            continue
        m = mae(test, pred)
        out[name] = {"mae": float(m), "beats_naive": bool(m < naive_mae),
                     "available": True, "error": None}
    return out
