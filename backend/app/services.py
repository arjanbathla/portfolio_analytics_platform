import json
import joblib
import numpy as np
import pandas as pd
from backend.config import ARTIFACTS_DIR, get_tickers
from backend.pipeline.data import get_ohlcv
from backend.pipeline.features import add_features, FEATURE_COLS
from backend.pipeline.dataset import build_ticker
from backend.models.forecast import (forecast_arima, forecast_sarima,
                                     forecast_prophet, forecast_lstm)
from backend.models.baselines import naive_price_forecast

_reg = None
_clf = None
_metrics = None

def _load():
    global _reg, _clf, _metrics
    try:
        _reg = joblib.load(ARTIFACTS_DIR / "regressor.pkl")
    except Exception as e:
        print("no regressor.pkl:", e)
    try:
        _clf = joblib.load(ARTIFACTS_DIR / "classifier.pkl")
    except Exception as e:
        print("no classifier.pkl:", e)
    try:
        _metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text())
    except Exception as e:
        print("no metrics.json:", e)

_load()

def list_tickers():
    return get_tickers()

def known_ticker(ticker):
    return ticker.upper() in set(get_tickers())

def regressor_available():
    return _reg is not None

def classifier_available():
    return _clf is not None

def get_metrics():
    return _metrics or {}

def _latest_features(ticker):
    try:
        df = add_features(get_ohlcv(ticker)).dropna(subset=FEATURE_COLS)
    except Exception as e:
        print("no data for", ticker, e)
        return None, None
    if df.empty:
        return None, None
    return df[FEATURE_COLS].to_numpy()[-1:], df.index[-1]

def predict_return(ticker):
    if _reg is None:
        return None
    X, asof = _latest_features(ticker)
    if X is None:
        return None
    pred = float(_reg["model"].predict(X)[0])
    return {"ticker": ticker, "predicted_return": pred, "model": _reg["name"],
            "as_of": str(asof.date()), "naive_baseline": 0.0,
            "caveat": "next-day return estimate; on test data this model does NOT beat a naive zero-return baseline"}

def predict_history(ticker, n=120):
    if _reg is None:
        return None
    try:
        df = build_ticker(ticker)
    except Exception as e:
        print("no data for", ticker, e)
        return None
    if df.empty:
        return None
    tail = df.tail(n)
    preds = _reg["model"].predict(tail[FEATURE_COLS].to_numpy())
    return {"ticker": ticker,
            "dates": [str(d.date()) for d in tail.index],
            "actual_return": [float(x) for x in tail["target_ret"]],
            "predicted_return": [float(p) for p in preds]}

def predict_downturn(ticker):
    if _clf is None:
        return None
    X, asof = _latest_features(ticker)
    if X is None:
        return None
    proba = float(_clf["model"].predict_proba(X)[0, 1])
    return {"ticker": ticker, "downturn_probability": proba, "model": _clf["name"],
            "threshold": _clf["threshold"], "horizon_days": _clf["horizon"],
            "as_of": str(asof.date()),
            "caveat": "P(next-5d return < -2%); rare event - read alongside recall and PR-AUC"}

def forecast(ticker, model="arima", horizon=30):
    fns = {"arima": forecast_arima, "sarima": forecast_sarima,
           "prophet": forecast_prophet, "lstm": forecast_lstm}
    if model not in fns:
        return None
    try:
        close = get_ohlcv(ticker)["Close"]
    except Exception as e:
        print("no data for", ticker, e)
        return {"ticker": ticker, "model": model, "available": False}
    series = close.to_numpy()
    try:
        pred = fns[model](series, horizon)
    except Exception as e:
        print("forecast err:", e)
        pred = None
    if pred is None:
        return {"ticker": ticker, "model": model, "available": False}
    future = pd.bdate_range(close.index[-1], periods=horizon + 1)[1:]
    naive = naive_price_forecast(series[-1], horizon)
    return {"ticker": ticker, "model": model, "available": True,
            "dates": [str(d.date()) for d in future],
            "forecast": [float(x) for x in pred],
            "naive": [float(x) for x in naive],
            "history_dates": [str(d.date()) for d in close.index[-90:]],
            "history": [float(x) for x in series[-90:]]}

def portfolio(tickers):
    rows = []
    for t in tickers:
        r = predict_return(t)
        if r is None:
            continue
        d = predict_downturn(t)
        rows.append({"ticker": t, "predicted_return": r["predicted_return"],
                     "downturn_probability": d["downturn_probability"] if d else None})
    if not rows:
        return {"holdings": [], "n": 0, "weight_each": 0.0,
                "equal_weight_predicted_return": 0.0, "bullish_count": 0,
                "caveat": "no valid tickers"}
    mean_ret = float(np.mean([x["predicted_return"] for x in rows]))
    bullish = int(sum(1 for x in rows if x["predicted_return"] > 0))
    return {"holdings": rows, "n": len(rows), "weight_each": 1.0 / len(rows),
            "equal_weight_predicted_return": mean_ret, "bullish_count": bullish,
            "caveat": "equal-weight aggregate of model signals - NOT investment advice"}

def ticker_info(ticker):
    # current-snapshot fundamentals only - NOT point-in-time, display only
    import yfinance as yf
    try:
        info = yf.Ticker(ticker).info
    except Exception as e:
        return {"ticker": ticker, "available": False, "error": str(e)}
    if not info or info.get("marketCap") is None:
        return {"ticker": ticker, "available": False,
                "caveat": "no snapshot fundamentals returned for this symbol"}
    return {"ticker": ticker, "available": True,
            "pe_ratio": info.get("trailingPE"),
            "market_cap": info.get("marketCap"),
            "sector": info.get("sector"),
            "caveat": "current snapshot from yfinance - NOT point-in-time, NOT survivorship-bias-free; display only, never used as a model feature"}
