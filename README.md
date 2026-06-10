# Quantitative Portfolio Analytics Platform

An honest quantitative analytics platform: it predicts equity **returns** (not price levels),
classifies short-term **downturns**, and forecasts 30-day prices — and it evaluates every model
against a real baseline with strict time-ordered, leakage-free methodology. The headline is the
**"What this honestly supports"** section below: every number there is produced by the code, and
there is an explicit list of claims the results do **not** support.

## Architecture

- **Backend:** Python + FastAPI. Heavy training runs offline (`scripts/run_evaluation.py`) and writes
  `backend/artifacts/metrics.json` plus serialized models. The API serves those cached artifacts with
  light per-request inference, so measured latency reflects serving, not training.
- **Frontend:** Next.js 14 (App Router) + TypeScript + Recharts: ticker selection, predictions-vs-actuals,
  a model-comparison table driven by `metrics.json`, a downturn panel, a forecast chart, and an
  equal-weight portfolio view.
- **Pipeline:** yfinance OHLCV -> parquet cache -> 18 technical features -> return + downturn targets ->
  strict time split + walk-forward CV.

## Data source and honest caveats

- **Source:** daily OHLCV from the `yfinance` library (no API key). Default universe is ~30 liquid
  large-caps in `tickers.txt` (configurable via the `TICKERS` env var or editing the file).
- **Universe survivorship bias:** the ticker list is *current* large-caps, so the universe itself is
  not survivorship-bias-free. This is a property of the chosen list, separate from the methodology.
- **Fundamentals (P/E etc.):** yfinance only exposes a *current snapshot*, not clean point-in-time
  history. To avoid look-ahead/survivorship contamination, fundamentals are **excluded from every model**.
  They are shown in the UI (`/tickers/{sym}/info`) as display-only metadata, explicitly labelled
  "current snapshot, not point-in-time."

## Methodology (the part most stock projects get wrong)

- **Predict returns, not price levels.** Regressing on price gives a fake-high R squared because price is
  autocorrelated. We predict next-day **returns** and report R squared on returns honestly — even when it is
  near zero or negative, which is the realistic result.
- **No look-ahead / no leakage.** All features use only past data (verified by a test that mutates the
  latest bar and asserts earlier feature rows are unchanged). Train is always strictly earlier in time
  than test. There is no random shuffling anywhere.
- **Walk-forward CV, not random k-fold.** We use `TimeSeriesSplit` (expanding window). Random k-fold would
  train on the future to predict the past — invalid for time series — so it is never used. Hyperparameter
  search for the classifiers also uses `TimeSeriesSplit` inside `RandomizedSearchCV`.
- **Honest baselines.** Return models are compared to the naive random-walk (predict 0 return). 30-day
  forecasts are compared to the naive flat ("tomorrow = today") baseline by MAE. We report whether each
  model actually beats its baseline.
- **Downturn definition.** A downturn is "next-5-day return < -2%" (configurable). It is rare, so we report
  precision AND recall AND PR-AUC and the class balance — never precision alone.

## What this honestly supports

<!-- METRICS_START -->

_Generated from `backend/artifacts/metrics.json` (2026-06-10T03:00:03). 73828 rows, 30 tickers, 5-fold walk-forward CV._

### Return prediction (next-day return, walk-forward CV)

| Model | R squared | MAE | Beats naive (MAE)? |
|---|---|---|---|
| linear | -0.0088 | 0.013171 | **no** |
| ridge | -0.0067 | 0.013153 | **no** |
| lasso | -0.0037 | 0.013119 | **no** |
| naive | -0.0030 | 0.013103 | — |

### Downturn classification (next-5d return < -0.02; class balance 21.0% positive)

| Model | Precision | Recall | PR-AUC |
|---|---|---|---|
| xgboost | 0.311 | 0.019 | 0.2524 |
| lightgbm | 0.289 | 0.034 | 0.2424 |
| random_forest | 0.260 | 0.409 | 0.2538 |

_Random-baseline PR-AUC ≈ class balance = 0.210. Best by PR-AUC: **random_forest**._

### 30-day price forecast (MAE vs naive flat baseline)

| Ticker | Naive MAE | ARIMA | SARIMA | Prophet | LSTM |
|---|---|---|---|---|---|
| AAPL | 15.05 | 15.25 | 15.20 | n/a | n/a |
| MSFT | 12.13 | 12.20 | 12.26 | n/a | n/a |
| NVDA | 8.18 | 8.16 (beats) | 8.04 (beats) | n/a | n/a |
| AMZN | 11.44 | 11.43 (beats) | 11.45 | n/a | n/a |
| GOOGL | 10.06 | 10.02 (beats) | 10.03 (beats) | n/a | n/a |

### API handler latency (in-process, NOT network round-trip)

- `/predict/{sym}`: p50 **4.35 ms**, p95 **4.92 ms**
- `/metrics`: p50 **0.86 ms**, p95 **0.92 ms**
- _in-process TestClient (ASGI handler time, excludes network/TCP overhead); 200 calls. A real uvicorn socket round-trip adds ~1-5 ms._

<!-- METRICS_END -->

### What you should NOT claim from these results

- **Do NOT claim it predicts stock prices.** It predicts next-day returns, and only marginally.
- **Do NOT claim it beats the market or generates alpha/profit.** The return models do not beat a naive
  zero-return baseline on test data; forecasts barely differ from a flat random walk.
- **Do NOT claim a high R squared.** Return R squared is ~0 / slightly negative — that is the honest, expected
  result for daily equity returns, not a bug.
- **Do NOT claim the downturn classifier is production-grade.** PR-AUC is only modestly above the class
  base rate; treat it as weak signal, not a reliable alarm.
- **Do NOT claim the latency is full HTTP/network latency.** It is in-process handler time measured with
  TestClient; it excludes TCP/socket round-trip.
- **Do NOT claim the data is survivorship-bias-free or that fundamentals are point-in-time.** Neither is true.

### What you CAN honestly claim

- Built an end-to-end ML platform (data pipeline, feature engineering, multiple model families, REST API,
  TypeScript frontend, tests, Docker) with a **rigorous, leakage-free, walk-forward evaluation harness**.
- Demonstrated honestly that daily equity returns are **near-unpredictable** from technical features, with
  every model benchmarked against the correct naive baseline.
- Built a rare-event downturn classifier reported on precision/recall/PR-AUC against the class base rate.

## How to run

### Local (backend)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt           # core (always works)
# optional heavy models (LSTM/Prophet); skip if install is painful:
# pip install -r requirements-heavy.txt
# LightGBM on macOS may need: brew install libomp

# 1) fetch data + train everything + write metrics.json (run as a module from repo root)
PYTHONPATH=. python -m scripts.run_evaluation
# 2) measure API handler latency into metrics.json
PYTHONPATH=. python -m scripts.measure_latency
# 3) refresh the README metrics table
PYTHONPATH=. python -m scripts.generate_readme_metrics
# 4) serve the API
PYTHONPATH=. uvicorn backend.app.main:app --reload   # http://localhost:8000/docs
```

### Local (frontend)
```bash
cd frontend
npm install
npm run dev        # http://localhost:3000  (expects API at http://localhost:8000)
```

### Tests
```bash
.venv/bin/python -m pytest -m "not live"     # backend (offline)
cd frontend && npx vitest run                # frontend component test
```

### Docker
```bash
docker compose up --build
# backend -> http://localhost:8000 , frontend -> http://localhost:3000
# On first start the backend container generates artifacts if missing (needs network for yfinance).
```

## Tech stack
FastAPI, scikit-learn, XGBoost, LightGBM, statsmodels (ARIMA/SARIMA), optional TensorFlow/Keras (LSTM)
and Prophet, pandas, yfinance. Next.js 14 + TypeScript + Recharts. pytest + Vitest. Docker.
