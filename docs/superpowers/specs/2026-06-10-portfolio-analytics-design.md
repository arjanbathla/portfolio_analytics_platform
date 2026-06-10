# Quantitative Portfolio Analytics Platform — Design Spec

**Date:** 2026-06-10
**Status:** Approved (design), pending implementation plan
**Author:** Arjan Bathla (with Claude Code)

## 1. Purpose & framing

A CV-credible quantitative analytics platform that predicts equity **returns** (not
price levels) and classifies short-term **downturns**, with an evaluation harness
designed to be honest rather than impressive. The headline deliverable is a README
section, **"What this honestly supports"**, generated from real measured metrics.

The defensible CV claim is: *"Built a leakage-free, walk-forward evaluation harness
that honestly quantifies how (un)predictable daily equity returns are, plus a downturn
classifier reported on precision/recall/PR-AUC against real baselines."* It is **not**
"predicts stock prices" or "beats the market".

## 2. Locked decisions

| Decision | Choice | Rationale |
|---|---|---|
| Ticker universe | ~30 curated liquid large-caps, fully configurable (file/env), default fast | Keeps full pipeline + model sweep to minutes on a laptop; can point at S&P 500 for a demo run |
| Fundamentals | Excluded from all models; current snapshot shown in UI only, labelled "snapshot as of \<date\>, not point-in-time" | yfinance gives no clean point-in-time fundamentals; including them = leakage/survivorship contamination |
| Heavy models (TF/LSTM, Prophet) | Built as specified, but lazy-imported | Core platform runs even if TF/Prophet fail to install; forecast endpoint degrades gracefully |
| Workflow | Design → spec → phased build with real metrics per phase | User wants to see honest numbers at each step |

## 3. Architecture

Monorepo: Python FastAPI backend + Next.js 14/TS frontend. Heavy training is **offline**
(`scripts/run_evaluation.py`) and writes `artifacts/metrics.json` + serialized models.
API endpoints serve cached artifacts + do light inference, so measured latency is real.

```
backend/
  app/main.py            FastAPI app + latency middleware (X-Process-Time-ms)
  app/routers/           /tickers /features /predict /forecast /downturn /portfolio
  app/schemas.py         pydantic models
  pipeline/data.py       yfinance OHLCV + parquet cache
  pipeline/features.py   16 technical features (pure, unit-tested)
  pipeline/labels.py     next-day return target + downturn label
  pipeline/splits.py     time-based split + walk-forward CV generator
  models/base.py         common Model interface (fit/predict/evaluate)
  models/regression.py   linear/ridge/lasso return prediction
  models/classifier.py   XGB / LightGBM / RandomForest downturn
  models/forecast.py     ARIMA/SARIMA, Prophet, LSTM (lazy imports)
  models/baselines.py    random-walk naive baselines
  evaluation/metrics.py  R², MAE-vs-naive, precision/recall/PR-AUC
  artifacts/             cached data, models, metrics.json
  tests/
frontend/                Next.js 14 App Router + TS + Recharts
scripts/run_evaluation.py  offline trainer -> metrics.json
scripts/measure_latency.py p50/p95 over N calls
scripts/generate_readme_metrics.py  metrics.json -> README table
Dockerfile, docker-compose.yml, requirements.txt, README.md
```

## 4. Data & features

- `data.py`: yfinance daily OHLCV for the configurable list; parquet cache to avoid
  re-hitting yfinance. Documented caveat: current constituents = **survivorship bias in
  the universe** (distinct from the fundamentals issue).
- Fundamentals: `/tickers/{sym}/info` serves current snapshot (P/E, market cap) for UI
  display only, clearly labelled. Never a model feature.
- `features.py` — 16 features, all computed from past price/volume only, each row `t`
  using only data through `t` (shifted to prevent look-ahead):
  - SMA(5,10,20,50), EMA(12,26)
  - rolling volatility std(10,20), ATR(14)
  - RSI(14)
  - MACD line, signal, histogram
  - momentum(10)
  - returns at lags 1, 5, 10
  - volume z-score(20)

## 5. Methodology (non-negotiable)

- **Targets are returns, not price levels.** Regression predicts next-day return; R² on
  returns reported honestly (expected ~0 or slightly negative).
- **Strict time-based split**: train = earlier dates, test = later. No shuffling anywhere.
- **Walk-forward CV** (`sklearn.TimeSeriesSplit`, expanding window) for all tuning. README
  explains why random k-fold leaks future→past for time series.
- **Baselines**: random-walk naive (return forecast = 0; price forecast = last value).
  Every model reported as beats / does-not-beat naive.
- **30-day forecasts** (ARIMA/SARIMA/Prophet/LSTM): MAE vs naive baseline, reported
  straight.
- **Downturn classifier**: downturn = next-5-day return < −2% (threshold configurable).
  Report class balance; lead with precision AND recall AND PR-AUC. PR-curve data exposed
  to frontend.
- **Hyperparameter tuning**: time-series-aware search (TimeSeriesSplit inside the search),
  not plain GridSearchCV with random folds.

## 6. API & frontend

- FastAPI middleware stamps `X-Process-Time-ms`; `measure_latency.py` computes p50/p95
  across N calls and feeds the metrics table.
- Endpoints: `/tickers`, `/tickers/{sym}/info`, `/features/{sym}`, `/predict/{sym}`
  (return prediction), `/forecast/{sym}` (30-day, model-selectable), `/downturn/{sym}`,
  `/portfolio` (equal-weight aggregate).
- Next.js 14 (App Router, TS): ticker selector, predictions-vs-actuals chart, model
  comparison table (driven by metrics.json), downturn/PR view, equal-weight portfolio
  view. Charts via Recharts.

## 7. Testing

pytest: feature-calc correctness (hand-computed expected values), no-leakage assertions
on splits, label correctness, model-interface contract, API endpoint tests (FastAPI
TestClient). Frontend: a couple of Vitest + React Testing Library component tests if they
pay for themselves.

## 8. Honest README deliverable

`generate_readme_metrics.py` turns `artifacts/metrics.json` into the **"What this
honestly supports"** table:
- return R² (per model, on returns)
- downturn precision / recall / PR-AUC + class balance
- forecast MAE vs naive baseline (+ beats? yes/no) per model
- API latency p50/p95

Plus a hardcoded **"Do NOT claim"** list, e.g.: don't claim it predicts price; don't
claim it beats the market; don't claim alpha/profitability; don't claim the universe is
survivorship-bias-free; don't claim fundamentals are point-in-time.

## 9. Expected honest outcomes (stated up front)

- Return R² ~0 or slightly negative — the correct, defensible result for daily returns.
- Forecasters mostly **will not** beat the naive baseline on MAE — expected.
- Downturn classifier signal is unknown until `metrics.json` exists; no claim either way
  until measured.

## 10. Constraints

Runs on a laptop, CPU-only, no GPU, no paid cloud, no API keys. LightGBM needs `libomp`
(`brew install libomp`). TF + Prophet are lazy-imported so their absence doesn't break the
core platform.

## 11. Build phases

1. Project scaffold + requirements + data pipeline (yfinance + cache)
2. Feature engineering + labels + splits (+ tests)
3. Return regression + baselines + metrics (+ tests)
4. Downturn classifier + time-series-aware tuning (+ tests)
5. Forecasting (ARIMA/SARIMA/Prophet/LSTM) vs naive (+ tests)
6. FastAPI backend + latency measurement (+ endpoint tests)
7. Next.js frontend
8. Dockerfile + README with generated honest-metrics table
