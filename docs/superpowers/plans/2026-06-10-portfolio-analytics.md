# Quantitative Portfolio Analytics Platform — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a leakage-free quantitative analytics platform that predicts equity returns and classifies downturns, with an honest, measured evaluation harness surfaced through a FastAPI backend and a Next.js frontend.

**Architecture:** Heavy training runs offline (`scripts/run_evaluation.py`) and writes `artifacts/metrics.json` + serialized models. FastAPI serves cached artifacts with light per-request inference so latency is real. Next.js consumes the API. All model features are price/volume-derived; all evaluation is strictly time-ordered (walk-forward, naive baselines).

**Tech Stack:** Python 3.11, FastAPI, scikit-learn, XGBoost, LightGBM, statsmodels, Prophet, TensorFlow/Keras (lazy), yfinance, pandas, pyarrow, pytest. Next.js 14 (App Router) + TypeScript + Recharts + Vitest. Docker.

**Working dir note:** The project root path has a trailing space (`Stock_portfolio_analytics_platform `). Use relative paths from the repo root; quote any absolute path.

**Honest-outcome expectations (do not "fix" these if they happen):** return R² ≈ 0 or slightly negative; forecasters mostly do not beat naive MAE; downturn signal unknown until measured. These are correct results, not bugs.

---

## Phase 1 — Scaffold + data pipeline

### Task 1.1: Repo scaffold + dependencies

**Files:**
- Create: `requirements.txt`, `requirements-heavy.txt`, `.gitignore`, `pytest.ini`, `backend/__init__.py`, `backend/app/__init__.py`, `backend/pipeline/__init__.py`, `backend/models/__init__.py`, `backend/evaluation/__init__.py`, `backend/tests/__init__.py`, `backend/config.py`, `tickers.txt`

- [ ] **Step 1: Create `.gitignore`**
```
__pycache__/
*.pyc
.venv/
venv/
backend/artifacts/*.parquet
backend/artifacts/*.pkl
backend/artifacts/*.keras
node_modules/
.next/
.DS_Store
```

- [ ] **Step 2: Create `requirements.txt` (core, must always install)**
```
fastapi==0.115.*
uvicorn[standard]==0.32.*
pydantic==2.*
pandas==2.2.*
numpy==1.26.*
pyarrow==17.*
scikit-learn==1.5.*
xgboost==2.1.*
lightgbm==4.5.*
statsmodels==0.14.*
yfinance==0.2.*
joblib==1.4.*
pytest==8.*
httpx==0.27.*
```

- [ ] **Step 3: Create `requirements-heavy.txt` (optional, lazy-imported)**
```
-r requirements.txt
tensorflow==2.17.*
prophet==1.1.*
```

- [ ] **Step 4: Create `tickers.txt`** — ~30 liquid large-caps, one per line:
```
AAPL
MSFT
NVDA
AMZN
GOOGL
META
TSLA
JPM
V
JNJ
WMT
PG
XOM
UNH
HD
MA
BAC
KO
PEP
COST
MRK
CVX
ABBV
ADBE
CRM
NFLX
AMD
INTC
DIS
CSCO
```

- [ ] **Step 5: Create `backend/config.py`**
```python
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# data window
START_DATE = os.getenv("START_DATE", "2015-01-01")
END_DATE = os.getenv("END_DATE", "2024-12-31")

# labels
DOWNTURN_HORIZON = int(os.getenv("DOWNTURN_HORIZON", "5"))      # trading days
DOWNTURN_THRESHOLD = float(os.getenv("DOWNTURN_THRESHOLD", "-0.02"))  # -2%
RETURN_HORIZON = int(os.getenv("RETURN_HORIZON", "1"))          # next-day return

# test split: last TEST_FRACTION of dates are test
TEST_FRACTION = float(os.getenv("TEST_FRACTION", "0.2"))
CV_SPLITS = int(os.getenv("CV_SPLITS", "5"))

def get_tickers() -> list[str]:
    env = os.getenv("TICKERS")
    if env:
        return [t.strip().upper() for t in env.split(",") if t.strip()]
    path = REPO_ROOT / "tickers.txt"
    return [ln.strip().upper() for ln in path.read_text().splitlines() if ln.strip()]
```

- [ ] **Step 6: Create `pytest.ini`**
```ini
[pytest]
testpaths = backend/tests
python_files = test_*.py
addopts = -q
```

- [ ] **Step 7: Create empty `__init__.py` files** listed above.

- [ ] **Step 8: Create + activate venv, install core deps**
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```
Expected: clean install. If `lightgbm` import later fails, run `brew install libomp`.

- [ ] **Step 9: Commit**
```bash
git add -A && git commit -m "chore: scaffold backend, deps, config"
```

### Task 1.2: Data download + cache

**Files:**
- Create: `backend/pipeline/data.py`
- Test: `backend/tests/test_data.py`

- [ ] **Step 1: Write `backend/pipeline/data.py`**
```python
import pandas as pd
import yfinance as yf
from backend.config import ARTIFACTS_DIR, START_DATE, END_DATE

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

def _cache_path(ticker: str) -> str:
    return str(ARTIFACTS_DIR / f"ohlcv_{ticker}.parquet")

def get_ohlcv(ticker: str, start: str = START_DATE, end: str = END_DATE,
              use_cache: bool = True) -> pd.DataFrame:
    path = _cache_path(ticker)
    if use_cache:
        try:
            return pd.read_parquet(path)
        except (FileNotFoundError, OSError):
            pass
    df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                     progress=False)
    if df.empty:
        raise ValueError(f"no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS].copy()
    df.index.name = "Date"
    df.to_parquet(path)
    return df

def load_all(tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            out[t] = get_ohlcv(t)
        except Exception as e:  # keep going if one ticker fails
            print(f"skip {t}: {e}")
    return out
```

- [ ] **Step 2: Write `backend/tests/test_data.py`** (uses a tiny saved fixture to avoid network in CI; live test marked separately)
```python
import pandas as pd
import pytest
from backend.pipeline import data

def test_cache_roundtrip(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100]},
        index=pd.to_datetime(["2020-01-02"]),
    )
    df.index.name = "Date"
    p = tmp_path / "ohlcv_TEST.parquet"
    df.to_parquet(p)
    monkeypatch.setattr(data, "_cache_path", lambda t: str(p))
    out = data.get_ohlcv("TEST", use_cache=True)
    assert list(out.columns) == data.COLUMNS
    assert len(out) == 1

@pytest.mark.live
def test_live_download():
    df = data.get_ohlcv("AAPL", start="2023-01-01", end="2023-02-01", use_cache=False)
    assert not df.empty
    assert set(data.COLUMNS).issubset(df.columns)
```

- [ ] **Step 3: Run tests** `pytest backend/tests/test_data.py -m "not live" -v` → PASS.
- [ ] **Step 4: One-time live fetch** `python -c "from backend.config import get_tickers; from backend.pipeline.data import load_all; load_all(get_tickers())"` → fills parquet cache.
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: yfinance OHLCV download + parquet cache"`

---

## Phase 2 — Features, labels, splits

### Task 2.1: Technical features (correctness-critical — full test code)

**Files:**
- Create: `backend/pipeline/features.py`
- Test: `backend/tests/test_features.py`

- [ ] **Step 1: Write failing test with hand-computed expectations**
```python
import numpy as np
import pandas as pd
from backend.pipeline.features import add_features, FEATURE_COLS

def _toy():
    close = pd.Series([10, 11, 12, 11, 13, 14, 13, 15, 16, 15, 17, 18, 17, 19, 20],
                      dtype=float)
    df = pd.DataFrame({
        "Open": close, "High": close + 1, "Low": close - 1,
        "Close": close, "Volume": np.arange(1, len(close) + 1, dtype=float) * 100,
    }, index=pd.date_range("2020-01-01", periods=len(close), freq="B"))
    return df

def test_sma_matches_manual():
    df = add_features(_toy())
    # SMA5 at row index 4 = mean(10,11,12,11,13)=11.4
    assert abs(df["sma_5"].iloc[4] - 11.4) < 1e-9

def test_return_lag1_matches_manual():
    df = add_features(_toy())
    # ret_lag_1 at row1 = 11/10 - 1 = 0.1
    assert abs(df["ret_lag_1"].iloc[1] - 0.1) < 1e-9

def test_no_lookahead_features_use_only_past():
    # features at row t must not change if future rows are altered
    df = _toy()
    f_full = add_features(df)
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] = 999.0
    f_mod = add_features(df2)
    t = len(df) - 3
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
```

- [ ] **Step 2: Run → FAIL** `pytest backend/tests/test_features.py -v` (module missing).

- [ ] **Step 3: Implement `backend/pipeline/features.py`**
```python
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "sma_5", "sma_10", "sma_20", "sma_50",
    "ema_12", "ema_26",
    "vol_10", "vol_20", "atr_14",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "mom_10",
    "ret_lag_1", "ret_lag_5", "ret_lag_10",
    "vol_z_20",
]

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    ret = close.pct_change()

    for w in (5, 10, 20, 50):
        out[f"sma_{w}"] = close.rolling(w).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    out["vol_10"] = ret.rolling(10).std()
    out["vol_20"] = ret.rolling(20).std()
    out["atr_14"] = _atr(out, 14)

    out["rsi_14"] = _rsi(close, 14)

    macd = out["ema_12"] - out["ema_26"]
    out["macd"] = macd
    out["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["mom_10"] = close - close.shift(10)

    out["ret_lag_1"] = ret
    out["ret_lag_5"] = close.pct_change(5)
    out["ret_lag_10"] = close.pct_change(10)

    vol = out["Volume"]
    out["vol_z_20"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    return out
```

- [ ] **Step 4: Run → PASS** `pytest backend/tests/test_features.py -v`.
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: 18 technical features with no-lookahead test"`

### Task 2.2: Labels (targets)

**Files:**
- Create: `backend/pipeline/labels.py`
- Test: `backend/tests/test_labels.py`

- [ ] **Step 1: Write failing test**
```python
import pandas as pd
from backend.pipeline.labels import add_targets

def test_next_day_return_target():
    close = pd.Series([10, 11, 12], dtype=float,
                      index=pd.date_range("2020-01-01", periods=3, freq="B"))
    df = pd.DataFrame({"Close": close})
    out = add_targets(df, return_horizon=1, downturn_horizon=1, downturn_threshold=-0.02)
    # target_ret row0 = next-day return = 11/10-1 = 0.1
    assert abs(out["target_ret"].iloc[0] - 0.1) < 1e-9
    # last row target is NaN (no future)
    assert pd.isna(out["target_ret"].iloc[-1])

def test_downturn_label_threshold():
    close = pd.Series([100, 97, 99], dtype=float,
                      index=pd.date_range("2020-01-01", periods=3, freq="B"))
    df = pd.DataFrame({"Close": close})
    out = add_targets(df, return_horizon=1, downturn_horizon=1, downturn_threshold=-0.02)
    # row0 fwd 1d return = -0.03 < -0.02 -> downturn 1
    assert out["downturn"].iloc[0] == 1
    # row1 fwd 1d return = +0.0206 -> 0
    assert out["downturn"].iloc[1] == 0
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/pipeline/labels.py`**
```python
import pandas as pd

def add_targets(df: pd.DataFrame, return_horizon: int, downturn_horizon: int,
                downturn_threshold: float) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["target_ret"] = close.shift(-return_horizon) / close - 1.0
    fwd = close.shift(-downturn_horizon) / close - 1.0
    out["fwd_ret"] = fwd
    out["downturn"] = (fwd < downturn_threshold).astype("int")
    # rows without a full forward window must be NaN, not 0
    out.loc[fwd.isna(), "downturn"] = pd.NA
    return out
```

- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: return + downturn targets"`

### Task 2.3: Time-based split + walk-forward CV

**Files:**
- Create: `backend/pipeline/splits.py`
- Test: `backend/tests/test_splits.py`

- [ ] **Step 1: Write failing test (leakage guards)**
```python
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
        assert tr.max() < te.min()  # every fold: train strictly before test
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/pipeline/splits.py`**
```python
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
```

- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: time split + walk-forward CV with leakage tests"`

### Task 2.4: Dataset builder (assembles features+labels across tickers)

**Files:**
- Create: `backend/pipeline/dataset.py`
- Test: `backend/tests/test_dataset.py`

- [ ] **Step 1: Write `backend/pipeline/dataset.py`**
```python
import pandas as pd
from backend.config import (get_tickers, RETURN_HORIZON, DOWNTURN_HORIZON,
                            DOWNTURN_THRESHOLD)
from backend.pipeline.data import get_ohlcv
from backend.pipeline.features import add_features, FEATURE_COLS
from backend.pipeline.labels import add_targets

def build_ticker(ticker: str) -> pd.DataFrame:
    df = get_ohlcv(ticker)
    df = add_features(df)
    df = add_targets(df, RETURN_HORIZON, DOWNTURN_HORIZON, DOWNTURN_THRESHOLD)
    df["ticker"] = ticker
    return df.dropna(subset=FEATURE_COLS + ["target_ret", "downturn"])

def build_panel(tickers: list[str] | None = None) -> pd.DataFrame:
    tickers = tickers or get_tickers()
    frames = []
    for t in tickers:
        try:
            frames.append(build_ticker(t))
        except Exception as e:
            print(f"skip {t}: {e}")
    panel = pd.concat(frames).sort_index()
    return panel
```

- [ ] **Step 2: Write `backend/tests/test_dataset.py`** — patch `get_ohlcv` to return a toy 80-row frame, assert: no NaNs in FEATURE_COLS, `downturn` ∈ {0,1}, `ticker` column present.
```python
import numpy as np, pandas as pd
from backend.pipeline import dataset
from backend.pipeline.features import FEATURE_COLS

def _toy_ohlcv(*a, **k):
    n = 120
    close = pd.Series(100 + np.cumsum(np.random.RandomState(0).randn(n)), dtype=float)
    return pd.DataFrame({"Open": close, "High": close+1, "Low": close-1,
                         "Close": close, "Volume": np.arange(1, n+1, dtype=float)},
                        index=pd.date_range("2020-01-01", periods=n, freq="B"))

def test_build_ticker_clean(monkeypatch):
    monkeypatch.setattr(dataset, "get_ohlcv", _toy_ohlcv)
    out = dataset.build_ticker("X")
    assert not out[FEATURE_COLS].isna().any().any()
    assert set(out["downturn"].unique()).issubset({0, 1})
    assert (out["ticker"] == "X").all()
```

- [ ] **Step 3: Run → PASS.**
- [ ] **Step 4: Commit** `git add -A && git commit -m "feat: dataset builder (features+labels panel)"`

---

## Phase 3 — Return regression + baselines + metrics

### Task 3.1: Metrics module

**Files:**
- Create: `backend/evaluation/metrics.py`
- Test: `backend/tests/test_metrics.py`

- [ ] **Step 1: Write failing test**
```python
import numpy as np
from backend.evaluation.metrics import regression_report, classification_report_pr, mae

def test_mae_basic():
    assert abs(mae(np.array([1.0, 2.0]), np.array([1.5, 2.5])) - 0.5) < 1e-9

def test_regression_report_keys():
    y = np.array([0.01, -0.02, 0.0, 0.03])
    p = np.zeros_like(y)
    r = regression_report(y, p)
    assert {"r2", "mae", "rmse"}.issubset(r)

def test_classification_report_pr_keys():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    r = classification_report_pr(y, proba, threshold=0.5)
    assert {"precision", "recall", "pr_auc", "positive_rate"}.issubset(r)
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/evaluation/metrics.py`**
```python
import numpy as np
from sklearn.metrics import (r2_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support,
                             average_precision_score, precision_recall_curve)

def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))

def regression_report(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

def classification_report_pr(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_proba)
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "positive_rate": float(np.mean(y_true)),
        "pr_curve": {"precision": prec_curve.tolist(), "recall": rec_curve.tolist()},
    }
```

- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: evaluation metrics (R2, MAE, PR-AUC)"`

### Task 3.2: Naive baselines

**Files:**
- Create: `backend/models/baselines.py`
- Test: `backend/tests/test_baselines.py`

- [ ] **Step 1: Implement `backend/models/baselines.py`**
```python
import numpy as np

def naive_return_pred(n: int) -> np.ndarray:
    # random walk: best guess of next return is 0
    return np.zeros(n)

def naive_price_forecast(last_value: float, horizon: int) -> np.ndarray:
    # tomorrow = today, flat
    return np.full(horizon, last_value, dtype=float)
```

- [ ] **Step 2: Write `backend/tests/test_baselines.py`**
```python
import numpy as np
from backend.models.baselines import naive_return_pred, naive_price_forecast

def test_naive_return_zero():
    assert np.all(naive_return_pred(5) == 0)

def test_naive_price_flat():
    out = naive_price_forecast(123.0, 3)
    assert out.tolist() == [123.0, 123.0, 123.0]
```

- [ ] **Step 3: Run → PASS. Commit** `git add -A && git commit -m "feat: naive random-walk baselines"`

### Task 3.3: Model base interface

**Files:**
- Create: `backend/models/base.py`
- Test: covered via concrete models.

- [ ] **Step 1: Implement `backend/models/base.py`**
```python
from abc import ABC, abstractmethod
import numpy as np

class Model(ABC):
    name: str

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Model": ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...
```

- [ ] **Step 2: Commit** `git add -A && git commit -m "feat: common Model interface"`

### Task 3.4: Return regression models + walk-forward evaluation

**Files:**
- Create: `backend/models/regression.py`
- Test: `backend/tests/test_regression.py`

- [ ] **Step 1: Write failing test (interface + beats-naive comparison shape)**
```python
import numpy as np
from backend.models.regression import make_regressors, evaluate_regressors

def test_make_regressors_have_names():
    regs = make_regressors()
    names = {r.name for r in regs}
    assert {"linear", "ridge", "lasso"}.issubset(names)

def test_evaluate_returns_metrics_and_naive(monkeypatch):
    rng = np.random.RandomState(0)
    X = rng.randn(200, 5)
    y = rng.randn(200) * 0.01  # near-random returns
    report = evaluate_regressors(X, y, n_splits=3)
    assert "naive" in report
    for k in ("linear", "ridge", "lasso", "naive"):
        assert "r2" in report[k] and "mae" in report[k]
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/models/regression.py`** — wraps sklearn estimators in `Model`, evaluates via expanding walk-forward, compares to naive (zeros).
```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from backend.models.base import Model
from backend.models.baselines import naive_return_pred
from backend.evaluation.metrics import regression_report
from backend.pipeline.splits import walk_forward_splits

class SklearnRegressor(Model):
    def __init__(self, name, estimator):
        self.name = name
        self.pipe = make_pipeline(StandardScaler(), estimator)
    def fit(self, X, y):
        self.pipe.fit(X, y); return self
    def predict(self, X):
        return self.pipe.predict(X)

def make_regressors():
    return [
        SklearnRegressor("linear", LinearRegression()),
        SklearnRegressor("ridge", Ridge(alpha=1.0)),
        SklearnRegressor("lasso", Lasso(alpha=1e-4, max_iter=10000)),
    ]

def evaluate_regressors(X, y, n_splits=5):
    report = {m.name: {"r2": [], "mae": [], "rmse": []} for m in make_regressors()}
    naive_acc = {"r2": [], "mae": [], "rmse": []}
    for tr, te in walk_forward_splits(len(X), n_splits):
        for m in make_regressors():
            m.fit(X[tr], y[tr])
            rep = regression_report(y[te], m.predict(X[te]))
            for k in rep: report[m.name][k].append(rep[k])
        nrep = regression_report(y[te], naive_return_pred(len(te)))
        for k in nrep: naive_acc[k].append(nrep[k])
    agg = {name: {k: float(np.mean(v)) for k, v in d.items()} for name, d in report.items()}
    agg["naive"] = {k: float(np.mean(v)) for k, v in naive_acc.items()}
    return agg
```

- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: return regressors + walk-forward eval vs naive"`

---

## Phase 4 — Downturn classifier + time-series-aware tuning

### Task 4.1: Classifiers + tuning

**Files:**
- Create: `backend/models/classifier.py`
- Test: `backend/tests/test_classifier.py`

- [ ] **Step 1: Write failing test**
```python
import numpy as np
from backend.models.classifier import make_classifiers, evaluate_classifiers

def test_classifier_names():
    names = {c[0] for c in make_classifiers()}
    assert {"xgboost", "lightgbm", "random_forest"}.issubset(names)

def test_evaluate_classifiers_reports_pr(monkeypatch):
    rng = np.random.RandomState(0)
    X = rng.randn(400, 6)
    y = (rng.rand(400) < 0.15).astype(int)  # ~15% positive (rare)
    rep = evaluate_classifiers(X, y, n_splits=3)
    for name in ("xgboost", "lightgbm", "random_forest"):
        assert {"precision", "recall", "pr_auc", "positive_rate"}.issubset(rep[name])
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/models/classifier.py`** — time-series-aware tuning uses `TimeSeriesSplit` inside `RandomizedSearchCV` (small grid, `scoring="average_precision"`). Walk-forward outer evaluation collects PR metrics.
```python
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from backend.evaluation.metrics import classification_report_pr
from backend.pipeline.splits import walk_forward_splits

def make_classifiers():
    return [
        ("xgboost", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, eval_metric="logloss",
                                  tree_method="hist", n_jobs=2)),
        ("lightgbm", LGBMClassifier(n_estimators=300, num_leaves=31,
                                    learning_rate=0.05, subsample=0.8, n_jobs=2,
                                    verbose=-1)),
        ("random_forest", RandomForestClassifier(n_estimators=300, max_depth=8,
                                                 class_weight="balanced", n_jobs=2)),
    ]

def tune(name, estimator, X, y, n_splits=3):
    grids = {
        "xgboost": {"max_depth": [3, 4, 6], "learning_rate": [0.03, 0.05, 0.1]},
        "lightgbm": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.05, 0.1]},
        "random_forest": {"max_depth": [6, 8, 12], "n_estimators": [200, 400]},
    }
    search = RandomizedSearchCV(
        estimator, grids[name], n_iter=4, scoring="average_precision",
        cv=TimeSeriesSplit(n_splits=n_splits), random_state=0, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_

def evaluate_classifiers(X, y, n_splits=5):
    out = {}
    for name, est in make_classifiers():
        precs, recs, aucs, rates = [], [], [], []
        for tr, te in walk_forward_splits(len(X), n_splits):
            est.fit(X[tr], y[tr])
            proba = est.predict_proba(X[te])[:, 1]
            rep = classification_report_pr(y[te], proba, threshold=0.5)
            precs.append(rep["precision"]); recs.append(rep["recall"])
            aucs.append(rep["pr_auc"]); rates.append(rep["positive_rate"])
        out[name] = {"precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
                     "pr_auc": float(np.mean(aucs)), "positive_rate": float(np.mean(rates))}
    return out
```

- [ ] **Step 4: Run → PASS** (allow a minute; lightgbm needs libomp).
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: downturn classifiers + TS-aware tuning + PR metrics"`

---

## Phase 5 — Forecasting (ARIMA/SARIMA/Prophet/LSTM) vs naive

### Task 5.1: Forecasters with lazy heavy imports

**Files:**
- Create: `backend/models/forecast.py`
- Test: `backend/tests/test_forecast.py`

- [ ] **Step 1: Write failing test (ARIMA always available; TF/Prophet skipped if missing)**
```python
import numpy as np, pytest
from backend.models.forecast import forecast_arima, evaluate_forecasts

def _series(n=200):
    rng = np.random.RandomState(0)
    return np.cumsum(rng.randn(n)) + 100

def test_arima_forecast_length():
    s = _series()
    fc = forecast_arima(s[:-30], horizon=30)
    assert len(fc) == 30

def test_evaluate_forecasts_includes_naive():
    s = _series()
    rep = evaluate_forecasts(s, horizon=30)
    assert "naive" in rep and "mae" in rep["naive"]
    for m in rep:
        assert "beats_naive" in rep[m]
```

- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement `backend/models/forecast.py`** — ARIMA/SARIMA via statsmodels (always), Prophet + LSTM lazy-imported in try/except; `evaluate_forecasts` holds out last `horizon` points, computes MAE for each available model and the naive flat forecast, sets `beats_naive`.
```python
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
        try:
            pred = fn()
        except Exception as e:
            print(f"{name} failed: {e}"); pred = None
        if pred is None:
            out[name] = {"mae": None, "beats_naive": None, "available": False}
            continue
        m = mae(test, pred)
        out[name] = {"mae": float(m), "beats_naive": bool(m < naive_mae), "available": True}
    return out
```

- [ ] **Step 4: Run → PASS** (`pytest backend/tests/test_forecast.py -v`; Prophet/LSTM return None if not installed — test only requires ARIMA + naive).
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: forecasters vs naive baseline (lazy TF/Prophet)"`

---

## Phase 6 — Offline evaluation runner + FastAPI backend

### Task 6.1: Evaluation runner → metrics.json + serialized models

**Files:**
- Create: `scripts/run_evaluation.py`
- Test: `backend/tests/test_run_evaluation_smoke.py` (monkeypatched tiny panel)

- [ ] **Step 1: Implement `scripts/run_evaluation.py`** — builds panel, runs regression + classifier evaluations on the global feature matrix, picks best classifier by PR-AUC, fits it on full train, serializes with joblib, runs forecasts per ticker (or a subset), writes `backend/artifacts/metrics.json` with: regression (per model + naive), downturn (per model + class balance), forecast (per ticker per model vs naive), and `generated_at`. Also serialize best regressor + scaler.
```python
import json, time
import numpy as np
import joblib
from backend.config import (ARTIFACTS_DIR, get_tickers, CV_SPLITS, TEST_FRACTION,
                            DOWNTURN_THRESHOLD, DOWNTURN_HORIZON, RETURN_HORIZON)
from backend.pipeline.dataset import build_panel
from backend.pipeline.features import FEATURE_COLS
from backend.pipeline.data import get_ohlcv
from backend.models.regression import evaluate_regressors, make_regressors
from backend.models.classifier import evaluate_classifiers, make_classifiers
from backend.models.forecast import evaluate_forecasts

def main(tickers=None, forecast_tickers=None):
    tickers = tickers or get_tickers()
    panel = build_panel(tickers)
    X = panel[FEATURE_COLS].to_numpy()
    y_ret = panel["target_ret"].to_numpy()
    y_dn = panel["downturn"].astype(int).to_numpy()

    reg = evaluate_regressors(X, y_ret, n_splits=CV_SPLITS)
    clf = evaluate_classifiers(X, y_dn, n_splits=CV_SPLITS)

    # fit + serialize best regressor (lowest mae excluding naive) on time-split train
    best_reg_name = min((k for k in reg if k != "naive"), key=lambda k: reg[k]["mae"])
    best_reg = next(m for m in make_regressors() if m.name == best_reg_name)
    n_test = int(len(X) * TEST_FRACTION)
    best_reg.fit(X[:-n_test], y_ret[:-n_test])
    joblib.dump({"model": best_reg, "features": FEATURE_COLS, "name": best_reg_name},
                ARTIFACTS_DIR / "regressor.pkl")

    forecast_tickers = forecast_tickers or tickers[:5]
    forecasts = {}
    for t in forecast_tickers:
        try:
            close = get_ohlcv(t)["Close"].to_numpy()
            forecasts[t] = evaluate_forecasts(close, horizon=30)
        except Exception as e:
            print(f"forecast skip {t}: {e}")

    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {"return_horizon": RETURN_HORIZON, "downturn_horizon": DOWNTURN_HORIZON,
                   "downturn_threshold": DOWNTURN_THRESHOLD, "cv_splits": CV_SPLITS,
                   "n_rows": int(len(panel)), "n_tickers": len(set(panel["ticker"]))},
        "regression": reg,
        "downturn": {"class_balance": float(np.mean(y_dn)), "models": clf},
        "forecast": forecasts,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("wrote metrics.json")
    return metrics

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write smoke test** — monkeypatch `build_panel` + `get_ohlcv` to tiny data, run `main(["X"], ["X"])`, assert `metrics.json` exists and has `regression`, `downturn`, `forecast` keys.
- [ ] **Step 3: Run smoke test → PASS.**
- [ ] **Step 4: Real run** `python scripts/run_evaluation.py` → writes real metrics (this is the source of all README numbers).
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat: offline evaluation runner -> metrics.json"`

### Task 6.2: FastAPI app + latency middleware

**Files:**
- Create: `backend/app/main.py`, `backend/app/schemas.py`, `backend/app/services.py`, `backend/app/routers/{tickers,predict,forecast,downturn,portfolio,metrics}.py`
- Test: `backend/tests/test_api.py`

- [ ] **Step 1: Implement `schemas.py`** — pydantic models for prediction, forecast point, downturn, portfolio, metrics responses.
- [ ] **Step 2: Implement `services.py`** — loads `regressor.pkl` + `metrics.json` once at import; `predict_return(ticker)` builds latest feature row via dataset functions and runs the cached regressor; `get_metrics()` returns parsed metrics; helper for portfolio aggregation (equal weight, predicted return per ticker, simple mean + count of bullish).
- [ ] **Step 3: Implement `main.py`** with latency middleware:
```python
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from backend.app.routers import tickers, predict, forecast, downturn, portfolio, metrics

app = FastAPI(title="Portfolio Analytics API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter()-start)*1000:.2f}"
    return response

@app.get("/health")
def health():
    return {"status": "ok"}

for r in (tickers, predict, forecast, downturn, portfolio, metrics):
    app.include_router(r.router)
```
- [ ] **Step 4: Implement routers** — `/tickers`, `/tickers/{sym}/info` (yfinance `.info` snapshot, caveat field), `/predict/{sym}`, `/forecast/{sym}?model=arima`, `/downturn/{sym}`, `/portfolio` (POST list of tickers), `/metrics`.
- [ ] **Step 5: Write `backend/tests/test_api.py`** using `TestClient`:
```python
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_and_latency_header():
    r = client.get("/health")
    assert r.status_code == 200
    assert "X-Process-Time-ms" in r.headers

def test_metrics_endpoint():
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert "regression" in body and "downturn" in body
```
- [ ] **Step 6: Run** `pytest backend/tests/test_api.py -v` → PASS (requires metrics.json from 6.1).
- [ ] **Step 7: Manual run** `uvicorn backend.app.main:app --reload` → check `/docs`.
- [ ] **Step 8: Commit** `git add -A && git commit -m "feat: FastAPI endpoints + latency middleware"`

### Task 6.3: Latency measurement script

**Files:** Create `scripts/measure_latency.py`

- [ ] **Step 1: Implement** — spin `TestClient` (or httpx against running server), call `/predict/AAPL` and `/metrics` N=200 times, record `X-Process-Time-ms`, compute p50/p95, write into `metrics.json` under `api_latency_ms: {predict_p50, predict_p95, metrics_p50, metrics_p95}`.
- [ ] **Step 2: Run** `python scripts/measure_latency.py`.
- [ ] **Step 3: Commit** `git add -A && git commit -m "feat: measured API latency p50/p95"`

---

## Phase 7 — Next.js 14 frontend

### Task 7.1: Frontend scaffold + API client

**Files:** Create `frontend/` via `npx create-next-app@14 frontend --ts --app --no-tailwind --eslint` (then trim). Create `frontend/lib/api.ts`.

- [ ] **Step 1: Scaffold** the app; set `NEXT_PUBLIC_API_URL=http://localhost:8000`.
- [ ] **Step 2: `lib/api.ts`** — typed fetch helpers for `/tickers`, `/predict/{sym}`, `/forecast/{sym}`, `/downturn/{sym}`, `/portfolio`, `/metrics`.
- [ ] **Step 3: Commit** `git add -A && git commit -m "feat: next.js scaffold + typed API client"`

### Task 7.2: Pages & components

**Files:** Create `frontend/app/page.tsx` (dashboard), `frontend/components/{TickerSelect,PredVsActualChart,ModelComparison,DownturnPanel,PortfolioView}.tsx`.

- [ ] **Step 1: TickerSelect** — dropdown from `/tickers`.
- [ ] **Step 2: PredVsActualChart** — Recharts line of recent actual returns vs predicted (from `/predict` history endpoint or last-N).
- [ ] **Step 3: ModelComparison** — table driven by `/metrics` (regression R²/MAE vs naive; forecast MAE vs naive with beats? badge; downturn precision/recall/PR-AUC + class balance).
- [ ] **Step 4: DownturnPanel** — current downturn probability + PR-curve mini chart.
- [ ] **Step 5: PortfolioView** — multi-select tickers, POST `/portfolio`, show equal-weight aggregate predicted return + bullish count, with a "not investment advice" caveat.
- [ ] **Step 6: Commit** `git add -A && git commit -m "feat: dashboard, charts, model comparison, portfolio view"`

### Task 7.3: Frontend tests

**Files:** Create `frontend/vitest.config.ts`, `frontend/components/__tests__/ModelComparison.test.tsx`.

- [ ] **Step 1: Configure Vitest + React Testing Library + jsdom.**
- [ ] **Step 2: Test** ModelComparison renders R²/PR-AUC values from a mock metrics object and shows the beats-naive badge correctly.
- [ ] **Step 3: Run** `npx vitest run` → PASS.
- [ ] **Step 4: Commit** `git add -A && git commit -m "test: ModelComparison component"`

---

## Phase 8 — Packaging + honest README

### Task 8.1: Dockerfile + compose

**Files:** Create `Dockerfile` (backend), `frontend/Dockerfile`, `docker-compose.yml`.

- [ ] **Step 1: Backend Dockerfile** — python:3.11-slim, install `libgomp1` (for lightgbm), `pip install -r requirements.txt`, copy backend + artifacts, `CMD uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`.
- [ ] **Step 2: Frontend Dockerfile** — node:20-alpine multi-stage build, `next build`, `next start`.
- [ ] **Step 3: docker-compose.yml** — backend (8000) + frontend (3000), frontend depends_on backend.
- [ ] **Step 4: Build** `docker compose build` → success.
- [ ] **Step 5: Commit** `git add -A && git commit -m "chore: docker + compose"`

### Task 8.2: README metrics generator + honest README

**Files:** Create `scripts/generate_readme_metrics.py`, `README.md`.

- [ ] **Step 1: Implement `generate_readme_metrics.py`** — read `metrics.json`, emit a markdown block for the **"What this honestly supports"** table (return R² per model + naive; downturn precision/recall/PR-AUC + class balance; forecast MAE vs naive + beats? per model; API p50/p95) between marker comments in README.
- [ ] **Step 2: Write `README.md`** — sections: overview, architecture diagram, data source + survivorship caveat, fundamentals caveat, methodology (returns-not-price, time split, walk-forward, naive baselines, why not random k-fold), how to run (venv, run_evaluation, uvicorn, frontend, docker), the auto-generated metrics table (between markers), and a hardcoded **"Do NOT claim"** list.
- [ ] **Step 3: Run generator** `python scripts/generate_readme_metrics.py` → fills table from real metrics.
- [ ] **Step 4: Full test sweep** `pytest -m "not live"` → all PASS.
- [ ] **Step 5: Commit** `git add -A && git commit -m "docs: honest README + generated metrics table"`

---

## Self-review notes

- **Spec coverage:** data+cache (1.2), 18 features ≥15 (2.1), labels (2.2), time split + walk-forward (2.3), regression vs naive (3.4), classifiers + TS-aware tuning + PR-AUC (4.1), ARIMA/SARIMA/Prophet/LSTM vs naive (5.1), offline runner (6.1), FastAPI + latency (6.2/6.3), frontend (7.x), Docker (8.1), honest README + Do-NOT-claim (8.2), fundamentals display-only caveat (router in 6.2, README in 8.2). All spec sections mapped.
- **Type consistency:** `FEATURE_COLS` used consistently across features/dataset/runner/services; `evaluate_*` return dicts keyed by model name with `naive`; `metrics.json` schema consumed identically by API `/metrics`, latency script, README generator.
- **Naive present everywhere:** regression (`naive` key), forecast (`naive` + `beats_naive`). Downturn baseline is class balance / positive_rate (reported), since a random-walk price baseline doesn't map to classification.
```
