#!/bin/sh
set -e
if [ ! -f backend/artifacts/metrics.json ]; then
  echo "no artifacts found - running evaluation (needs network for yfinance)..."
  python -m scripts.run_evaluation
  python -m scripts.measure_latency
fi
exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
