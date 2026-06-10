import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# data window - frozen on purpose so the training set is reproducible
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
