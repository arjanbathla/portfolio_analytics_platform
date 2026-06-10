import json
import time
import numpy as np
from fastapi.testclient import TestClient
from backend.config import ARTIFACTS_DIR
from backend.app.main import app

def measure(n=200):
    client = TestClient(app)
    out = {}
    for label, call in {
        "predict": lambda: client.get("/predict/AAPL"),
        "metrics": lambda: client.get("/metrics"),
    }.items():
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            resp = call()
            times.append((time.perf_counter() - t0) * 1000)
            assert resp.status_code == 200
        times = np.array(times)
        out[f"{label}_p50_ms"] = float(np.percentile(times, 50))
        out[f"{label}_p95_ms"] = float(np.percentile(times, 95))
    path = ARTIFACTS_DIR / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["api_latency_ms"] = out
    metrics["api_latency_ms"]["samples"] = n
    path.write_text(json.dumps(metrics, indent=2))
    print("latency:", out)
    return out

if __name__ == "__main__":
    measure()
