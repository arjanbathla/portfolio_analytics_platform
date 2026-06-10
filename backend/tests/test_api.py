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

def test_tickers_endpoint():
    r = client.get("/tickers")
    assert r.status_code == 200
    assert "AAPL" in r.json()

def test_predict_endpoint():
    r = client.get("/predict/AAPL")
    assert r.status_code == 200
    assert "predicted_return" in r.json()

def test_downturn_endpoint():
    r = client.get("/downturn/AAPL")
    assert r.status_code == 200
    assert 0.0 <= r.json()["downturn_probability"] <= 1.0

def test_portfolio_endpoint():
    r = client.post("/portfolio", json={"tickers": ["AAPL", "MSFT"]})
    assert r.status_code == 200
    assert r.json()["n"] == 2

def test_unknown_ticker_404_with_latency_header():
    r = client.get("/predict/NOTREAL")
    assert r.status_code == 404
    assert "X-Process-Time-ms" in r.headers  # header on non-200 too
