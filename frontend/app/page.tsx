"use client";

import { useEffect, useState } from "react";
import {
  getTickers,
  getMetrics,
  getHistory,
  getDownturn,
  getForecast,
  Metrics,
} from "@/lib/api";
import ModelComparison from "@/components/ModelComparison";
import TickerSelect from "@/components/TickerSelect";
import PredVsActualChart from "@/components/PredVsActualChart";
import DownturnPanel from "@/components/DownturnPanel";
import ForecastChart from "@/components/ForecastChart";
import PortfolioView from "@/components/PortfolioView";

export default function Home() {
  const [tickers, setTickers] = useState<string[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [ticker, setTicker] = useState<string>("");
  const [history, setHistory] = useState<any>(null);
  const [downturn, setDownturn] = useState<any>(null);
  const [forecast, setForecast] = useState<any>(null);
  const [loadingMain, setLoadingMain] = useState(true);
  const [loadingTicker, setLoadingTicker] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([getTickers(), getMetrics()])
      .then(([t, m]) => {
        setTickers(t);
        setMetrics(m);
        if (t.length > 0) setTicker(t[0]);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoadingMain(false));
  }, []);

  useEffect(() => {
    if (!ticker) return;
    setLoadingTicker(true);
    setHistory(null);
    setDownturn(null);
    setForecast(null);
    Promise.all([getHistory(ticker), getDownturn(ticker), getForecast(ticker)])
      .then(([h, d, f]) => {
        setHistory(h);
        setDownturn(d);
        setForecast(f);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoadingTicker(false));
  }, [ticker]);

  if (loadingMain) {
    return <div style={{ padding: "40px", color: "#eee" }}>Loading...</div>;
  }

  if (error) {
    return (
      <div style={{ padding: "40px", color: "#e55" }}>
        Error: {error}
        <br />
        <small>Make sure the backend is running at http://localhost:8000</small>
      </div>
    );
  }

  const latency = metrics?.handler_latency_ms;

  return (
    <main
      style={{
        padding: "24px",
        fontFamily: "system-ui, sans-serif",
        maxWidth: "1100px",
        margin: "0 auto",
        color: "#eee",
        background: "#111",
        minHeight: "100vh",
      }}
    >
      <h1 style={{ marginBottom: "4px" }}>Portfolio Analytics Platform</h1>
      <p style={{ color: "#888", marginBottom: "24px" }}>
        Quantitative return prediction, downturn risk, and forecast dashboard.
      </p>

      {metrics && (
        <section style={{ marginBottom: "32px" }}>
          <ModelComparison metrics={metrics} />
        </section>
      )}

      <section style={{ marginBottom: "24px" }}>
        <h2>Ticker Analysis</h2>
        <div style={{ marginBottom: "12px" }}>
          <label>Select ticker: </label>
          <TickerSelect tickers={tickers} value={ticker} onChange={setTicker} />
        </div>

        {loadingTicker && <p>Loading ticker data...</p>}

        {!loadingTicker && history && (
          <section style={{ marginBottom: "24px" }}>
            <h3>Predicted vs Actual Return — {ticker}</h3>
            <PredVsActualChart data={history} />
          </section>
        )}

        {!loadingTicker && downturn && downturn.downturn_probability !== undefined && (
          <section style={{ marginBottom: "24px" }}>
            <DownturnPanel data={downturn} />
          </section>
        )}

        {!loadingTicker && forecast && (
          <section style={{ marginBottom: "24px" }}>
            <h3>Forecast — {ticker}</h3>
            <ForecastChart data={forecast} />
          </section>
        )}
      </section>

      <section style={{ marginBottom: "32px" }}>
        <PortfolioView tickers={tickers} />
      </section>

      <footer style={{ borderTop: "1px solid #333", paddingTop: "16px", color: "#666", fontSize: "0.8em" }}>
        {latency ? (
          <p>
            Handler latency — predict p50: {latency.predict_p50_ms.toFixed(1)} ms | p95:{" "}
            {latency.predict_p95_ms.toFixed(1)} ms | metrics p50:{" "}
            {latency.metrics_p50_ms.toFixed(1)} ms | p95: {latency.metrics_p95_ms.toFixed(1)} ms |
            samples: {latency.samples} | method: {latency.method} (in-process, not HTTP)
          </p>
        ) : (
          <p>Latency data not available.</p>
        )}
        <p>NOT investment advice. All predictions are model outputs for educational purposes only.</p>
      </footer>
    </main>
  );
}
