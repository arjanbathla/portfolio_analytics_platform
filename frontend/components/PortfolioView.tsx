"use client";

import { useState } from "react";
import { getPortfolio } from "@/lib/api";

type Holding = {
  ticker: string;
  predicted_return: number;
  downturn_probability: number;
};

type PortfolioResult = {
  holdings: Holding[];
  n: number;
  weight_each: number;
  equal_weight_predicted_return: number;
  bullish_count: number;
  caveat: string;
};

export default function PortfolioView({ tickers }: { tickers: string[] }) {
  const [selected, setSelected] = useState<string[]>([]);
  const [result, setResult] = useState<PortfolioResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function toggle(t: string) {
    setSelected((prev) =>
      prev.includes(t) ? prev.filter((x) => x !== t) : [...prev, t]
    );
  }

  async function analyze() {
    if (selected.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const data = await getPortfolio(selected);
      setResult(data);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <h2>Portfolio Analyzer</h2>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", marginBottom: "12px" }}>
        {tickers.map((t) => (
          <label key={t} style={{ cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={selected.includes(t)}
              onChange={() => toggle(t)}
            />{" "}
            {t}
          </label>
        ))}
      </div>
      <button onClick={analyze} disabled={loading || selected.length === 0}>
        {loading ? "Loading..." : "Analyze Portfolio"}
      </button>

      {error && <p style={{ color: "#e55" }}>Error: {error}</p>}

      {result && (
        <div style={{ marginTop: "16px" }}>
          <p>
            Equal-weight predicted return:{" "}
            <strong>{(result.equal_weight_predicted_return * 100).toFixed(3)}%</strong>
          </p>
          <p>
            Bullish: {result.bullish_count}/{result.n} | Weight each:{" "}
            {(result.weight_each * 100).toFixed(1)}%
          </p>
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Predicted Return</th>
                <th>Downturn Prob</th>
              </tr>
            </thead>
            <tbody>
              {result.holdings.map((h) => (
                <tr key={h.ticker}>
                  <td>{h.ticker}</td>
                  <td>{(h.predicted_return * 100).toFixed(3)}%</td>
                  <td>{(h.downturn_probability * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p style={{ fontSize: "0.8em", color: "#aaa", marginTop: "8px" }}>{result.caveat}</p>
        </div>
      )}
    </div>
  );
}
