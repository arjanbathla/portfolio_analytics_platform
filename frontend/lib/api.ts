const BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type Metrics = {
  config: { n_rows: number; n_tickers: number; cv_splits: number;
            downturn_threshold: number; downturn_horizon: number; return_horizon: number };
  regression: Record<string, { r2: number; mae: number; rmse: number }>;
  downturn: { class_balance: number; best_model: string;
              models: Record<string, { precision: number; recall: number;
                                       pr_auc: number; positive_rate: number }> };
  forecast: Record<string, Record<string, { mae: number | null;
                    beats_naive: boolean | null; available?: boolean }>>;
  best_regressor: string;
  handler_latency_ms?: { predict_p50_ms: number; predict_p95_ms: number;
                         metrics_p50_ms: number; metrics_p95_ms: number;
                         samples: number; method: string };
};

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

export const getTickers = () => getJSON<string[]>("/tickers");
export const getMetrics = () => getJSON<Metrics>("/metrics");
export const getPrediction = (s: string) => getJSON<any>(`/predict/${s}`);
export const getHistory = (s: string, n = 120) => getJSON<any>(`/predict/${s}/history?n=${n}`);
export const getForecast = (s: string, model = "arima") => getJSON<any>(`/forecast/${s}?model=${model}`);
export const getDownturn = (s: string) => getJSON<any>(`/downturn/${s}`);
export async function getPortfolio(tickers: string[]) {
  const r = await fetch(`${BASE}/portfolio`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tickers }), cache: "no-store",
  });
  if (!r.ok) throw new Error(`/portfolio -> ${r.status}`);
  return r.json();
}
