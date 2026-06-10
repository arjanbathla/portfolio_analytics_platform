"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

type Props = {
  data: {
    dates: string[];
    forecast: number[];
    naive: number[];
    history_dates: string[];
    history: number[];
    available: boolean;
  };
};

export default function ForecastChart({ data }: Props) {
  if (!data.available) {
    return <p style={{ color: "#aaa" }}>Forecast model unavailable for this ticker.</p>;
  }

  const historyPoints = data.history_dates.map((d, i) => ({
    date: d,
    history: data.history[i],
    forecast: null as number | null,
    naive: null as number | null,
  }));

  const forecastPoints = data.dates.map((d, i) => ({
    date: d,
    history: null as number | null,
    forecast: data.forecast[i],
    naive: data.naive[i],
  }));

  const chartData = [...historyPoints, ...forecastPoints];

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chartData}>
        <XAxis dataKey="date" tick={{ fontSize: 10 }} />
        <YAxis />
        <Tooltip />
        <Legend />
        <Line type="monotone" dataKey="history" stroke="#8884d8" dot={false} connectNulls={false} />
        <Line type="monotone" dataKey="forecast" stroke="#82ca9d" dot={false} connectNulls={false} />
        <Line type="monotone" dataKey="naive" stroke="#ffc658" dot={false} connectNulls={false} strokeDasharray="4 2" />
      </LineChart>
    </ResponsiveContainer>
  );
}
