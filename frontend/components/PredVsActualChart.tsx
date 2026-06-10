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
    actual_return: number[];
    predicted_return: number[];
  };
};

export default function PredVsActualChart({ data }: Props) {
  const chartData = data.dates.map((d, i) => ({
    date: d,
    actual: data.actual_return[i],
    predicted: data.predicted_return[i],
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chartData}>
        <XAxis dataKey="date" tick={{ fontSize: 10 }} />
        <YAxis />
        <Tooltip />
        <Legend />
        <Line type="monotone" dataKey="actual" stroke="#8884d8" dot={false} />
        <Line type="monotone" dataKey="predicted" stroke="#82ca9d" dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
