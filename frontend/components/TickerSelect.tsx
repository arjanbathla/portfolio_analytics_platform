"use client";

export default function TickerSelect({
  tickers,
  value,
  onChange,
}: {
  tickers: string[];
  value: string;
  onChange: (s: string) => void;
}) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {tickers.map((t) => (
        <option key={t} value={t}>
          {t}
        </option>
      ))}
    </select>
  );
}
