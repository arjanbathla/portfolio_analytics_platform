type Props = {
  data: {
    downturn_probability: number;
    threshold: number;
    horizon_days: number;
    caveat: string;
  };
};

export default function DownturnPanel({ data }: Props) {
  const pct = (data.downturn_probability * 100).toFixed(1);
  const alert = data.downturn_probability >= data.threshold;
  return (
    <div style={{ border: "1px solid #555", padding: "12px", borderRadius: "6px" }}>
      <h3>Downturn Risk</h3>
      <p>
        Probability: <strong style={{ color: alert ? "#e55" : "#5c5" }}>{pct}%</strong>
        {alert ? " ⚠ above threshold" : ""}
      </p>
      <p>
        Definition: probability of a decline within {data.horizon_days} days (threshold:{" "}
        {(data.threshold * 100).toFixed(0)}%)
      </p>
      <p style={{ fontSize: "0.85em", color: "#aaa" }}>{data.caveat}</p>
    </div>
  );
}
