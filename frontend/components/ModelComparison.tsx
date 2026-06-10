import { Metrics } from "@/lib/api";

export default function ModelComparison({ metrics }: { metrics: Metrics }) {
  const reg = metrics.regression;
  const naiveMae = reg.naive?.mae ?? Infinity;
  return (
    <div>
      <h2>Return prediction (next-day return)</h2>
      <table>
        <thead><tr><th>Model</th><th>R²</th><th>MAE</th><th>Beats naive?</th></tr></thead>
        <tbody>
          {Object.entries(reg).map(([name, m]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{m.r2.toFixed(4)}</td>
              <td>{m.mae.toFixed(6)}</td>
              <td>{name === "naive" ? "—" : (m.mae < naiveMae ? "yes" : "no")}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>Downturn best model: {metrics.downturn.best_model} (class balance {(metrics.downturn.class_balance * 100).toFixed(1)}%)</p>
    </div>
  );
}
