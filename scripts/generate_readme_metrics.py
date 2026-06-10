import json
from pathlib import Path
from backend.config import ARTIFACTS_DIR

START = "<!-- METRICS_START -->"
END = "<!-- METRICS_END -->"

def build_table(m):
    lines = []
    cfg = m.get("config", {})
    lines.append(f"_Generated from `backend/artifacts/metrics.json` ({m.get('generated_at','?')}). "
                 f"{cfg.get('n_rows','?')} rows, {cfg.get('n_tickers','?')} tickers, "
                 f"{cfg.get('cv_splits','?')}-fold walk-forward CV._\n")
    reg = m.get("regression", {})
    naive_mae = reg.get("naive", {}).get("mae", float("inf"))
    lines.append("### Return prediction (next-day return, walk-forward CV)\n")
    lines.append("| Model | R squared | MAE | Beats naive (MAE)? |")
    lines.append("|---|---|---|---|")
    for name, v in reg.items():
        beats = "—" if name == "naive" else ("yes" if v["mae"] < naive_mae else "**no**")
        lines.append(f"| {name} | {v['r2']:.4f} | {v['mae']:.6f} | {beats} |")
    lines.append("")
    d = m.get("downturn", {})
    cb = d.get("class_balance", 0.0)
    lines.append(f"### Downturn classification (next-{cfg.get('downturn_horizon','?')}d return < "
                 f"{cfg.get('downturn_threshold','?')}; class balance {cb*100:.1f}% positive)\n")
    lines.append("| Model | Precision | Recall | PR-AUC |")
    lines.append("|---|---|---|---|")
    for name, v in d.get("models", {}).items():
        lines.append(f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | {v['pr_auc']:.4f} |")
    lines.append(f"\n_Random-baseline PR-AUC ≈ class balance = {cb:.3f}. Best by PR-AUC: **{d.get('best_model','?')}**._\n")
    lines.append("### 30-day price forecast (MAE vs naive flat baseline)\n")
    lines.append("| Ticker | Naive MAE | ARIMA | SARIMA | Prophet | LSTM |")
    lines.append("|---|---|---|---|---|---|")
    for t, fc in m.get("forecast", {}).items():
        nm = fc.get("naive", {}).get("mae", 0.0)
        cells = []
        for mdl in ("arima", "sarima", "prophet", "lstm"):
            e = fc.get(mdl, {})
            if e.get("available"):
                tag = " (beats)" if e.get("beats_naive") else ""
                cells.append(f"{e['mae']:.2f}{tag}")
            else:
                cells.append("n/a")
        lines.append(f"| {t} | {nm:.2f} | " + " | ".join(cells) + " |")
    lines.append("")
    lat = m.get("handler_latency_ms")
    if lat:
        lines.append("### API handler latency (in-process, NOT network round-trip)\n")
        lines.append(f"- `/predict/{{sym}}`: p50 **{lat['predict_p50_ms']:.2f} ms**, p95 **{lat['predict_p95_ms']:.2f} ms**")
        lines.append(f"- `/metrics`: p50 **{lat['metrics_p50_ms']:.2f} ms**, p95 **{lat['metrics_p95_ms']:.2f} ms**")
        lines.append(f"- _{lat.get('method','')}; {lat.get('samples','?')} calls. A real uvicorn socket round-trip adds ~1-5 ms._")
        lines.append("")
    return "\n".join(lines)

def main():
    m = json.loads((ARTIFACTS_DIR / "metrics.json").read_text())
    table = build_table(m)
    readme = Path("README.md")
    text = readme.read_text()
    if START in text and END in text:
        pre, rest = text.split(START, 1)
        _, post = rest.split(END, 1)
        text = pre + START + "\n\n" + table + "\n" + END + post
    else:
        text = text + "\n\n" + START + "\n\n" + table + "\n" + END + "\n"
    readme.write_text(text)
    print("README metrics table updated")

if __name__ == "__main__":
    main()
