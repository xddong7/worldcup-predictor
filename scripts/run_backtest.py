"""Run 2022 WC walk-forward backtest for DC / Elo / Uniform, write report."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from wcp.backtest.walk_forward import summarize, walk_forward

ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "data" / "processed" / "matches.parquet"
OUT_DIR = ROOT / "backtest" / "results"


WC_2022_START = pd.Timestamp("2022-11-20")
WC_2022_END = pd.Timestamp("2022-12-18")


def main() -> None:
    if not MATCHES.exists():
        raise SystemExit(f"missing {MATCHES}; run scripts/bootstrap_data.py first")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matches = pd.read_parquet(MATCHES)

    results = {}
    for kind in ("uniform", "elo", "dc"):
        preds = walk_forward(matches, WC_2022_START, WC_2022_END, model_kind=kind)
        results[kind] = (preds, summarize(preds))
        print(f"{kind}: {results[kind][1]}")

    report_path = OUT_DIR / "2022_wc.md"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write("# 2022 World Cup Walk-Forward Backtest\n\n")
        fh.write("| Model | N | Log-loss | RPS | Brier | Top-score hit-rate |\n")
        fh.write("|---|---|---|---|---|---|\n")
        for kind, (_preds, s) in results.items():
            tsh = s["top_score_hit_rate"]
            tsh_str = "N/A" if tsh is None else f"{tsh:.2%}"
            fh.write(
                f"| {kind} | {s['n']} | {s['log_loss']:.4f} | "
                f"{s['rps']:.4f} | {s['brier']:.4f} | {tsh_str} |\n"
            )
        fh.write("\n**Stop-and-debug rule**: Dixon-Coles must beat Elo on log-loss.\n")

    dc_s = results["dc"][1]
    elo_s = results["elo"][1]
    if dc_s["log_loss"] >= elo_s["log_loss"]:
        print(f"WARNING: DC log-loss {dc_s['log_loss']:.4f} >= Elo {elo_s['log_loss']:.4f}")
        print("Investigate before shipping (per spec §8.4 stop-and-debug rule).")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
