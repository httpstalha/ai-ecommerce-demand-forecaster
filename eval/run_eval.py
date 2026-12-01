"""Offline evaluation: backtest every model on the held-out eval dataset.

Usage:
    python eval/run_eval.py

Writes eval/results.json with mean MAE / RMSE / sMAPE per model and the
best model per SKU. Exits non-zero if any model's mean MAE is not finite,
or if the ensemble is worse than the moving-average baseline (a sanity
guard against a broken model shipping as the default).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from forecaster import backtest, list_skus, load_sales_csv, series_for_sku
from forecaster.models import MODELS

ROOT = Path(__file__).resolve().parents[1]
EVAL_FILE = ROOT / "data" / "eval_sales.csv"
RESULTS_FILE = ROOT / "eval" / "results.json"


def main() -> int:
    df = load_sales_csv(EVAL_FILE)
    per_sku: dict[str, dict] = {}
    all_mae: dict[str, list[float]] = {name: [] for name in MODELS}
    for sku in list_skus(df):
        series = series_for_sku(df, sku)
        results = backtest(series, MODELS, horizon=14, folds=2)
        for name, metrics in results.items():
            all_mae[name].append(metrics["mae"])
        best = min(results, key=lambda name: results[name]["mae"])
        per_sku[sku] = {"best_model": best, "results": results}
        print(f"{sku}: best={best} (MAE {results[best]['mae']:.2f})")
    summary = {
        name: {"mean_mae": round(float(np.mean(values)), 3)}
        for name, values in all_mae.items()
    }
    payload = {"dataset": "data/eval_sales.csv", "horizon": 14, "folds": 2, "per_sku": per_sku, "summary": summary}
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RESULTS_FILE}")
    print("mean MAE:", {k: v["mean_mae"] for k, v in summary.items()})
    if not all(math.isfinite(v["mean_mae"]) for v in summary.values()):
        print("FAIL: a model produced a non-finite MAE", file=sys.stderr)
        return 1
    if summary["ensemble"]["mean_mae"] > summary["moving_average"]["mean_mae"]:
        print("FAIL: ensemble is worse than the moving-average baseline", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
