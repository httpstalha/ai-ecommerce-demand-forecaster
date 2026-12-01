"""Command-line interface.

Usage:
    python -m src.cli skus
    python -m src.cli forecast SKU-001 --horizon 14 --model auto
    python -m src.cli backtest SKU-001 --horizon 14 --folds 2
    python -m src.cli inventory SKU-001 --on-hand 40 --lead-time 7
    python -m src.cli forecast SKU-001 --data data/sample_sales.csv --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forecaster import (  # noqa: E402
    forecast_with,
    list_skus,
    load_sales_csv,
    series_for_sku,
    suggest_order,
)
from forecaster.metrics import backtest  # noqa: E402
from forecaster.models import MODELS  # noqa: E402


def _load(path: str):
    try:
        return load_sales_csv(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _cmd_skus(args: argparse.Namespace) -> int:
    df = _load(args.data)
    print("\n".join(list_skus(df)))
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    df = _load(args.data)
    try:
        series = series_for_sku(df, args.sku)
        result = forecast_with(series, args.horizon, args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"{args.sku} — {result.model} — next {args.horizon} days")
        for date, value in zip(result.dates, result.values):
            print(f"  {date}: {value:6.1f} units")
        print(f"  total: {sum(result.values):.1f} units")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    df = _load(args.data)
    try:
        series = series_for_sku(df, args.sku)
        results = backtest(series, MODELS, horizon=args.horizon, folds=args.folds)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"{args.sku} — backtest (horizon {args.horizon}d, {args.folds} folds)")
        for name, metrics in sorted(results.items(), key=lambda kv: kv[1]["mae"]):
            print(f"  {name:16s} MAE {metrics['mae']:6.2f}  RMSE {metrics['rmse']:6.2f}  sMAPE {metrics['smape']:5.1f}%")
    return 0


def _cmd_inventory(args: argparse.Namespace) -> int:
    df = _load(args.data)
    try:
        series = series_for_sku(df, args.sku)
        result = forecast_with(series, args.horizon, "ensemble")
        suggestion = suggest_order(
            args.sku, series, result.values, args.on_hand, args.lead_time, args.service_z
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(suggestion.to_dict(), indent=2))
    else:
        d = suggestion.to_dict()
        print(f"{args.sku} — reorder plan (lead time {args.lead_time}d)")
        print(f"  avg daily demand: {d['avg_daily_demand']:.1f} units (std {d['demand_std']:.1f})")
        print(f"  reorder point:    {d['reorder_point']:.0f} units (safety stock {d['safety_stock']:.0f})")
        print(f"  on hand:          {d['on_hand']} units")
        print(f"  forecast ({args.horizon}d): {d['forecast_total']:.0f} units")
        print(f"  suggested order:  {d['suggested_qty']} units")
        print("  REORDER NOW" if d["reorder_now"] else "  stock is fine for now")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forecast demand and plan reorders.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_skus = sub.add_parser("skus", help="List SKUs in the sales file")
    p_skus.add_argument("--data", default="data/sample_sales.csv")
    p_skus.set_defaults(func=_cmd_skus)

    p_fc = sub.add_parser("forecast", help="Forecast demand for a SKU")
    p_fc.add_argument("sku")
    p_fc.add_argument("--horizon", type=int, default=14)
    p_fc.add_argument("--model", default="auto",
                      choices=["auto", "seasonal_naive", "moving_average", "holt", "holt_winters", "ensemble"])
    p_fc.add_argument("--data", default="data/sample_sales.csv")
    p_fc.add_argument("--json", action="store_true")
    p_fc.set_defaults(func=_cmd_forecast)

    p_bt = sub.add_parser("backtest", help="Backtest all models for a SKU")
    p_bt.add_argument("sku")
    p_bt.add_argument("--horizon", type=int, default=14)
    p_bt.add_argument("--folds", type=int, default=2)
    p_bt.add_argument("--data", default="data/sample_sales.csv")
    p_bt.add_argument("--json", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest)

    p_inv = sub.add_parser("inventory", help="Reorder suggestion for a SKU")
    p_inv.add_argument("sku")
    p_inv.add_argument("--on-hand", type=int, required=True)
    p_inv.add_argument("--lead-time", type=int, default=7)
    p_inv.add_argument("--service-z", type=float, default=1.65)
    p_inv.add_argument("--horizon", type=int, default=14)
    p_inv.add_argument("--data", default="data/sample_sales.csv")
    p_inv.add_argument("--json", action="store_true")
    p_inv.set_defaults(func=_cmd_inventory)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
