"""Forecast accuracy metrics and rolling-origin backtests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def mae(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    """Mean absolute error, in units sold per day."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(a, p)
    return float(np.mean(np.abs(a - p)))


def rmse(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    """Root mean squared error — punishes large misses more than MAE."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(a, p)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    """Mean absolute percentage error (%), skipping days with zero actual sales."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(a, p)
    mask = a != 0
    if not mask.any():
        raise ValueError("MAPE is undefined when all actual values are zero")
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def smape(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    """Symmetric MAPE (%), defined even when actual sales are zero."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    _check(a, p)
    denom = np.abs(a) + np.abs(p)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(200 * np.abs(a[mask] - p[mask]) / denom[mask]))


def _check(a: np.ndarray, p: np.ndarray) -> None:
    if a.shape != p.shape:
        raise ValueError(f"Shape mismatch: actual {a.shape} vs predicted {p.shape}")
    if len(a) == 0:
        raise ValueError("Cannot score empty series")


def backtest(
    series: pd.Series,
    models: dict[str, Callable[[pd.Series, int], object]],
    horizon: int = 14,
    folds: int = 2,
) -> dict[str, dict[str, float]]:
    """Rolling-origin backtest: train on history, forecast ``horizon`` days, score.

    Each fold moves the origin ``horizon`` days forward, so later folds train
    on more data — the same way a seller would re-forecast every two weeks.
    Returns mean MAE / RMSE / sMAPE per model across folds.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if folds <= 0:
        raise ValueError("folds must be positive")
    if len(series) < horizon * (folds + 1) + 14:
        raise ValueError(
            f"Need at least {horizon * (folds + 1) + 14} days for this backtest, "
            f"got {len(series)}"
        )
    per_model: dict[str, list[dict[str, float]]] = {name: [] for name in models}
    for fold in range(folds):
        # Fold 0 tests the oldest window; the last fold tests the most recent.
        test_end = len(series) - (folds - 1 - fold) * horizon
        train = series.iloc[: test_end - horizon]
        actual = series.iloc[test_end - horizon : test_end]
        for name, fn in models.items():
            result = fn(train, horizon)
            values = getattr(result, "values", result)
            per_model[name].append(
                {
                    "mae": mae(actual, values),
                    "rmse": rmse(actual, values),
                    "smape": smape(actual, values),
                }
            )
    return {
        name: {
            metric: float(np.mean([fold[metric] for fold in folds_list]))
            for metric in ("mae", "rmse", "smape")
        }
        for name, folds_list in per_model.items()
    }
