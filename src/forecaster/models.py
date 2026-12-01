"""Forecasting models — all offline, deterministic, no external service.

Models
------
* Seasonal naive: repeats the same weekday from last week (period 7).
  Strong baseline for sellers with a weekly rhythm (weekend spikes).
* Moving average: the mean of the last ``window`` days, flat forecast.
* Holt's linear trend: exponential smoothing with a trend component.
  ``alpha``/``beta`` are picked by a deterministic grid search on
  one-step-ahead squared error. Trend-only, so it misses weekly rhythm.
* Holt-Winters (seasonal Holt): the weekly pattern is removed with
  day-of-week indices, Holt's trend is fitted on the deseasonalized
  series, and the pattern is re-applied to the forecast.
* Ensemble: the average of seasonal naive and Holt-Winters — usually the
  most robust choice when neither weekly pattern nor trend dominates.

``select_model`` backtests every candidate on the recent history and
returns the one with the lowest mean absolute error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecaster.metrics import backtest


@dataclass
class ModelResult:
    model: str
    values: list[float]
    dates: list[str]

    def to_dict(self) -> dict:
        return {"model": self.model, "values": self.values, "dates": self.dates}


def _forecast_dates(series: pd.Series, steps: int) -> list[str]:
    start = series.index.max() + pd.Timedelta(days=1)
    return [(start + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(steps)]


def _validate(series: pd.Series, steps: int) -> np.ndarray:
    if steps <= 0:
        raise ValueError("steps must be positive")
    values = np.asarray(series, dtype=float)
    if len(values) < 14:
        raise ValueError(f"Need at least 14 days of history, got {len(values)}")
    if np.isnan(values).any():
        raise ValueError("Series contains missing values")
    return values


def seasonal_naive_forecast(series: pd.Series, steps: int, period: int = 7) -> ModelResult:
    """Repeat the last ``period`` days (same weekday last week, by default)."""
    values = _validate(series, steps)
    if len(values) < period:
        raise ValueError(f"Need at least {period} days for seasonal naive")
    last_period = values[-period:]
    forecast = [float(last_period[i % period]) for i in range(steps)]
    return ModelResult(
        model=f"seasonal_naive_{period}d",
        values=forecast,
        dates=_forecast_dates(series, steps),
    )


def moving_average_forecast(series: pd.Series, steps: int, window: int = 7) -> ModelResult:
    """Flat forecast equal to the mean of the last ``window`` days."""
    values = _validate(series, steps)
    if len(values) < window:
        raise ValueError(f"Need at least {window} days for moving average")
    mean = float(np.mean(values[-window:]))
    return ModelResult(
        model=f"moving_average_{window}d",
        values=[mean] * steps,
        dates=_forecast_dates(series, steps),
    )


def _holt_fit(values: np.ndarray, alpha: float, beta: float) -> tuple[float, float, float]:
    """Fit Holt's linear trend; return (level, trend, one-step SSE)."""
    level = float(values[0])
    trend = float(values[1] - values[0])
    sse = 0.0
    for t in range(1, len(values)):
        one_step = level + trend
        error = float(values[t]) - one_step
        sse += error * error
        prev_level = level
        level = alpha * float(values[t]) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
    return level, trend, sse


def _damped_trend_forecast(level: float, trend: float, steps: int, phi: float = 0.9) -> list[float]:
    """Holt forecast with a damped trend (phi=0.9).

    A plain linear trend extrapolates any noise in the last few days
    across the whole horizon. Damping shrinks the trend's contribution
    the further out the forecast goes, so a spurious trend cannot run
    away: step h gets trend * (1 - phi**h) / (1 - phi) instead of h * trend.
    """
    return [level + trend * (1 - phi ** (i + 1)) / (1 - phi) for i in range(steps)]


def _holt_grid_search(values: np.ndarray) -> tuple[float, float]:
    best = (0.5, 0.1)
    best_sse = float("inf")
    for alpha in np.arange(0.05, 1.0, 0.05):
        for beta in np.arange(0.05, 1.0, 0.05):
            _, _, sse = _holt_fit(values, float(alpha), float(beta))
            if sse < best_sse:
                best_sse = sse
                best = (float(alpha), float(beta))
    return best


def holt_forecast(series: pd.Series, steps: int) -> ModelResult:
    """Holt's linear-trend exponential smoothing with grid-searched parameters.

    The trend is damped (phi=0.9) so a noisy tail cannot extrapolate
    into a runaway forecast.
    """
    values = _validate(series, steps)
    alpha, beta = _holt_grid_search(values)
    level, trend, _ = _holt_fit(values, alpha, beta)
    forecast = [max(0.0, v) for v in _damped_trend_forecast(level, trend, steps)]
    return ModelResult(
        model=f"holt(alpha={alpha:.2f}, beta={beta:.2f})",
        values=[float(v) for v in forecast],
        dates=_forecast_dates(series, steps),
    )


def holt_winters_forecast(series: pd.Series, steps: int, period: int = 7) -> ModelResult:
    """Seasonal Holt: weekly pattern removed, Holt fitted, pattern re-applied.

    Day-of-week indices are the mean sales for that weekday divided by the
    overall mean. The deseasonalized series carries only level and trend,
    which Holt fits; each forecast day is then multiplied by its weekday's
    index, so weekend spikes survive in the forecast.
    """
    values = _validate(series, steps)
    if len(values) < 2 * period:
        raise ValueError(f"Need at least {2 * period} days for Holt-Winters")
    overall = float(np.mean(values))
    if overall <= 0:
        return holt_forecast(series, steps)
    frame = pd.DataFrame({"y": values}, index=series.index)
    dow_mean = frame.groupby(frame.index.day_of_week)["y"].mean()
    indices = (dow_mean / overall).reindex(range(7)).fillna(1.0).to_numpy(dtype=float)
    seasonal = np.array([indices[d.day_of_week] for d in series.index], dtype=float)
    deseasonalized = values / np.where(seasonal == 0, 1.0, seasonal)
    alpha, beta = _holt_grid_search(deseasonalized)
    level, trend, _ = _holt_fit(deseasonalized, alpha, beta)
    base = _damped_trend_forecast(level, trend, steps)
    last_date = series.index.max()
    forecast = []
    for i in range(steps):
        day = last_date + pd.Timedelta(days=i + 1)
        forecast.append(max(0.0, base[i] * indices[day.day_of_week]))
    return ModelResult(
        model=f"holt_winters(alpha={alpha:.2f}, beta={beta:.2f})",
        values=[float(v) for v in forecast],
        dates=_forecast_dates(series, steps),
    )


def ensemble_forecast(series: pd.Series, steps: int) -> ModelResult:
    """Average of seasonal naive and Holt-Winters — the robust default."""
    naive = seasonal_naive_forecast(series, steps)
    hw = holt_winters_forecast(series, steps)
    values = [(a + b) / 2 for a, b in zip(naive.values, hw.values)]
    return ModelResult(model="ensemble", values=values, dates=naive.dates)


MODELS = {
    "seasonal_naive": seasonal_naive_forecast,
    "moving_average": moving_average_forecast,
    "holt": holt_forecast,
    "holt_winters": holt_winters_forecast,
    "ensemble": ensemble_forecast,
}


def forecast_with(series: pd.Series, steps: int, model: str) -> ModelResult:
    """Forecast with a named model (``auto`` runs :func:`select_model`)."""
    if model == "auto":
        return select_model(series, steps)
    fn = MODELS.get(model)
    if fn is None:
        raise ValueError(f"Unknown model: {model}. Choose from {sorted(MODELS)} or 'auto'")
    return fn(series, steps)


def select_model(series: pd.Series, steps: int, horizon: int = 14, folds: int = 2) -> ModelResult:
    """Backtest every candidate on the recent history, forecast with the winner.

    The winner is refit on the full series before forecasting, so no recent
    data is wasted.
    """
    results = backtest(series, MODELS, horizon=horizon, folds=folds)
    best_name = min(results, key=lambda name: results[name]["mae"])
    return MODELS[best_name](series, steps)
