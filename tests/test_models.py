"""Tests for the forecasting models."""

from __future__ import annotations

import pandas as pd
import pytest

from forecaster.models import (
    MODELS,
    ensemble_forecast,
    forecast_with,
    holt_forecast,
    holt_winters_forecast,
    moving_average_forecast,
    seasonal_naive_forecast,
    select_model,
)


def test_seasonal_naive_repeats_last_week(series):
    result = seasonal_naive_forecast(series, 7)
    assert len(result.values) == 7
    assert result.values == list(series.iloc[-7:])
    assert result.dates[0] == (series.index.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def test_seasonal_naive_wraps_past_period(series):
    result = seasonal_naive_forecast(series, 14)
    assert result.values[7] == result.values[0]
    assert result.values[13] == result.values[6]


def test_moving_average_flat(flat_series):
    result = moving_average_forecast(flat_series, 5, window=7)
    assert result.values == [10.0] * 5


def test_moving_average_uses_last_window(series):
    result = moving_average_forecast(series, 3, window=7)
    assert result.values == [float(series.iloc[-7:].mean())] * 3


def test_holt_flat_series_stays_flat(flat_series):
    result = holt_forecast(flat_series, 5)
    assert all(abs(v - 10.0) < 0.5 for v in result.values)


def test_holt_follows_upward_trend(series):
    result = holt_forecast(series, 7)
    # Trend is +0.1/day, so the forecast should keep rising, not collapse.
    assert result.values[-1] > result.values[0]
    assert all(v >= 0 for v in result.values)


def test_ensemble_is_average_of_parts(series):
    naive = seasonal_naive_forecast(series, 7)
    hw = holt_winters_forecast(series, 7)
    ens = ensemble_forecast(series, 7)
    for a, b, e in zip(naive.values, hw.values, ens.values):
        assert e == pytest.approx((a + b) / 2)
    assert ens.model == "ensemble"


def test_holt_winters_flat_series_stays_flat(flat_series):
    result = holt_winters_forecast(flat_series, 5)
    assert all(abs(v - 10.0) < 0.5 for v in result.values)


def test_holt_winters_beats_plain_holt_on_weekly_data():
    # Strong weekly pattern, no trend: the seasonal version should track
    # the weekend spikes that plain Holt smooths away.
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    values = [5.0 + (10.0 if d.day_of_week >= 5 else 0.0) for d in dates]
    series = pd.Series(values, index=dates)
    from forecaster.metrics import mae

    train, test = series.iloc[:-14], series.iloc[-14:]
    hw_err = mae(test, holt_winters_forecast(train, 14).values)
    holt_err = mae(test, holt_forecast(train, 14).values)
    assert hw_err < holt_err
    assert hw_err == pytest.approx(0.0, abs=1.0)


def test_forecast_with_unknown_model(series):
    with pytest.raises(ValueError, match="Unknown model"):
        forecast_with(series, 7, "crystal_ball")


def test_select_model_returns_a_real_model(series):
    result = select_model(series, 7)
    assert result.model.startswith(("seasonal_naive", "moving_average", "holt", "ensemble"))
    assert len(result.values) == 7
    assert all(v >= 0 for v in result.values)


def test_all_models_have_14_days_minimum():
    short = pd.Series([1.0] * 10, index=pd.date_range("2025-01-01", periods=10, freq="D"))
    for name, fn in MODELS.items():
        with pytest.raises(ValueError, match="at least 14 days"):
            fn(short, 7)


def test_forecast_needs_positive_steps(series):
    with pytest.raises(ValueError, match="steps must be positive"):
        seasonal_naive_forecast(series, 0)


def test_select_model_prefers_seasonal_on_weekly_data():
    # Pure weekly pattern: seasonal naive should win the backtest.
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    values = [5.0 + (10.0 if d.day_of_week >= 5 else 0.0) for d in dates]
    series = pd.Series(values, index=dates)
    result = select_model(series, 7)
    assert "seasonal_naive" in result.model or "ensemble" in result.model
