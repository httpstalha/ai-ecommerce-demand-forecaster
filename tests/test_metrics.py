"""Tests for accuracy metrics and backtests."""

from __future__ import annotations

import pandas as pd
import pytest

from forecaster.metrics import backtest, mae, mape, rmse, smape
from forecaster.models import MODELS


def test_mae_perfect():
    assert mae([1, 2, 3], [1, 2, 3]) == 0.0


def test_mae_known():
    assert mae([10, 20], [12, 18]) == 2.0


def test_rmse_punishes_big_miss():
    assert rmse([10, 10], [10, 20]) > mae([10, 10], [10, 20])


def test_mape_known():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_skips_zero_actual():
    assert mape([0, 100], [5, 110]) == pytest.approx(10.0)


def test_mape_all_zero_raises():
    with pytest.raises(ValueError, match="undefined"):
        mape([0, 0], [1, 2])


def test_smape_perfect():
    assert smape([1, 2], [1, 2]) == 0.0


def test_smape_zero_actual_defined():
    value = smape([0, 10], [0, 10])
    assert value == 0.0
    assert smape([0], [10]) == pytest.approx(200.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Shape mismatch"):
        mae([1, 2], [1])


def test_backtest_returns_all_models(series):
    results = backtest(series, MODELS, horizon=7, folds=2)
    assert set(results) == set(MODELS)
    for metrics in results.values():
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= metrics["mae"] - 1e-9
        assert 0 <= metrics["smape"] <= 200


def test_backtest_flat_series_near_zero_error(flat_series):
    results = backtest(flat_series, MODELS, horizon=7, folds=2)
    assert results["moving_average"]["mae"] == pytest.approx(0.0)
    assert results["seasonal_naive"]["mae"] == pytest.approx(0.0)


def test_backtest_needs_enough_history():
    short = pd.Series([1.0] * 30, index=pd.date_range("2025-01-01", periods=30, freq="D"))
    with pytest.raises(ValueError, match="Need at least"):
        backtest(short, MODELS, horizon=14, folds=2)
