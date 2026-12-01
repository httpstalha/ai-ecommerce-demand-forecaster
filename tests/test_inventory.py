"""Tests for reorder-point planning."""

from __future__ import annotations

import math

import pytest

from forecaster.inventory import reorder_point, safety_stock, suggest_order


def test_safety_stock_grows_with_variability():
    assert safety_stock(10.0, 7) > safety_stock(5.0, 7)
    assert safety_stock(10.0, 14) > safety_stock(10.0, 7)


def test_safety_stock_zero_std():
    assert safety_stock(0.0, 7) == 0.0


def test_reorder_point_covers_lead_time_demand():
    # No variability: reorder point is exactly avg demand x lead time.
    assert reorder_point(10.0, 7, 0.0) == pytest.approx(70.0)
    assert reorder_point(10.0, 7, 5.0) > 70.0


def test_suggest_order_covers_forecast_minus_on_hand(series):
    suggestion = suggest_order("SKU-1", series, [10.0] * 14, on_hand=50)
    assert suggestion.suggested_qty == math.ceil(140 + suggestion.safety_stock - 50)
    assert suggestion.reorder_now is (50 <= suggestion.reorder_point)


def test_suggest_order_never_negative(series):
    suggestion = suggest_order("SKU-1", series, [1.0] * 7, on_hand=10_000)
    assert suggestion.suggested_qty == 0
    assert suggestion.reorder_now is False


def test_suggest_order_reorder_now_when_stock_low(series):
    suggestion = suggest_order("SKU-1", series, [10.0] * 14, on_hand=0)
    assert suggestion.reorder_now is True
    assert suggestion.suggested_qty > 0


def test_suggest_order_higher_service_level_orders_more(series):
    low = suggest_order("SKU-1", series, [10.0] * 14, on_hand=50, service_z=1.28)
    high = suggest_order("SKU-1", series, [10.0] * 14, on_hand=50, service_z=2.33)
    assert high.safety_stock > low.safety_stock
    assert high.reorder_point > low.reorder_point


def test_invalid_inputs_raise(series):
    with pytest.raises(ValueError):
        safety_stock(-1.0, 7)
    with pytest.raises(ValueError):
        safety_stock(1.0, 0)
    with pytest.raises(ValueError):
        reorder_point(-1.0, 7, 1.0)
    with pytest.raises(ValueError):
        suggest_order("SKU-1", series, [], on_hand=10)
    with pytest.raises(ValueError):
        suggest_order("SKU-1", series, [1.0], on_hand=-5)
