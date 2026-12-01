"""Demand forecasting for small e-commerce sellers.

Offline time-series forecasting (seasonal naive, moving average, Holt's
linear trend, and an ensemble) plus reorder-point planning — no API keys,
no paid service, everything runs on the seller's own sales history.
"""

from forecaster.data import list_skus, load_sales_csv, series_for_sku, train_test_split
from forecaster.inventory import (
    InventorySuggestion,
    reorder_point,
    safety_stock,
    suggest_order,
)
from forecaster.metrics import backtest, mae, mape, rmse, smape
from forecaster.models import (
    ensemble_forecast,
    forecast_with,
    holt_forecast,
    holt_winters_forecast,
    moving_average_forecast,
    seasonal_naive_forecast,
    select_model,
)

__all__ = [
    "InventorySuggestion",
    "backtest",
    "ensemble_forecast",
    "forecast_with",
    "holt_forecast",
    "holt_winters_forecast",
    "list_skus",
    "load_sales_csv",
    "mae",
    "mape",
    "moving_average_forecast",
    "reorder_point",
    "rmse",
    "safety_stock",
    "seasonal_naive_forecast",
    "select_model",
    "series_for_sku",
    "smape",
    "suggest_order",
    "train_test_split",
]
