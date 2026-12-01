"""Shared fixtures for the forecaster tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    from forecaster import load_sales_csv

    return load_sales_csv(ROOT / "data" / "sample_sales.csv")


@pytest.fixture()
def series() -> pd.Series:
    """A deterministic 60-day series: weekly pattern + upward trend."""
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    values = [10 + (d.day_of_week >= 5) * 6 + i * 0.1 for i, d in enumerate(dates)]
    return pd.Series([float(v) for v in values], index=dates)


@pytest.fixture()
def flat_series() -> pd.Series:
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    return pd.Series([10.0] * 60, index=dates)


@pytest.fixture()
def sku_series(sample_df) -> pd.Series:
    from forecaster import series_for_sku

    return series_for_sku(sample_df, "SKU-001 Wireless Earbuds")
