"""Tests for sales data loading and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from forecaster import list_skus, load_sales_csv, series_for_sku, train_test_split


def test_load_sample_data(sample_df):
    assert set(sample_df.columns) == {"date", "sku", "units"}
    assert len(sample_df) == 6 * 365
    assert sample_df["units"].min() >= 0
    assert sample_df["date"].min() == pd.Timestamp("2025-01-01")
    assert sample_df["date"].max() == pd.Timestamp("2025-12-31")


def test_list_skus(sample_df):
    skus = list_skus(sample_df)
    assert len(skus) == 6
    assert "SKU-001 Wireless Earbuds" in skus


def test_series_for_sku_daily_index(sku_series):
    assert len(sku_series) == 365
    assert sku_series.index.freq == "D" or (sku_series.index[1] - sku_series.index[0]).days == 1
    assert sku_series.min() >= 0


def test_series_for_sku_missing_days_filled_zero():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-03"]),
            "sku": ["A", "A"],
            "units": [5, 7],
        }
    )
    series = series_for_sku(df, "A")
    assert len(series) == 3
    assert series.iloc[1] == 0


def test_series_for_unknown_sku(sample_df):
    with pytest.raises(ValueError, match="SKU not found"):
        series_for_sku(sample_df, "NOPE-999")


def test_load_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,sku\n2025-01-01,A\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_sales_csv(path)


def test_load_negative_units(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,sku,units\n2025-01-01,A,-3\n")
    with pytest.raises(ValueError, match="must not be negative"):
        load_sales_csv(path)


def test_load_bad_date(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,sku,units\nnot-a-date,A,3\n")
    with pytest.raises(ValueError, match="could not be parsed"):
        load_sales_csv(path)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sales_csv(tmp_path / "nope.csv")


def test_train_test_split(series):
    train, test = train_test_split(series, 14)
    assert len(train) == 46
    assert len(test) == 14
    assert test.index.max() == series.index.max()


def test_train_test_split_too_short(series):
    with pytest.raises(ValueError, match="need more than horizon"):
        train_test_split(series, 60)
