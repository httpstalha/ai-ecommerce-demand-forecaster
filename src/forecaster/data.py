"""Load and validate daily sales history."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"date", "sku", "units"}


def load_sales_csv(path: str | Path) -> pd.DataFrame:
    """Load a sales CSV with columns ``date, sku, units``.

    Raises ``ValueError`` on missing columns, unparseable dates, negative
    units, or an empty file, so bad seller exports fail loudly instead of
    silently producing a wrong forecast.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sales file not found: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Sales file is empty")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Some dates could not be parsed (expected YYYY-MM-DD)")
    df["sku"] = df["sku"].astype(str).str.strip()
    df["units"] = pd.to_numeric(df["units"], errors="coerce")
    if df["units"].isna().any():
        raise ValueError("Some unit values are not numbers")
    if (df["units"] < 0).any():
        raise ValueError("Unit values must not be negative")
    df["units"] = df["units"].astype(int)
    df = df.drop_duplicates(subset=["date", "sku"], keep="last")
    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def list_skus(df: pd.DataFrame) -> list[str]:
    """SKUs present in the data, in first-appearance order."""
    return list(dict.fromkeys(df["sku"]))


def series_for_sku(df: pd.DataFrame, sku: str) -> pd.Series:
    """Daily units sold for one SKU, as a Series indexed by date.

    Missing calendar days are filled with 0 (no sales recorded that day),
    so every forecaster sees a regular daily series.
    """
    sub = df[df["sku"] == sku]
    if sub.empty:
        raise ValueError(f"SKU not found: {sku}")
    series = sub.set_index("date")["units"].sort_index()
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(full_index, fill_value=0).astype(float)


def train_test_split(series: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Split a series into train (everything but the last ``horizon`` days) and test."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if len(series) <= horizon:
        raise ValueError(
            f"Series has {len(series)} days, need more than horizon={horizon}"
        )
    return series.iloc[:-horizon], series.iloc[-horizon:]
