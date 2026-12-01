"""Generate the sample and evaluation sales datasets (deterministic).

Each SKU has a base demand, a weekly rhythm (weekend shoppers buy more),
a slow trend, and random noise — the same shape as a small seller's real
export from Shopify, Daraz or WooCommerce.

Usage:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# name -> (base units/day, weekend boost, daily trend, noise std)
SAMPLE_SKUS = {
    "SKU-001 Wireless Earbuds": (18.0, 0.45, 0.0012, 4.0),
    "SKU-002 Cotton T-Shirt": (32.0, 0.60, 0.0, 6.0),
    "SKU-003 Phone Case": (24.0, 0.25, -0.0008, 5.0),
    "SKU-004 Coffee Mug": (12.0, 0.30, 0.0010, 3.0),
    "SKU-005 LED Desk Lamp": (9.0, 0.15, 0.0, 3.0),
    "SKU-006 Running Shoes": (14.0, 0.55, 0.0006, 4.0),
}

EVAL_SKUS = {
    "EVAL-A Notebook Set": (20.0, 0.40, 0.0005, 4.0),
    "EVAL-B Water Bottle": (26.0, 0.35, -0.0004, 5.0),
    "EVAL-C Backpack": (11.0, 0.50, 0.0010, 3.0),
}


def generate(skus: dict[str, tuple[float, float, float, float]], start: date, days: int, seed: int) -> list[tuple[str, str, int]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str, int]] = []
    for name, (base, weekend_boost, trend, noise) in skus.items():
        for day in range(days):
            current = start + timedelta(days=day)
            weekly = 1.0 + weekend_boost * math.sin(2 * math.pi * (current.weekday() - 4) / 7)
            level = base * (1 + trend * day) * weekly
            units = max(0, round(level + rng.gauss(0, noise)))
            rows.append((current.isoformat(), name, units))
    return rows


def write_csv(path: Path, rows: list[tuple[str, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("date,sku,units\n")
        for d, sku, units in rows:
            f.write(f"{d},{sku},{units}\n")
    print(f"wrote {len(rows)} rows -> {path}")


def main() -> None:
    sample = generate(SAMPLE_SKUS, date(2025, 1, 1), 365, seed=42)
    write_csv(DATA_DIR / "sample_sales.csv", sample)
    evaluation = generate(EVAL_SKUS, date(2025, 7, 1), 180, seed=7)
    write_csv(DATA_DIR / "eval_sales.csv", evaluation)


if __name__ == "__main__":
    main()
