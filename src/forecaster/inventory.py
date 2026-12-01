"""Reorder-point planning: how much stock to keep, and when to order more.

A seller stocks out when demand during the supplier lead time exceeds the
stock on hand. The reorder point covers average demand over the lead time
plus a safety stock for demand variability, sized by the service level
(``z``: 1.65 ≈ 95% in-stock, 1.28 ≈ 90%, 2.33 ≈ 99%).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def safety_stock(demand_std: float, lead_time_days: int, service_z: float = 1.65) -> float:
    """Extra units to hold for demand variability during the lead time."""
    if demand_std < 0:
        raise ValueError("demand_std must not be negative")
    if lead_time_days <= 0:
        raise ValueError("lead_time_days must be positive")
    if service_z < 0:
        raise ValueError("service_z must not be negative")
    return float(service_z * demand_std * math.sqrt(lead_time_days))


def reorder_point(
    avg_daily_demand: float,
    lead_time_days: int,
    demand_std: float,
    service_z: float = 1.65,
) -> float:
    """Order more when stock on hand falls to this level."""
    if avg_daily_demand < 0:
        raise ValueError("avg_daily_demand must not be negative")
    return float(
        avg_daily_demand * lead_time_days
        + safety_stock(demand_std, lead_time_days, service_z)
    )


@dataclass
class InventorySuggestion:
    sku: str
    avg_daily_demand: float
    demand_std: float
    lead_time_days: int
    service_z: float
    reorder_point: float
    safety_stock: float
    forecast_total: float
    on_hand: int
    suggested_qty: int
    reorder_now: bool

    def to_dict(self) -> dict:
        return {
            "sku": self.sku,
            "avg_daily_demand": round(self.avg_daily_demand, 2),
            "demand_std": round(self.demand_std, 2),
            "lead_time_days": self.lead_time_days,
            "service_z": self.service_z,
            "reorder_point": round(self.reorder_point, 1),
            "safety_stock": round(self.safety_stock, 1),
            "forecast_total": round(self.forecast_total, 1),
            "on_hand": self.on_hand,
            "suggested_qty": self.suggested_qty,
            "reorder_now": self.reorder_now,
        }


def suggest_order(
    sku: str,
    history: pd.Series,
    forecast_values: list[float],
    on_hand: int,
    lead_time_days: int = 7,
    service_z: float = 1.65,
    lookback_days: int = 28,
) -> InventorySuggestion:
    """Build a reorder suggestion from recent history and a forecast.

    ``suggested_qty`` covers the forecasted demand for the forecast horizon
    plus safety stock, minus what is already on hand — never negative.
    """
    if on_hand < 0:
        raise ValueError("on_hand must not be negative")
    if not forecast_values:
        raise ValueError("forecast_values must not be empty")
    recent = history.iloc[-lookback_days:] if len(history) >= lookback_days else history
    avg_daily = float(np.mean(recent))
    std = float(np.std(recent, ddof=1)) if len(recent) > 1 else 0.0
    point = reorder_point(avg_daily, lead_time_days, std, service_z)
    stock = safety_stock(std, lead_time_days, service_z)
    total = float(np.sum(forecast_values))
    qty = max(0, math.ceil(total + stock - on_hand))
    return InventorySuggestion(
        sku=sku,
        avg_daily_demand=avg_daily,
        demand_std=std,
        lead_time_days=lead_time_days,
        service_z=service_z,
        reorder_point=point,
        safety_stock=stock,
        forecast_total=total,
        on_hand=on_hand,
        suggested_qty=qty,
        reorder_now=on_hand <= point,
    )
