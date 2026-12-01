"""FastAPI service: forecast demand, backtest models, plan reorders."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from forecaster import (  # noqa: E402
    forecast_with,
    list_skus,
    load_sales_csv,
    series_for_sku,
    suggest_order,
)
from forecaster.metrics import backtest  # noqa: E402
from forecaster.models import MODELS  # noqa: E402

app = FastAPI(
    title="AI E-commerce Demand Forecaster",
    description=(
        "Offline demand forecasting and reorder planning for small "
        "e-commerce sellers: seasonal naive, moving average, Holt's linear "
        "trend, Holt-Winters, and an ensemble — plus safety-stock reorder points."
    ),
    version="0.1.0",
)

DATA_DIR = Path(os.environ.get("FORECASTER_DATA_DIR", "data"))
DATA_FILE = DATA_DIR / "sample_sales.csv"


def _load_frame():
    try:
        return load_sales_csv(DATA_FILE)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _series(sku: str):
    df = _load_frame()
    try:
        return series_for_sku(df, sku)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


class ForecastRequest(BaseModel):
    sku: str = Field(..., min_length=1)
    horizon: int = Field(14, ge=1, le=90, description="Days to forecast")
    model: str = Field("auto", description="auto, seasonal_naive, moving_average, holt, holt_winters, ensemble")


class BacktestRequest(BaseModel):
    sku: str = Field(..., min_length=1)
    horizon: int = Field(14, ge=1, le=60)
    folds: int = Field(2, ge=1, le=4)


class InventoryRequest(BaseModel):
    sku: str = Field(..., min_length=1)
    on_hand: int = Field(..., ge=0, description="Units currently in stock")
    lead_time_days: int = Field(7, ge=1, le=60, description="Supplier lead time in days")
    service_z: float = Field(1.65, ge=0, le=3.0, description="1.65 ≈ 95% in-stock service level")
    horizon: int = Field(14, ge=1, le=90, description="Forecast horizon for the order qty")


@app.get("/health")
def health() -> dict:
    df = _load_frame()
    return {"status": "ok", "skus": len(list_skus(df)), "file": DATA_FILE.name}


@app.get("/skus")
def skus() -> dict:
    return {"skus": list_skus(_load_frame())}


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict:
    series = _series(req.sku)
    try:
        result = forecast_with(series, req.horizon, req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "sku": req.sku,
        "model": result.model,
        "horizon": req.horizon,
        "history_days": len(series),
        "last_date": series.index.max().strftime("%Y-%m-%d"),
        "forecast": [
            {"date": d, "units": round(v, 2)} for d, v in zip(result.dates, result.values)
        ],
        "forecast_total": round(sum(result.values), 1),
    }


@app.post("/backtest")
def run_backtest(req: BacktestRequest) -> dict:
    series = _series(req.sku)
    try:
        results = backtest(series, MODELS, horizon=req.horizon, folds=req.folds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    best = min(results, key=lambda name: results[name]["mae"])
    return {"sku": req.sku, "horizon": req.horizon, "folds": req.folds, "best_model": best, "results": results}


@app.post("/inventory")
def inventory(req: InventoryRequest) -> dict:
    series = _series(req.sku)
    try:
        result = forecast_with(series, req.horizon, "ensemble")
        suggestion = suggest_order(
            req.sku, series, result.values, req.on_hand, req.lead_time_days, req.service_z
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return suggestion.to_dict()
