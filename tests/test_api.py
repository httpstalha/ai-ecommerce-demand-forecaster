"""Tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["skus"] == 6


def test_skus():
    resp = client.get("/skus")
    assert resp.status_code == 200
    assert "SKU-001 Wireless Earbuds" in resp.json()["skus"]


def test_forecast_auto():
    resp = client.post("/forecast", json={"sku": "SKU-001 Wireless Earbuds", "horizon": 14})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["forecast"]) == 14
    assert body["forecast_total"] > 0
    assert all(point["units"] >= 0 for point in body["forecast"])


def test_forecast_named_model():
    resp = client.post(
        "/forecast",
        json={"sku": "SKU-002 Cotton T-Shirt", "horizon": 7, "model": "seasonal_naive"},
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "seasonal_naive_7d"


def test_forecast_unknown_sku():
    resp = client.post("/forecast", json={"sku": "NOPE-999", "horizon": 7})
    assert resp.status_code == 404


def test_forecast_unknown_model():
    resp = client.post(
        "/forecast", json={"sku": "SKU-001 Wireless Earbuds", "horizon": 7, "model": "magic"}
    )
    assert resp.status_code == 400


def test_forecast_horizon_validation():
    resp = client.post("/forecast", json={"sku": "SKU-001 Wireless Earbuds", "horizon": 0})
    assert resp.status_code == 422


def test_backtest():
    resp = client.post("/backtest", json={"sku": "SKU-001 Wireless Earbuds", "horizon": 14, "folds": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["best_model"] in {"seasonal_naive", "moving_average", "holt", "holt_winters", "ensemble"}
    assert set(body["results"]) == {"seasonal_naive", "moving_average", "holt", "holt_winters", "ensemble"}


def test_inventory():
    resp = client.post(
        "/inventory",
        json={"sku": "SKU-001 Wireless Earbuds", "on_hand": 0, "lead_time_days": 7},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reorder_now"] is True
    assert body["suggested_qty"] > 0
    assert body["reorder_point"] > 0


def test_inventory_plenty_of_stock():
    resp = client.post(
        "/inventory",
        json={"sku": "SKU-001 Wireless Earbuds", "on_hand": 100000, "lead_time_days": 7},
    )
    assert resp.status_code == 200
    assert resp.json()["suggested_qty"] == 0
    assert resp.json()["reorder_now"] is False
