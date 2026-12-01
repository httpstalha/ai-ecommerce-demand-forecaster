# AI E-commerce Demand Forecaster

Forecast demand and plan reorders for a small online store — offline, with no API keys and no paid service. Upload a sales export, pick a product, and get a 7–90 day demand forecast plus a reorder point and suggested order quantity, so the seller stops overstocking slow products and running out of the ones customers actually want.

## The problem

Small e-commerce sellers guess how much stock to keep. Guess too high and cash sits on a shelf; guess too low and the best-selling product goes out of stock on a weekend, losing sales that never come back. Spreadsheets and gut feel cannot see weekly rhythms (weekend spikes), slow trends, or how much safety stock a 7-day supplier lead time really needs.

This project turns a plain `date, sku, units` sales export into:

- **A demand forecast** — 5 offline models compete in a rolling-origin backtest and the best one wins per product (`auto` mode).
- **A reorder plan** — reorder point and safety stock from recent demand variability and the supplier lead time, at a 90/95/99% service level.
- **A comparison table** — every model's backtest MAE / RMSE / sMAPE, so the seller can see *why* a model was picked.

## Contents

- [Features](#features)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [API](#api)
- [CLI](#cli)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Author](#author)

## Features

| Feature | Detail |
| --- | --- |
| 5 forecasting models | Seasonal naive, moving average, Holt's linear trend, Holt-Winters (seasonal Holt), ensemble |
| Auto model selection | Rolling-origin backtest picks the lowest-MAE model per SKU |
| Damped trend | Holt's trend is damped (φ = 0.9) so a noisy week cannot extrapolate into a runaway forecast |
| Reorder planning | Reorder point = avg daily demand × lead time + safety stock (z × σ × √lead time) |
| FastAPI service | `/forecast`, `/backtest`, `/inventory`, `/health`, `/skus` |
| Streamlit dashboard | Forecast chart, backtest table, reorder planner |
| CLI | `forecast`, `backtest`, `inventory`, `skus` — scriptable for nightly jobs |
| Offline evaluation | `eval/run_eval.py` backtests every model on held-out data |
| Docker | `Dockerfile` + `docker-compose.yml` (API on 8000, UI on 8501) |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Forecast the next 14 days for one product
python -m src.cli forecast "SKU-001 Wireless Earbuds" --horizon 14

# Backtest every model for a product
python -m src.cli backtest "SKU-002 Cotton T-Shirt"

# Reorder plan: 40 units on hand, 7-day supplier lead time
python -m src.cli inventory "SKU-001 Wireless Earbuds" --on-hand 40 --lead-time 7

# API
uvicorn src.api:app --reload            # http://127.0.0.1:8000/docs

# Dashboard
streamlit run app.py                    # http://localhost:8501

# Docker
docker compose up --build
```

The sample data (`data/sample_sales.csv`, 6 products × 365 days) is generated deterministically — regenerate it with `python scripts/generate_sample_data.py`.

## How it works

```
sales CSV (date, sku, units)
        │
        ▼
 daily series per SKU (missing days = 0 sales)
        │
        ├── seasonal naive ── repeats the same weekday last week
        ├── moving average ── mean of the last 7 days, flat
        ├── Holt ──────────── level + damped trend
        ├── Holt-Winters ──── weekday indices removed, Holt fitted,
        │                     pattern re-applied to the forecast
        └── ensemble ──────── average of seasonal naive + Holt-Winters
        │
        ▼
 rolling-origin backtest (horizon 14d, 2 folds)
        │   → lowest-MAE model wins per SKU (auto mode)
        ▼
 reorder point + suggested order quantity
```

**Why these models?** A small seller's demand is mostly weekly rhythm plus a slow trend. Seasonal naive captures the rhythm exactly; Holt-Winters adds the trend without losing the rhythm; the ensemble averages the two, which is the most robust choice when neither dominates. Plain Holt is kept as a baseline — it is the worst model on weekly data, and the backtest shows it, which is exactly the point of comparing.

## API

Base URL: `http://127.0.0.1:8000` — interactive docs at `/docs`.

| Endpoint | Method | Body | Returns |
| --- | --- | --- | --- |
| `/health` | GET | — | status, SKU count |
| `/skus` | GET | — | list of SKUs |
| `/forecast` | POST | `{"sku", "horizon": 14, "model": "auto"}` | daily forecast + total |
| `/backtest` | POST | `{"sku", "horizon": 14, "folds": 2}` | MAE / RMSE / sMAPE per model + best |
| `/inventory` | POST | `{"sku", "on_hand", "lead_time_days": 7, "service_z": 1.65, "horizon": 14}` | reorder point, safety stock, suggested qty |

Example:

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H 'Content-Type: application/json' \
  -d '{"sku": "SKU-001 Wireless Earbuds", "horizon": 7, "model": "auto"}'
```

## CLI

```bash
python -m src.cli skus
python -m src.cli forecast "SKU-001 Wireless Earbuds" --horizon 14 --model auto [--json]
python -m src.cli backtest "SKU-001 Wireless Earbuds" --horizon 14 --folds 2 [--json]
python -m src.cli inventory "SKU-001 Wireless Earbuds" --on-hand 40 --lead-time 7 [--json]
```

`--data` accepts any `date, sku, units` CSV — drop in a real Shopify, Daraz or WooCommerce export.

## Evaluation

`python eval/run_eval.py` backtests all 5 models on the held-out eval set (`data/eval_sales.csv`, 3 products × 180 days, horizon 14 days, 2 folds). Results in `eval/results.json`:

| Model | Mean MAE (units/day) |
| --- | --- |
| **Ensemble** | **4.02** |
| Seasonal naive | 4.35 |
| Holt-Winters | 4.70 |
| Moving average | 6.46 |
| Holt (trend only) | 10.85 |

Best model per product: seasonal naive on EVAL-A (MAE 3.64), ensemble on EVAL-B (4.54) and EVAL-C (3.75). The ensemble wins overall because it never inherits one model's worst day — plain Holt, with no weekly pattern, is the cautionary baseline.

Tests: **55 passed** (`python -m pytest -q`) — data validation, all 5 models, metrics, reorder maths, and the full API.

## Project structure

```
ai-ecommerce-demand-forecaster/
├── app.py                    # Streamlit dashboard
├── data/
│   ├── sample_sales.csv      # 6 SKUs × 365 days (deterministic sample)
│   └── eval_sales.csv        # 3 SKUs × 180 days (held-out eval set)
├── eval/run_eval.py          # offline backtest → eval/results.json
├── scripts/generate_sample_data.py
├── src/
│   ├── api.py                # FastAPI service
│   ├── cli.py                # command-line interface
│   └── forecaster/
│       ├── data.py           # CSV loading, validation, daily series
│       ├── models.py         # seasonal naive, MA, Holt, Holt-Winters, ensemble
│       ├── metrics.py        # MAE / RMSE / MAPE / sMAPE, rolling backtest
│       └── inventory.py      # safety stock, reorder point, order qty
├── tests/                    # 55 tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and adjust:

| Variable | Default | Meaning |
| --- | --- | --- |
| `FORECASTER_DATA_DIR` | `data` | Directory holding the sales CSVs |
| `FORECASTER_API_PORT` | `8000` | API port |
| `FORECASTER_UI_PORT` | `8501` | Streamlit port |

## Author

**Muhammad Talha Mazhar** — building AI & automation projects with Python.
GitHub: [httpstalha](https://github.com/httpstalha)
