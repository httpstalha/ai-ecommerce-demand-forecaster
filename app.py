"""Streamlit dashboard for the demand forecaster."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from forecaster import (
    backtest,
    forecast_with,
    list_skus,
    load_sales_csv,
    series_for_sku,
    suggest_order,
)
from forecaster.models import MODELS

DATA_DIR = Path(os.environ.get("FORECASTER_DATA_DIR", "data"))
DATA_FILE = DATA_DIR / "sample_sales.csv"

st.set_page_config(page_title="Demand Forecaster", layout="wide")
st.title("📈 AI E-commerce Demand Forecaster")
st.caption("Forecast demand, compare models and plan reorders — no more guessing how much stock to keep.")

df = load_sales_csv(DATA_FILE)
skus = list_skus(df)

tab_forecast, tab_backtest, tab_inventory = st.tabs(["Forecast", "Backtest", "Reorder plan"])

with tab_forecast:
    col1, col2, col3 = st.columns(3)
    sku = col1.selectbox("SKU", skus)
    horizon = col2.slider("Forecast horizon (days)", 7, 60, 14)
    model = col3.selectbox("Model", ["auto", "seasonal_naive", "moving_average", "holt", "holt_winters", "ensemble"])
    series = series_for_sku(df, sku)
    result = forecast_with(series, horizon, model)

    col1, col2, col3 = st.columns(3)
    col1.metric("Model used", result.model)
    col2.metric("Forecast total", f"{sum(result.values):.0f} units")
    col3.metric("Avg / day", f"{sum(result.values) / horizon:.1f} units")

    history = pd.DataFrame({"units": series.iloc[-60:]})
    forecast_df = pd.DataFrame(
        {"units": result.values},
        index=pd.to_datetime(result.dates),
    )
    combined = pd.concat(
        [history.rename(columns={"units": "History"}), forecast_df.rename(columns={"units": "Forecast"})],
        axis=1,
    )
    st.subheader("History (last 60 days) vs forecast")
    st.line_chart(combined)

    st.subheader("Forecasted daily demand")
    st.dataframe(
        pd.DataFrame({"date": result.dates, "units": [round(v, 1) for v in result.values]}),
        use_container_width=True,
        hide_index=True,
    )

with tab_backtest:
    sku = st.selectbox("SKU ", skus, key="bt-sku")
    horizon = st.slider("Backtest horizon (days)", 7, 28, 14, key="bt-horizon")
    folds = st.slider("Folds", 1, 4, 2, key="bt-folds")
    series = series_for_sku(df, sku)
    results = backtest(series, MODELS, horizon=horizon, folds=folds)
    rows = [
        {"model": name, "MAE": round(m["mae"], 2), "RMSE": round(m["rmse"], 2), "sMAPE %": round(m["smape"], 1)}
        for name, m in sorted(results.items(), key=lambda kv: kv[1]["mae"])
    ]
    st.subheader("Model accuracy — lower MAE is better")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Rolling-origin backtest: each model is trained on history and scored on the following days, as a seller would re-forecast every two weeks.")

with tab_inventory:
    sku = st.selectbox("SKU  ", skus, key="inv-sku")
    col1, col2, col3 = st.columns(3)
    on_hand = col1.number_input("Units on hand", min_value=0, value=40)
    lead_time = col2.number_input("Supplier lead time (days)", min_value=1, value=7)
    service_z = col3.selectbox("Service level", [("90% (z=1.28)", 1.28), ("95% (z=1.65)", 1.65), ("99% (z=2.33)", 2.33)], format_func=lambda x: x[0])[1]
    series = series_for_sku(df, sku)
    result = forecast_with(series, 14, "ensemble")
    suggestion = suggest_order(sku, series, result.values, on_hand, lead_time, service_z)
    d = suggestion.to_dict()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg daily demand", f"{d['avg_daily_demand']:.1f}")
    col2.metric("Reorder point", f"{d['reorder_point']:.0f} units")
    col3.metric("Safety stock", f"{d['safety_stock']:.0f} units")
    col4.metric("Suggested order", f"{d['suggested_qty']} units")
    if d["reorder_now"]:
        st.warning(f"⚠️ Stock ({on_hand}) is at or below the reorder point ({d['reorder_point']:.0f}) — order {d['suggested_qty']} units now.")
    else:
        st.success(f"✅ Stock is fine for now. Order again when it falls to {d['reorder_point']:.0f} units.")
