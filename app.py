from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import load_sales_data, summarize_data
from src.forecasting import aggregate_weekly, filter_history, forecast_future
from src.modeling import load_model, train_final_model


st.set_page_config(page_title="Supplement Sales Forecasting", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_sales_data()


@st.cache_resource
def get_model():
    model = load_model()
    if model is None:
        model, _ = train_final_model(get_data())
    return model


def option_list(values):
    return ["All"] + sorted(values)


raw_df = get_data()
model = get_model()
summary = summarize_data(raw_df)

st.title("Promotion-Aware Supplement Sales Forecasting")

with st.sidebar:
    st.header("Filters")
    product = st.selectbox("Product", option_list(raw_df["product_name"].unique()))
    category_values = raw_df["category"].unique() if product == "All" else raw_df.loc[raw_df["product_name"] == product, "category"].unique()
    category = st.selectbox("Category", option_list(category_values))
    platform = st.selectbox("Platform", option_list(raw_df["platform"].unique()))
    location = st.selectbox("Location", option_list(raw_df["location"].unique()))

    st.header("Forecast")
    weeks = st.slider("Future weeks", 4, 26, 12, 1)
    price_change = st.slider("Price change (%)", -30, 30, 0, 1)
    discount_change = st.slider("Discount change (percentage points)", -20, 30, 0, 1)
    returns_change = st.slider("Returns change (%)", -50, 100, 0, 5)

filtered = filter_history(raw_df, product, category, platform, location)
weekly_history = aggregate_weekly(filtered)

top_cols = st.columns(5)
top_cols[0].metric("Rows", f"{len(filtered):,}")
top_cols[1].metric("Products", filtered["product_name"].nunique() if not filtered.empty else 0)
top_cols[2].metric("Platforms", filtered["platform"].nunique() if not filtered.empty else 0)
top_cols[3].metric("Locations", filtered["location"].nunique() if not filtered.empty else 0)
top_cols[4].metric("Dataset", f"{summary['start_date']} to {summary['end_date']}")

future_df = forecast_future(
    model=model,
    raw_df=raw_df,
    weeks=weeks,
    product_name=product,
    category=category,
    platform=platform,
    location=location,
    price_change_pct=price_change,
    discount_change_pct_points=discount_change,
    returns_change_pct=returns_change,
)

if filtered.empty or future_df.empty:
    st.warning("No rows match the current filters.")
else:
    weekly_forecast = (
        future_df.groupby("date", as_index=False)
        .agg(forecast_units=("forecast_units", "sum"), forecast_revenue=("forecast_revenue", "sum"))
        .sort_values("date")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weekly_history["date"],
            y=weekly_history["units_sold"],
            mode="lines+markers",
            name="Historical units",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly_forecast["date"],
            y=weekly_forecast["forecast_units"],
            mode="lines+markers",
            name="Forecast units",
        )
    )
    fig.update_layout(
        height=440,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Week",
        yaxis_title="Units sold",
        legend_orientation="h",
    )
    st.plotly_chart(fig, use_container_width=True)

    metric_cols = st.columns(3)
    metric_cols[0].metric("Forecast units", f"{weekly_forecast['forecast_units'].sum():,.0f}")
    metric_cols[1].metric("Forecast revenue", f"${weekly_forecast['forecast_revenue'].sum():,.0f}")
    metric_cols[2].metric("Avg weekly units", f"{weekly_forecast['forecast_units'].mean():,.1f}")

    tab_forecast, tab_backtest, tab_data = st.tabs(["Forecast table", "Backtesting", "Filtered data"])

    with tab_forecast:
        display_forecast = weekly_forecast.copy()
        display_forecast["date"] = display_forecast["date"].dt.date
        st.dataframe(display_forecast, use_container_width=True, hide_index=True)

    with tab_backtest:
        metrics_path = Path("models/metrics.json")
        backtest_path = Path("models/rolling_backtest.csv")
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            holdout = metrics["holdout"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Holdout MAE", f"{holdout['mae']:.2f}")
            c2.metric("Holdout MAPE", f"{holdout['mape']:.2f}%")
            c3.metric("Model", metrics["model_type"])
        if backtest_path.exists():
            st.dataframe(pd.read_csv(backtest_path), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python train.py` to generate rolling backtest results.")

    with tab_data:
        show = filtered.sort_values("date", ascending=False).copy()
        show["date"] = show["date"].dt.date
        st.dataframe(show, use_container_width=True, hide_index=True)
