from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, add_time_features


def filter_history(
    df: pd.DataFrame,
    product_name: str = "All",
    category: str = "All",
    platform: str = "All",
    location: str = "All",
) -> pd.DataFrame:
    out = df.copy()
    filters = {
        "product_name": product_name,
        "category": category,
        "platform": platform,
        "location": location,
    }
    for col, value in filters.items():
        if value != "All":
            out = out[out[col] == value]
    return out


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "units_sold", "revenue", "units_returned", "price", "discount"])
    return (
        df.groupby("date", as_index=False)
        .agg(
            units_sold=("units_sold", "sum"),
            revenue=("revenue", "sum"),
            units_returned=("units_returned", "sum"),
            price=("price", "mean"),
            discount=("discount", "mean"),
        )
        .sort_values("date")
    )


def _make_future_base_rows(history: pd.DataFrame) -> pd.DataFrame:
    latest = history.sort_values("date").groupby("product_name", as_index=False).tail(1)
    return latest[["product_name", "category", "platform", "location", "price", "discount", "units_returned"]].copy()


def forecast_future(
    model,
    raw_df: pd.DataFrame,
    weeks: int,
    product_name: str = "All",
    category: str = "All",
    platform: str = "All",
    location: str = "All",
    price_change_pct: float = 0.0,
    discount_change_pct_points: float = 0.0,
    returns_change_pct: float = 0.0,
) -> pd.DataFrame:
    history = filter_history(raw_df, product_name, category, platform, location)
    if history.empty:
        return pd.DataFrame()

    base_rows = _make_future_base_rows(history)
    last_date = raw_df["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=weeks, freq="W-MON")
    product_histories = {
        product: list(raw_df.loc[raw_df["product_name"] == product].sort_values("date")["units_sold"].astype(float))
        for product in base_rows["product_name"].unique()
    }
    return_rates = (
        raw_df.assign(return_rate=lambda x: x["units_returned"] / x["units_sold"].replace(0, np.nan))
        .groupby("product_name")["return_rate"]
        .last()
        .fillna(0.0)
        .to_dict()
    )

    predictions = []
    for date in future_dates:
        step_rows = []
        for _, row in base_rows.iterrows():
            product = row["product_name"]
            hist = product_histories[product]
            lag_1 = hist[-1]
            lag_4 = hist[-4] if len(hist) >= 4 else np.mean(hist)
            lag_12 = hist[-12] if len(hist) >= 12 else np.mean(hist)
            feature_row = {
                "date": date,
                "product_name": row["product_name"],
                "category": row["category"],
                "platform": row["platform"],
                "location": row["location"],
                "price": max(float(row["price"]) * (1 + price_change_pct / 100.0), 0.01),
                "discount": min(max(float(row["discount"]) + discount_change_pct_points / 100.0, 0.0), 0.95),
                "units_returned": max(float(row["units_returned"]) * (1 + returns_change_pct / 100.0), 0.0),
                "lag_1": lag_1,
                "lag_4": lag_4,
                "lag_12": lag_12,
                "rolling_mean_4": float(np.mean(hist[-4:])),
                "rolling_mean_12": float(np.mean(hist[-12:])),
                "return_rate_lag_1": float(return_rates.get(product, 0.0)),
            }
            step_rows.append(feature_row)

        step_df = add_time_features(pd.DataFrame(step_rows))
        step_df = step_df[FEATURE_COLUMNS + ["date"]]
        yhat = np.clip(model.predict(step_df[FEATURE_COLUMNS]), 0, None)
        step_df["forecast_units"] = yhat
        step_df["forecast_revenue"] = step_df["forecast_units"] * step_df["price"] * (1 - step_df["discount"])
        predictions.append(step_df)
        for product, pred in zip(step_df["product_name"], yhat):
            product_histories[product].append(float(pred))

    return pd.concat(predictions, ignore_index=True)
