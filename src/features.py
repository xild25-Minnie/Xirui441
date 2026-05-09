from __future__ import annotations

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = ["product_name", "category", "platform", "location"]
NUMERIC_FEATURES = [
    "price",
    "discount",
    "units_returned",
    "year",
    "month",
    "quarter",
    "weekofyear",
    "week_sin",
    "week_cos",
    "month_sin",
    "month_cos",
    "trend_week",
    "lag_1",
    "lag_4",
    "lag_12",
    "rolling_mean_4",
    "rolling_mean_12",
    "return_rate_lag_1",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "units_sold"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    iso = out["date"].dt.isocalendar()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["weekofyear"] = iso.week.astype(int)
    out["week_sin"] = np.sin(2 * np.pi * out["weekofyear"] / 52.0)
    out["week_cos"] = np.cos(2 * np.pi * out["weekofyear"] / 52.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    first_week = out["date"].min()
    out["trend_week"] = ((out["date"] - first_week).dt.days // 7).astype(int)
    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["product_name", "date"]).copy()
    grouped = out.groupby("product_name", sort=False)
    out["lag_1"] = grouped["units_sold"].shift(1)
    out["lag_4"] = grouped["units_sold"].shift(4)
    out["lag_12"] = grouped["units_sold"].shift(12)
    out["rolling_mean_4"] = grouped["units_sold"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    out["rolling_mean_12"] = grouped["units_sold"].transform(
        lambda s: s.shift(1).rolling(12, min_periods=1).mean()
    )
    out["return_rate"] = out["units_returned"] / out["units_sold"].replace(0, np.nan)
    out["return_rate_lag_1"] = grouped["return_rate"].shift(1)
    return out


def build_features(df: pd.DataFrame, drop_missing_lags: bool = True) -> pd.DataFrame:
    out = add_time_features(df)
    out = add_lag_features(out)
    lag_cols = ["lag_1", "lag_4", "lag_12", "rolling_mean_4", "rolling_mean_12", "return_rate_lag_1"]
    if drop_missing_lags:
        out = out.dropna(subset=lag_cols).reset_index(drop=True)
    else:
        for col in lag_cols:
            out[col] = out[col].fillna(out[col].median())
    return out
