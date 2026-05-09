from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/Supplement_Sales_Weekly_Expanded.csv")

COLUMN_MAP = {
    "Date": "date",
    "Product Name": "product_name",
    "Category": "category",
    "Units Sold": "units_sold",
    "Price": "price",
    "Revenue": "revenue",
    "Discount": "discount",
    "Units Returned": "units_returned",
    "Location": "location",
    "Platform": "platform",
}


def load_sales_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and normalize the supplement weekly sales dataset."""
    df = pd.read_csv(path)
    df = df.rename(columns=COLUMN_MAP)
    df["date"] = pd.to_datetime(df["date"])

    numeric_cols = ["units_sold", "price", "revenue", "discount", "units_returned"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["product_name", "date"]).reset_index(drop=True)
    df["series_id"] = (
        df["product_name"]
        + " | "
        + df["category"]
        + " | "
        + df["platform"]
        + " | "
        + df["location"]
    )
    return df


def summarize_data(df: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(df),
        "start_date": df["date"].min().date().isoformat(),
        "end_date": df["date"].max().date().isoformat(),
        "products": df["product_name"].nunique(),
        "categories": df["category"].nunique(),
        "platforms": df["platform"].nunique(),
        "locations": df["location"].nunique(),
    }
