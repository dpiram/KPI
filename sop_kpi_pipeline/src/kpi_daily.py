from __future__ import annotations

import numpy as np
import pandas as pd


def build_daily_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    """
    If there is no true daily date, simulate a daily date as period_date (first of month).
    """
    df = wide.copy()
    if "period_date" not in df.columns:
        raise ValueError("Expected 'period_date' column.")

    df["daily_date"] = pd.to_datetime(df["period_date"], errors="coerce")

    gcols = [c for c in ["daily_date"] if c in df.columns]
    out = (
        df.groupby(gcols, dropna=False)
        .agg(
            total_sales_value=("cy_dollars", "sum"),
            total_quantity=("cy_qty", "sum"),
            forecast_quantity=("fcst_qty", "sum"),
            current_year_quantity=("cy_qty", "sum"),
            prior_year_quantity=("py_qty", "sum"),
            customer_count=("customer", pd.Series.nunique) if "customer" in df.columns else ("cy_qty", "size"),
            product_count=("product", pd.Series.nunique) if "product" in df.columns else ("cy_qty", "size"),
        )
        .reset_index()
    )

    out["average_selling_value"] = np.where(out["total_quantity"].abs() > 0, out["total_sales_value"] / out["total_quantity"], np.nan)
    out["variance_from_forecast"] = out["current_year_quantity"] - out["forecast_quantity"]
    out["variance_from_prior_year"] = out["current_year_quantity"] - out["prior_year_quantity"]
    return out.sort_values("daily_date")

