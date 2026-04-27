from __future__ import annotations

import numpy as np
import pandas as pd


def build_monthly_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    if "year_month" not in df.columns:
        raise ValueError("Expected 'year_month' column.")

    out = (
        df.groupby(["year_month"], dropna=False)
        .agg(
            monthly_revenue=("cy_dollars", "sum"),
            monthly_quantity=("cy_qty", "sum"),
            monthly_forecast_dollars=("fcst_dollars", "sum"),
            monthly_forecast_quantity=("fcst_qty", "sum"),
            prior_year_revenue=("py_dollars", "sum"),
            prior_year_quantity=("py_qty", "sum"),
        )
        .reset_index()
        .sort_values("year_month")
    )

    out["var_cy_vs_fcst_qty"] = out["monthly_quantity"] - out["monthly_forecast_quantity"]
    out["var_cy_vs_py_qty"] = out["monthly_quantity"] - out["prior_year_quantity"]
    out["var_cy_vs_fcst_revenue"] = out["monthly_revenue"] - out["monthly_forecast_dollars"]
    out["var_cy_vs_py_revenue"] = out["monthly_revenue"] - out["prior_year_revenue"]

    out["mom_growth_revenue"] = out["monthly_revenue"].pct_change()
    out["mom_growth_quantity"] = out["monthly_quantity"].pct_change()

    return out


def top_bottom_by_month(
    wide: pd.DataFrame,
    by: str,
    k: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (top_k, bottom_k) by monthly revenue for each year_month.
    """
    df = wide.copy()
    if "year_month" not in df.columns:
        raise ValueError("Expected 'year_month'.")
    if by not in df.columns:
        raise ValueError(f"Expected '{by}' column.")

    g = (
        df.groupby(["year_month", by], dropna=False)
        .agg(revenue=("cy_dollars", "sum"), quantity=("cy_qty", "sum"))
        .reset_index()
    )

    ranked_desc = g.sort_values(["year_month", "revenue", "quantity"], ascending=[True, False, False]).copy()
    ranked_desc["rank"] = ranked_desc.groupby("year_month").cumcount() + 1
    top = ranked_desc[ranked_desc["rank"] <= k].copy()

    ranked_asc = g.sort_values(["year_month", "revenue", "quantity"], ascending=[True, True, True]).copy()
    ranked_asc["rank"] = ranked_asc.groupby("year_month").cumcount() + 1
    bottom = ranked_asc[ranked_asc["rank"] <= k].copy()

    return top, bottom

