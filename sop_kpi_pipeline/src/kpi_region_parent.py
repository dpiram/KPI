from __future__ import annotations

import numpy as np
import pandas as pd


def build_parent_region_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    parent_col = "parent_std" if "parent_std" in df.columns else ("parent" if "parent" in df.columns else None)
    if parent_col is None:
        raise ValueError("Expected 'parent_std' or 'parent' column.")

    out = (
        df.groupby([parent_col], dropna=False)
        .agg(
            revenue=("cy_dollars", "sum"),
            quantity=("cy_qty", "sum"),
            forecast_revenue=("fcst_dollars", "sum"),
            forecast_quantity=("fcst_qty", "sum"),
            prior_year_revenue=("py_dollars", "sum"),
            prior_year_quantity=("py_qty", "sum"),
        )
        .reset_index()
        .rename(columns={parent_col: "parent_group"})
    )

    out["var_cy_vs_fcst_qty"] = out["quantity"] - out["forecast_quantity"]
    out["yoy_growth_revenue"] = np.where(out["prior_year_revenue"].abs() > 0, (out["revenue"] - out["prior_year_revenue"]) / out["prior_year_revenue"], np.nan)
    out = out.sort_values("revenue", ascending=False)
    return out


def top_bottom_parents(parent_kpis: pd.DataFrame, k: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    top = parent_kpis.head(k).copy()
    bottom = parent_kpis.tail(k).sort_values("revenue", ascending=True).copy()
    return top, bottom

