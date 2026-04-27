from __future__ import annotations

import numpy as np
import pandas as pd


def build_customer_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    by = [c for c in ["customer", "customer_number"] if c in df.columns]
    if not by:
        raise ValueError("Expected at least one of: customer, customer_number")

    out = (
        df.groupby(by, dropna=False)
        .agg(
            revenue=("cy_dollars", "sum"),
            quantity=("cy_qty", "sum"),
            forecast_revenue=("fcst_dollars", "sum"),
            forecast_quantity=("fcst_qty", "sum"),
            prior_year_revenue=("py_dollars", "sum"),
            prior_year_quantity=("py_qty", "sum"),
        )
        .reset_index()
    )

    total_rev = out["revenue"].sum()
    out["contribution_pct"] = np.where(total_rev != 0, out["revenue"] / total_rev, np.nan)
    out["var_cy_vs_fcst_qty"] = out["quantity"] - out["forecast_quantity"]
    out["var_cy_vs_py_qty"] = out["quantity"] - out["prior_year_quantity"]
    out["forecast_accuracy_qty"] = np.where(out["quantity"].abs() > 0, 1 - (out["quantity"] - out["forecast_quantity"]).abs() / out["quantity"].abs(), np.nan)
    out = out.sort_values("revenue", ascending=False)

    return out


def top_bottom_customers(customer_kpis: pd.DataFrame, k: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    top = customer_kpis.head(k).copy()
    bottom = customer_kpis.tail(k).sort_values("revenue", ascending=True).copy()
    return top, bottom

