from __future__ import annotations

import numpy as np
import pandas as pd


def build_product_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    by = [c for c in ["product", "product_description_std", "product_code_std", "product_group"] if c in df.columns]
    if "product" not in df.columns:
        raise ValueError("Expected 'product' column.")

    out = (
        df.groupby(by, dropna=False)
        .agg(
            revenue=("cy_dollars", "sum"),
            quantity=("cy_qty", "sum"),
            forecast_quantity=("fcst_qty", "sum"),
            prior_year_quantity=("py_qty", "sum"),
        )
        .reset_index()
    )

    out["forecast_accuracy_qty"] = np.where(out["quantity"].abs() > 0, 1 - (out["quantity"] - out["forecast_quantity"]).abs() / out["quantity"].abs(), np.nan)
    out["growth_vs_py_qty"] = np.where(out["prior_year_quantity"].abs() > 0, (out["quantity"] - out["prior_year_quantity"]) / out["prior_year_quantity"], np.nan)
    out = out.sort_values("revenue", ascending=False)
    return out


def top_bottom_products(product_kpis: pd.DataFrame, k: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    top = product_kpis.head(k).copy()
    bottom = product_kpis.tail(k).sort_values("revenue", ascending=True).copy()
    return top, bottom

