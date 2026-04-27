from __future__ import annotations

import numpy as np
import pandas as pd


def build_yearly_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    if "year" not in df.columns:
        raise ValueError("Expected 'year' column.")

    out = (
        df.groupby(["year"], dropna=False)
        .agg(
            yearly_revenue=("cy_dollars", "sum"),
            yearly_quantity=("cy_qty", "sum"),
            yearly_forecast_revenue=("fcst_dollars", "sum"),
            yearly_forecast_quantity=("fcst_qty", "sum"),
            prior_year_revenue=("py_dollars", "sum"),
            prior_year_quantity=("py_qty", "sum"),
        )
        .reset_index()
        .sort_values("year")
    )

    out["yoy_growth_revenue"] = np.where(out["prior_year_revenue"].abs() > 0, (out["yearly_revenue"] - out["prior_year_revenue"]) / out["prior_year_revenue"], np.nan)
    out["yoy_growth_quantity"] = np.where(out["prior_year_quantity"].abs() > 0, (out["yearly_quantity"] - out["prior_year_quantity"]) / out["prior_year_quantity"], np.nan)

    out["forecast_accuracy_qty"] = np.where(out["yearly_quantity"].abs() > 0, 1 - (out["yearly_quantity"] - out["yearly_forecast_quantity"]).abs() / out["yearly_quantity"].abs(), np.nan)
    out["variance_pct_qty"] = np.where(out["yearly_forecast_quantity"].abs() > 0, (out["yearly_quantity"] - out["yearly_forecast_quantity"]) / out["yearly_forecast_quantity"], np.nan)

    # best/weakest by revenue
    if len(out) > 0:
        best_year = out.loc[out["yearly_revenue"].idxmax(), "year"]
        weakest_year = out.loc[out["yearly_revenue"].idxmin(), "year"]
    else:
        best_year = np.nan
        weakest_year = np.nan
    out["best_performing_year"] = best_year
    out["weakest_performing_year"] = weakest_year

    return out

