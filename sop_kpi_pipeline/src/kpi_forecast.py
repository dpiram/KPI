from __future__ import annotations

import numpy as np
import pandas as pd


def build_forecast_kpis(wide: pd.DataFrame) -> pd.DataFrame:
    df = wide.copy()
    if "year_month" not in df.columns:
        raise ValueError("Expected 'year_month' column.")

    out = (
        df.groupby(["year_month"], dropna=False)
        .agg(
            prev_forecast_dollars=("prev_fcst_dollars", "sum"),
            prev_forecast_qty=("prev_fcst_qty", "sum"),
            forecast_dollars=("fcst_dollars", "sum"),
            forecast_qty=("fcst_qty", "sum"),
            actual_dollars=("cy_dollars", "sum"),
            actual_qty=("cy_qty", "sum"),
            prior_year_dollars=("py_dollars", "sum"),
            prior_year_qty=("py_qty", "sum"),
        )
        .reset_index()
        .sort_values("year_month")
    )

    out["forecast_error_qty"] = out["actual_qty"] - out["forecast_qty"]
    out["forecast_bias_qty"] = np.where(out["forecast_qty"].abs() > 0, out["forecast_error_qty"] / out["forecast_qty"], np.nan)
    out["forecast_accuracy_qty"] = np.where(out["actual_qty"].abs() > 0, 1 - out["forecast_error_qty"].abs() / out["actual_qty"].abs(), np.nan)

    out["actual_vs_forecast_var_qty"] = out["actual_qty"] - out["forecast_qty"]
    out["prior_year_vs_current_var_qty"] = out["actual_qty"] - out["prior_year_qty"]

    out["actual_vs_forecast_var_dollars"] = out["actual_dollars"] - out["forecast_dollars"]
    out["prior_year_vs_current_var_dollars"] = out["actual_dollars"] - out["prior_year_dollars"]

    return out

