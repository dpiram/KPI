from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ATTRIBUTE_ALIASES


def to_wide_measures(fact: pd.DataFrame) -> pd.DataFrame:
    """
    Capacitymodel stores measures in rows via an `attribute` column.
    This converts it to one row per business grain with measure columns.
    """
    df = fact.copy()
    if "attribute" not in df.columns:
        raise ValueError("Expected column 'attribute' in fact table.")

    df["attribute_norm"] = (
        df["attribute"]
        .astype("string")
        .str.strip()
        .str.lower()
    )
    df["measure_key"] = df["attribute_norm"].map(ATTRIBUTE_ALIASES).fillna(df["attribute_norm"])

    # value columns: prefer sumvalue_000s for dollars and sumquantity for qty
    # We'll keep both and pick based on measure name.
    if "sumvalue_000s" not in df.columns or "sumquantity" not in df.columns:
        raise ValueError("Expected numeric columns 'sumvalue_000s' and 'sumquantity'.")

    df["measure_value"] = np.where(
        df["measure_key"].str.contains("dollars", na=False),
        pd.to_numeric(df["sumvalue_000s"], errors="coerce"),
        pd.to_numeric(df["sumquantity"], errors="coerce"),
    )

    # Use a minimal, stable grain and a groupby/unstack with dropna=False.
    # pivot_table can drop rows when group keys contain missing values; for large/real-world datasets,
    # it's safer to explicitly preserve NA groups.
    dims = [c for c in ["year_period", "year", "month", "year_month", "period_date", "parent_std", "customer", "customer_number", "product", "product_group"] if c in df.columns]

    grouped = (
        df.groupby(dims + ["measure_key"], dropna=False)["measure_value"]
        .sum()
        .unstack("measure_key")
        .reset_index()
    )
    wide = grouped.copy()
    wide.columns = [c if isinstance(c, str) else str(c) for c in wide.columns]

    for c in [
        "prev_fcst_dollars",
        "prev_fcst_qty",
        "fcst_dollars",
        "fcst_qty",
        "cy_dollars",
        "cy_qty",
        "py_dollars",
        "py_qty",
    ]:
        if c not in wide.columns:
            wide[c] = np.nan

    wide["var_cy_vs_fcst_qty"] = wide["cy_qty"] - wide["fcst_qty"]
    wide["var_cy_vs_py_qty"] = wide["cy_qty"] - wide["py_qty"]
    wide["var_cy_vs_fcst_dollars"] = wide["cy_dollars"] - wide["fcst_dollars"]
    wide["var_cy_vs_py_dollars"] = wide["cy_dollars"] - wide["py_dollars"]

    wide["var_pct_cy_vs_fcst_qty"] = np.where(wide["fcst_qty"].abs() > 0, wide["var_cy_vs_fcst_qty"] / wide["fcst_qty"], np.nan)
    wide["var_pct_cy_vs_py_qty"] = np.where(wide["py_qty"].abs() > 0, wide["var_cy_vs_py_qty"] / wide["py_qty"], np.nan)
    wide["var_pct_cy_vs_fcst_dollars"] = np.where(wide["fcst_dollars"].abs() > 0, wide["var_cy_vs_fcst_dollars"] / wide["fcst_dollars"], np.nan)
    wide["var_pct_cy_vs_py_dollars"] = np.where(wide["py_dollars"].abs() > 0, wide["var_cy_vs_py_dollars"] / wide["py_dollars"], np.nan)

    return wide

