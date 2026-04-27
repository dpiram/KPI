from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataQualityReport:
    summary: pd.DataFrame
    nulls_by_column: pd.DataFrame


def _count_negative(df: pd.DataFrame) -> int:
    neg = 0
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            neg += int((df[c] < 0).sum())
    return int(neg)


def validate_data_quality(fact: pd.DataFrame) -> DataQualityReport:
    row_count = len(fact)
    col_count = fact.shape[1]
    nulls = fact.isna().sum().sort_values(ascending=False)
    duplicate_count = int(fact.duplicated().sum())

    invalid_year_period = 0
    if "year_period" in fact.columns:
        s = fact["year_period"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        invalid_year_period = int((~s.str.match(r"^\d{4}$", na=False)).sum())

    missing_lookup_match = 0
    for c in ["parent_lookup", "product_code_lkp", "product_description_lkp", "description_lkp"]:
        if c in fact.columns:
            missing_lookup_match += int((fact[c].astype("string").str.len() == 0).sum())

    negative_value_count = _count_negative(fact)
    zero_quantity_count = int((fact.get("sumquantity", pd.Series([np.nan] * row_count)) == 0).sum()) if row_count else 0

    summary = pd.DataFrame(
        [
            ("row_count", row_count),
            ("column_count", col_count),
            ("null_cells_total", int(nulls.sum())),
            ("duplicate_row_count", duplicate_count),
            ("invalid_year_period_count", invalid_year_period),
            ("missing_lookup_match_count", int(missing_lookup_match)),
            ("negative_value_count", int(negative_value_count)),
            ("zero_quantity_count", int(zero_quantity_count)),
        ],
        columns=["metric", "value"],
    )

    nulls_by_column = nulls.reset_index()
    nulls_by_column.columns = ["column", "null_count"]

    return DataQualityReport(summary=summary, nulls_by_column=nulls_by_column)

