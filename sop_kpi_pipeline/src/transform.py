from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TransformOutputs:
    clean_capacity_model: pd.DataFrame
    parent_lookup: pd.DataFrame
    product_lookup: pd.DataFrame
    fact_table: pd.DataFrame


def _safe_str(s: object) -> str:
    if pd.isna(s):
        return ""
    return str(s).strip()


def parse_year_period(val: object) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Converts year_period like 2607 into:
      - year: 2026
      - month: 7
      - year_month: "2026-07"
      - period_date: Timestamp("2026-07-01")
    Returns 4 pandas Series aligned to input.
    """
    ser = pd.Series(val)
    s = ser.astype("string").str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    digits = s.str.extract(r"^(\d{4})$")[0]
    yy = digits.str.slice(0, 2)
    mm = digits.str.slice(2, 4)
    year = pd.to_numeric(yy, errors="coerce").add(2000)
    month = pd.to_numeric(mm, errors="coerce")
    year_month = year.astype("Int64").astype("string") + "-" + month.astype("Int64").astype("string").str.zfill(2)
    period_date = pd.to_datetime(
        year.astype("Int64").astype("string") + "-" + month.astype("Int64").astype("string").str.zfill(2) + "-01",
        errors="coerce",
    )
    return year, month, year_month, period_date


def clean_base(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    # normalize whitespace in object columns
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].map(_safe_str)
    return df


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def transform(
    sheets: Dict[str, pd.DataFrame],
    detected: Dict[str, str],
    processed_dir: Path,
) -> TransformOutputs:
    processed_dir.mkdir(parents=True, exist_ok=True)

    cap = clean_base(sheets[detected["fact_capacity"]])
    parent = clean_base(sheets[detected["parent_lookup"]])
    prod = clean_base(sheets[detected["product_lookup"]])

    # Rename key columns to stable names using fuzzy candidate lists (based on observed Excel headers)
    rename_map = {}
    col_attribute = _find_col(cap, ["sales_for_sandop_attribute", "sales_for_s_op_attribute", "sales_for_sop_attribute"])
    col_year_period = _find_col(
        cap,
        ["sales_for_sandop_adjusted_year_period", "sales_for_s_op_adjusted_year_period", "sales_for_sop_adjusted_year_period"],
    )
    col_parent = _find_col(cap, ["sales_for_sandp_parent", "sales_for_sandop_parent", "sales_for_sop_parent"])
    col_customer = _find_col(cap, ["sales_for_sandp_customer", "sales_for_sop_customer"])
    col_customer_number = _find_col(cap, ["sales_for_sandp_customer_number", "sales_for_sop_customer_number"])
    col_product = _find_col(cap, ["sales_for_sandp_product", "sales_for_sop_product"])
    col_product_desc = _find_col(cap, ["sales_for_sandp_product_description", "sales_for_sop_product_description"])
    col_description = _find_col(cap, ["sales_for_sandp_description", "sales_for_sop_description"])
    col_product_code = _find_col(cap, ["sales_for_sandp_product_code", "sales_for_sop_product_code"])
    col_product_group = _find_col(cap, ["sales_for_sandp_product_group", "sales_for_sop_product_group"])

    if col_attribute:
        rename_map[col_attribute] = "attribute"
    if col_year_period:
        rename_map[col_year_period] = "year_period"
    if col_parent:
        rename_map[col_parent] = "parent"
    if col_customer:
        rename_map[col_customer] = "customer"
    if col_customer_number:
        rename_map[col_customer_number] = "customer_number"
    if col_product:
        rename_map[col_product] = "product"
    if col_product_desc:
        rename_map[col_product_desc] = "product_description"
    if col_description:
        rename_map[col_description] = "description"
    if col_product_code:
        rename_map[col_product_code] = "product_code"
    if col_product_group:
        rename_map[col_product_group] = "product_group"

    cap = cap.rename(columns=rename_map)

    if "year_period" in cap.columns:
        year, month, year_month, period_date = parse_year_period(cap["year_period"])
        cap["year"] = year
        cap["month"] = month
        cap["year_month"] = year_month
        cap["period_date"] = period_date

    # Parent lookup normalization
    parent_rename = {
        _find_col(parent, ["sales_for_sandop_custom", "sales_for_s_op_custom", "sales_for_sop_custom"]): "custom",
        _find_col(parent, ["sales_for_sandop_parent", "sales_for_s_op_parent", "sales_for_sop_parent"]): "parent_lookup",
    }
    parent_rename = {k: v for k, v in parent_rename.items() if k is not None}
    parent = parent.rename(columns=parent_rename)
    parent = parent[[c for c in ["custom", "parent_lookup"] if c in parent.columns]].drop_duplicates()

    # Product lookup normalization
    prod_rename = {
        _find_col(prod, ["sales_for_sandop_product", "sales_for_s_op_product", "sales_for_sop_product"]): "product",
        _find_col(prod, ["sales_for_sandop_product_description", "sales_for_sop_product_description"]): "product_description",
        _find_col(prod, ["sales_for_sandop_description", "sales_for_sop_description"]): "description",
        _find_col(prod, ["sales_for_sandop_product_code", "sales_for_sop_product_code"]): "product_code",
    }
    prod_rename = {k: v for k, v in prod_rename.items() if k is not None}
    prod = prod.rename(columns=prod_rename)
    prod = prod[[c for c in ["product", "product_description", "description", "product_code"] if c in prod.columns]].drop_duplicates()

    # Merge in lookups to create clean fact table
    fact = cap.copy()
    merge_notes = {}

    if "parent" in fact.columns and "custom" in parent.columns:
        fact = fact.merge(parent, how="left", left_on="parent", right_on="custom", indicator="__parent_merge")
        merge_notes["parent_missing_lookup"] = int((fact["__parent_merge"] == "left_only").sum())
        if "parent_lookup" in fact.columns:
            fact["parent_std"] = np.where(
                fact["parent_lookup"].astype("string").str.len() > 0,
                fact["parent_lookup"],
                fact["parent"],
            )
        else:
            fact["parent_std"] = fact["parent"]
        fact = fact.drop(columns=[c for c in ["custom", "__parent_merge"] if c in fact.columns])
    else:
        fact["parent_std"] = fact.get("parent", "")
        merge_notes["parent_missing_lookup"] = 0

    if "product" in fact.columns and "product" in prod.columns:
        fact = fact.merge(prod, how="left", on="product", indicator="__product_merge", suffixes=("", "_lkp"))
        merge_notes["product_missing_lookup"] = int((fact["__product_merge"] == "left_only").sum())
        # prefer lookup description/code when available
        if "product_code_lkp" in fact.columns:
            has_code = fact["product_code_lkp"].astype("string").fillna("").str.len() > 0
            fact["product_code_std"] = np.where(has_code, fact["product_code_lkp"], fact.get("product_code", ""))
        else:
            fact["product_code_std"] = fact.get("product_code", "")
        if "product_description_lkp" in fact.columns:
            has_desc = fact["product_description_lkp"].astype("string").fillna("").str.len() > 0
            fact["product_description_std"] = np.where(
                has_desc,
                fact["product_description_lkp"],
                fact.get("product_description", ""),
            )
        else:
            fact["product_description_std"] = fact.get("product_description", "")
        if "description_lkp" in fact.columns:
            has_d = fact["description_lkp"].astype("string").fillna("").str.len() > 0
            fact["description_std"] = np.where(has_d, fact["description_lkp"], fact.get("description", ""))
        else:
            fact["description_std"] = fact.get("description", "")
        fact = fact.drop(columns=[c for c in ["__product_merge"] if c in fact.columns])
    else:
        fact["product_code_std"] = fact.get("product_code", "")
        fact["product_description_std"] = fact.get("product_description", "")
        fact["description_std"] = fact.get("description", "")
        merge_notes["product_missing_lookup"] = 0

    # Keep only the most useful fields but avoid hardcoding too much; retain numeric measures as-is
    # Save processed snapshots
    cap.to_csv(processed_dir / "clean_capacity_model.csv", index=False)
    parent.to_csv(processed_dir / "parent_lookup.csv", index=False)
    prod.to_csv(processed_dir / "product_lookup.csv", index=False)
    fact.to_csv(processed_dir / "clean_fact_table.csv", index=False)

    return TransformOutputs(
        clean_capacity_model=cap,
        parent_lookup=parent,
        product_lookup=prod,
        fact_table=fact,
    )

