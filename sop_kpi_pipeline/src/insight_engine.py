from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def _fmt_currency_000s(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"${x:,.2f}k"


def _fmt_number(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x:,.2f}"


def _fmt_pct(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x*100:,.2f}%"


def generate_top_weakest_notes(df: pd.DataFrame, name_col: str, metric_col: str, currency_000s: bool = True) -> List[str]:
    if df is None or len(df) == 0 or name_col not in df.columns or metric_col not in df.columns:
        return ["Not enough data to generate insights."]
    best = df.sort_values(metric_col, ascending=False).iloc[0]
    worst = df.sort_values(metric_col, ascending=True).iloc[0]
    fmt = _fmt_currency_000s if currency_000s else _fmt_number
    return [
        f"Top performer is {best[name_col]} with {metric_col} of {fmt(float(best[metric_col]))}.",
        f"Weakest performer is {worst[name_col]} with {metric_col} of {fmt(float(worst[metric_col]))}.",
    ]


def business_suggestions(forecast_kpis: pd.DataFrame | None, customer_kpis: pd.DataFrame | None, product_kpis: pd.DataFrame | None) -> pd.DataFrame:
    suggestions: list[tuple[str, str]] = []

    if forecast_kpis is not None and "forecast_accuracy_qty" in forecast_kpis.columns and len(forecast_kpis) > 0:
        acc = float(forecast_kpis["forecast_accuracy_qty"].mean(skipna=True))
        if not np.isnan(acc) and acc < 0.85:
            suggestions.append(("Low forecast accuracy", f"Forecast accuracy averages {_fmt_pct(acc)}. Review demand planning assumptions and bias drivers."))

    if customer_kpis is not None and "revenue" in customer_kpis.columns and len(customer_kpis) > 0:
        bottom = customer_kpis.sort_values("revenue", ascending=True).head(5)
        if "customer" in bottom.columns:
            suggestions.append(("Weak customers", f"Investigate low-performing customers: {', '.join(bottom['customer'].astype(str).tolist())} (pricing, service levels, mix)."))

    if product_kpis is not None and "revenue" in product_kpis.columns and len(product_kpis) > 0:
        bottom = product_kpis.sort_values("revenue", ascending=True).head(5)
        if "product" in bottom.columns:
            suggestions.append(("Weak products", f"Review weak products: {', '.join(bottom['product'].astype(str).tolist())} (inventory, capacity allocation, and product mix)."))

    if not suggestions:
        suggestions.append(("General", "Monitor variance vs forecast and prior year; adjust pricing, inventory, and capacity allocation where gaps persist."))

    return pd.DataFrame(suggestions, columns=["theme", "suggestion"])

