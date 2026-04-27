from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _kpi_cards(cards: List[tuple[str, float | str]], subtitle: str | None = None) -> str:
    parts = []
    if subtitle:
        parts.append(f"<div class='subtitle'>{subtitle}</div>")
    parts.append("<div class='kpi-row'>")
    for label, value in cards:
        parts.append(
            f"""<div class='kpi-card'>
  <div class='kpi-label'>{label}</div>
  <div class='kpi-value'>{value}</div>
</div>"""
        )
    parts.append("</div>")
    return "\n".join(parts)


def _wrap_html(title: str, body: str) -> str:
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial; margin: 24px; color:#111; }}
    h1 {{ margin: 0 0 8px 0; }}
    .subtitle {{ color:#444; margin: 0 0 16px 0; }}
    .kpi-row {{ display:flex; gap:12px; flex-wrap:wrap; margin: 16px 0 24px 0; }}
    .kpi-card {{ border:1px solid #e5e5e5; border-radius:12px; padding:12px 14px; min-width:180px; background:#fff; }}
    .kpi-label {{ font-size:12px; color:#555; }}
    .kpi-value {{ font-size:22px; font-weight:700; margin-top:6px; }}
    .grid {{ display:grid; grid-template-columns: 1fr; gap: 18px; }}
    .panel {{ border:1px solid #eee; border-radius:14px; padding:14px; background:#fff; }}
    .note {{ color:#444; font-size: 13px; margin-top: 8px; }}
    a {{ color:#0b57d0; text-decoration:none; }}
  </style>
  <script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
</head>
<body>
  {body}
</body>
</html>"""


def _fig_html(fig) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False)


def generate_monthly_dashboard(out_path: Path, monthly: pd.DataFrame, top_customers: pd.DataFrame, bottom_customers: pd.DataFrame) -> None:
    title = "Monthly S&OP KPI Dashboard"

    cards = [
        ("Total Revenue", f"{monthly['monthly_revenue'].sum():,.2f}k"),
        ("Total Quantity", f"{monthly['monthly_quantity'].sum():,.0f}"),
        ("Avg MoM Rev Growth", f"{monthly['mom_growth_revenue'].mean(skipna=True)*100:,.2f}%"),
    ]

    fig_rev = px.line(monthly, x="year_month", y="monthly_revenue", title="Monthly Revenue (000s)")
    fig_qty = px.bar(monthly, x="year_month", y="monthly_quantity", title="Monthly Quantity")
    fig_var = px.bar(monthly, x="year_month", y="var_cy_vs_fcst_qty", title="Variance vs Forecast (Qty)")

    body = "\n".join(
        [
            f"<h1>{title}</h1>",
            _kpi_cards(cards, subtitle="Interactive monthly trends and variance analysis."),
            "<div class='grid'>",
            f"<div class='panel'>{_fig_html(fig_rev)}<div class='note'>Revenue is reported in thousands (000s) based on the source file.</div></div>",
            f"<div class='panel'>{_fig_html(fig_qty)}<div class='note'>Quantity is based on the source `sumquantity` mapped to current-year measures.</div></div>",
            f"<div class='panel'>{_fig_html(fig_var)}<div class='note'>Positive variance indicates actual quantity above forecast.</div></div>",
            f"<div class='panel'><h3>Top 5 Customers</h3>{top_customers.to_html(index=False)}</div>",
            f"<div class='panel'><h3>Weakest 5 Customers</h3>{bottom_customers.to_html(index=False)}</div>",
            "</div>",
        ]
    )
    out_path.write_text(_wrap_html(title, body), encoding="utf-8")


def generate_yearly_dashboard(out_path: Path, yearly: pd.DataFrame) -> None:
    title = "Yearly S&OP KPI Dashboard"
    cards = [
        ("Total Revenue", f"{yearly['yearly_revenue'].sum():,.2f}k"),
        ("Total Quantity", f"{yearly['yearly_quantity'].sum():,.0f}"),
        ("Avg Forecast Accuracy (Qty)", f"{yearly['forecast_accuracy_qty'].mean(skipna=True)*100:,.2f}%"),
    ]
    fig = px.bar(yearly, x="year", y="yearly_revenue", title="Yearly Revenue (000s)")
    fig2 = px.line(yearly, x="year", y="yoy_growth_revenue", title="YoY Revenue Growth", markers=True)
    body = "\n".join(
        [
            f"<h1>{title}</h1>",
            _kpi_cards(cards, subtitle="High-level performance and year-over-year view."),
            "<div class='grid'>",
            f"<div class='panel'>{_fig_html(fig)}<div class='note'>Best/weakest years are computed from revenue totals.</div></div>",
            f"<div class='panel'>{_fig_html(fig2)}<div class='note'>YoY growth uses prior-year revenue from the source measures.</div></div>",
            "</div>",
        ]
    )
    out_path.write_text(_wrap_html(title, body), encoding="utf-8")


def generate_simple_breakdown_dashboard(out_path: Path, title: str, df: pd.DataFrame, name_col: str, value_col: str) -> None:
    df2 = df[[name_col, value_col]].copy()
    df2 = df2.sort_values(value_col, ascending=False).head(25)
    fig = px.bar(df2, x=value_col, y=name_col, orientation="h", title=f"Top {name_col} by {value_col}")
    cards = [
        ("Top", str(df2.iloc[0][name_col]) if len(df2) else "N/A"),
        (value_col, f"{float(df2.iloc[0][value_col]):,.2f}" if len(df2) else "N/A"),
    ]
    body = "\n".join(
        [
            f"<h1>{title}</h1>",
            _kpi_cards(cards),
            "<div class='grid'>",
            f"<div class='panel'>{_fig_html(fig)}<div class='note'>Showing top 25 to keep the chart readable.</div></div>",
            "</div>",
        ]
    )
    out_path.write_text(_wrap_html(title, body), encoding="utf-8")


def generate_data_quality_dashboard(out_path: Path, dq_summary: pd.DataFrame, nulls_by_col: pd.DataFrame) -> None:
    title = "Data Quality Dashboard"
    fig = px.bar(nulls_by_col.head(30), x="null_count", y="column", orientation="h", title="Top 30 Columns by Null Count")
    cards = [(r["metric"], r["value"]) for _, r in dq_summary.iterrows()]
    body = "\n".join(
        [
            f"<h1>{title}</h1>",
            _kpi_cards(cards, subtitle="Quick health check on the cleaned fact table."),
            "<div class='grid'>",
            f"<div class='panel'><h3>Summary</h3>{dq_summary.to_html(index=False)}</div>",
            f"<div class='panel'>{_fig_html(fig)}<div class='note'>Nulls are counted after column standardization and cleaning.</div></div>",
            "</div>",
        ]
    )
    out_path.write_text(_wrap_html(title, body), encoding="utf-8")


def generate_index(out_path: Path, links: Dict[str, str]) -> None:
    title = "S&OP KPI Dashboards"
    items = "\n".join([f"<li><a href='{href}'>{name}</a></li>" for name, href in links.items()])
    body = f"<h1>{title}</h1><div class='subtitle'>Open a dashboard:</div><ul>{items}</ul>"
    out_path.write_text(_wrap_html(title, body), encoding="utf-8")

