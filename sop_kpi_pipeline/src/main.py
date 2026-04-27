from __future__ import annotations

from pathlib import Path
import argparse
from time import perf_counter

import pandas as pd

from .config import (
    DEFAULT_INPUT_FILENAME,
    DEFAULT_OUTPUT_EXCEL_FILENAME,
    DEFAULT_SQLITE_FILENAME,
    SHEETS_HINTS,
    Paths,
)
from .dashboard_generator import (
    generate_data_quality_dashboard,
    generate_index,
    generate_monthly_dashboard,
    generate_simple_breakdown_dashboard,
    generate_yearly_dashboard,
)
from .export_excel import export_excel
from .extract import extract
from .insight_engine import business_suggestions
from .kpi_customer import build_customer_kpis, top_bottom_customers
from .kpi_daily import build_daily_kpis
from .kpi_forecast import build_forecast_kpis
from .kpi_monthly import build_monthly_kpis, top_bottom_by_month
from .kpi_product import build_product_kpis, top_bottom_products
from .kpi_region_parent import build_parent_region_kpis, top_bottom_parents
from .kpi_variance import to_wide_measures
from .kpi_yearly import build_yearly_kpis
from .load_sqlite import load_tables
from .transform import transform
from .validation import validate_data_quality


class StepTimer:
    def __init__(self, name: str):
        self.name = name
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        dt = perf_counter() - self.t0
        print(f"[timing] {self.name}: {dt:,.3f}s")


def run_pipeline(input_xlsx: Path, project_root: Path) -> dict[str, Path]:
    paths = Paths.from_project_root(project_root)
    for d in [
        paths.raw_dir,
        paths.processed_dir,
        paths.output_excel_dir,
        paths.sqlite_dir,
        paths.dashboards_dir,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract
    with StepTimer("extract"):
        sheets, detected = extract(input_xlsx, paths.raw_dir, SHEETS_HINTS)
    if detected.get("fact_capacity") in sheets:
        print(f"[rows] raw_capacity_model: {len(sheets[detected['fact_capacity']]):,}")

    # Step 2: Transform
    with StepTimer("transform"):
        t = transform(sheets, detected, paths.processed_dir)
    print(f"[rows] clean_fact_table: {len(t.fact_table):,}")

    # Step 3: Validate
    with StepTimer("validate_data_quality"):
        dq = validate_data_quality(t.fact_table)

    # Step 4: KPI tables
    with StepTimer("kpis_pivot_to_wide"):
        wide = to_wide_measures(t.fact_table)
    with StepTimer("kpis_compute"):
        daily = build_daily_kpis(wide)
        monthly = build_monthly_kpis(wide)
        yearly = build_yearly_kpis(wide)
        customer = build_customer_kpis(wide)
        product = build_product_kpis(wide)
        parent_region = build_parent_region_kpis(wide)
        forecast = build_forecast_kpis(wide)

    top_cust, bottom_cust = top_bottom_customers(customer, k=5)
    top_prod, bottom_prod = top_bottom_products(product, k=5)
    top_parent, bottom_parent = top_bottom_parents(parent_region, k=5)

    # Monthly top/bottom by month (for richer Excel outputs)
    top_cust_m, bottom_cust_m = top_bottom_by_month(wide, by="customer", k=5) if "customer" in wide.columns else (pd.DataFrame(), pd.DataFrame())
    top_parent_m, bottom_parent_m = top_bottom_by_month(wide, by="parent_std" if "parent_std" in wide.columns else "parent", k=5) if ("parent_std" in wide.columns or "parent" in wide.columns) else (pd.DataFrame(), pd.DataFrame())
    top_prod_m, bottom_prod_m = top_bottom_by_month(wide, by="product", k=5) if "product" in wide.columns else (pd.DataFrame(), pd.DataFrame())

    suggestions = business_suggestions(forecast, customer, product)

    # Step 5: SQLite
    sqlite_path = paths.sqlite_dir / DEFAULT_SQLITE_FILENAME
    with StepTimer("load_sqlite"):
        load_tables(
            sqlite_path,
            {
                "raw_capacity_model": sheets[detected["fact_capacity"]],
                "clean_capacity_model": t.clean_capacity_model,
                "parent_lookup": t.parent_lookup,
                "product_lookup": t.product_lookup,
                "daily_kpis": daily,
                "monthly_kpis": monthly,
                "yearly_kpis": yearly,
                "customer_kpis": customer,
                "product_kpis": product,
                "parent_region_kpis": parent_region,
                "forecast_kpis": forecast,
                "data_quality_report": dq.summary,
            },
        )

    # Step 6: Excel export
    excel_out = paths.output_excel_dir / DEFAULT_OUTPUT_EXCEL_FILENAME
    with StepTimer("export_excel"):
        export_excel(
            excel_out,
            {
                "Clean_Data": t.fact_table,
                "Data_Quality_Report": dq.summary,
                "Daily_KPIs": daily,
                "Monthly_KPIs": monthly,
                "Yearly_KPIs": yearly,
                "Customer_KPIs": customer,
                "Product_KPIs": product,
                "Parent_Region_KPIs": parent_region,
                "Forecast_KPIs": forecast,
                "Top_Performers": pd.concat(
                    [
                        top_cust.assign(category="customer"),
                        top_prod.assign(category="product"),
                        top_parent.assign(category="parent_group"),
                    ],
                    ignore_index=True,
                    sort=False,
                ),
                "Weakest_Performers": pd.concat(
                    [
                        bottom_cust.assign(category="customer"),
                        bottom_prod.assign(category="product"),
                        bottom_parent.assign(category="parent_group"),
                    ],
                    ignore_index=True,
                    sort=False,
                ),
                "Business_Suggestions": suggestions,
                "Monthly_Top_Customers": top_cust_m,
                "Monthly_Weak_Customers": bottom_cust_m,
                "Monthly_Top_Parents": top_parent_m,
                "Monthly_Weak_Parents": bottom_parent_m,
                "Monthly_Top_Products": top_prod_m,
                "Monthly_Weak_Products": bottom_prod_m,
            },
        )

    # Step 7: Dashboards (standalone HTML)
    monthly_dash = paths.dashboards_dir / "monthly_dashboard.html"
    yearly_dash = paths.dashboards_dir / "yearly_dashboard.html"
    customer_dash = paths.dashboards_dir / "customer_dashboard.html"
    product_dash = paths.dashboards_dir / "product_dashboard.html"
    parent_dash = paths.dashboards_dir / "parent_region_dashboard.html"
    forecast_dash = paths.dashboards_dir / "forecast_dashboard.html"
    dq_dash = paths.dashboards_dir / "data_quality_dashboard.html"
    index_dash = paths.dashboards_dir / "index.html"

    with StepTimer("generate_dashboards"):
        generate_monthly_dashboard(monthly_dash, monthly, top_cust, bottom_cust)
        generate_yearly_dashboard(yearly_dash, yearly)
        if "customer" in customer.columns:
            generate_simple_breakdown_dashboard(customer_dash, "Customer Dashboard", customer, "customer", "revenue")
        else:
            generate_simple_breakdown_dashboard(customer_dash, "Customer Dashboard", customer, customer.columns[0], "revenue")
        generate_simple_breakdown_dashboard(product_dash, "Product Dashboard", product, "product", "revenue")
        generate_simple_breakdown_dashboard(parent_dash, "Parent/Region Dashboard", parent_region, "parent_group", "revenue")
        generate_simple_breakdown_dashboard(forecast_dash, "Forecast Dashboard", forecast, "year_month", "forecast_accuracy_qty")
        generate_data_quality_dashboard(dq_dash, dq.summary, dq.nulls_by_column)
        generate_index(
            index_dash,
            {
                "Monthly dashboard": "monthly_dashboard.html",
                "Yearly dashboard": "yearly_dashboard.html",
                "Customer dashboard": "customer_dashboard.html",
                "Product dashboard": "product_dashboard.html",
                "Parent/Region dashboard": "parent_region_dashboard.html",
                "Forecast dashboard": "forecast_dashboard.html",
                "Data quality dashboard": "data_quality_dashboard.html",
            },
        )

    return {
        "sqlite": sqlite_path,
        "excel": excel_out,
        "dashboards_index": index_dash,
        "dashboards_dir": paths.dashboards_dir,
        "processed_fact_csv": paths.processed_dir / "clean_fact_table.csv",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S&OP KPI analytics pipeline.")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input Excel file (same structure as FINAL TABLE.xlsx).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    workspace_root = project_root.parent
    input_xlsx = Path(args.input).expanduser().resolve() if args.input else (workspace_root / "assets" / DEFAULT_INPUT_FILENAME)
    outputs = run_pipeline(input_xlsx=input_xlsx, project_root=project_root)
    print("Pipeline complete.")
    for k, v in outputs.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

