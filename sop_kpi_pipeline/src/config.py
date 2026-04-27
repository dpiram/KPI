from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    output_excel_dir: Path
    sqlite_dir: Path
    dashboards_dir: Path

    @staticmethod
    def from_project_root(project_root: Path) -> "Paths":
        data_dir = project_root / "data"
        return Paths(
            project_root=project_root,
            data_dir=data_dir,
            raw_dir=data_dir / "raw",
            processed_dir=data_dir / "processed",
            output_excel_dir=data_dir / "output_excel",
            sqlite_dir=data_dir / "sqlite",
            dashboards_dir=data_dir / "dashboards",
        )


DEFAULT_INPUT_FILENAME = "FINAL TABLE.xlsx"
DEFAULT_OUTPUT_EXCEL_FILENAME = "SOP_KPI_ANALYTICS_OUTPUT.xlsx"
DEFAULT_SQLITE_FILENAME = "sop_kpi_pipeline.db"


SHEETS_HINTS = {
    "fact_capacity": ["capacitymodel", "capacity model", "capacity_model"],
    "parent_lookup": ["parent table", "parent"],
    "product_lookup": ["description-product code table", "description product code table", "product code table"],
}


ATTRIBUTE_ALIASES = {
    # dollars
    "previous forecast dollars": "prev_fcst_dollars",
    "forecast dollars": "fcst_dollars",
    "current year dollars": "cy_dollars",
    "prior year dollars": "py_dollars",
    # qty
    "previous forecast qty": "prev_fcst_qty",
    "forecast quantity": "fcst_qty",
    "forecast qty": "fcst_qty",
    "current year qty": "cy_qty",
    "prior year qty": "py_qty",
}
