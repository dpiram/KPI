from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def _apply_sheet_formatting(ws) -> None:
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="1F4E79")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill

    # column widths (simple heuristic)
    for col_idx, col_cells in enumerate(ws.columns, start=1):
        max_len = 0
        for cell in col_cells[:2000]:  # cap to keep it fast
            v = cell.value
            if v is None:
                continue
            max_len = max(max_len, len(str(v)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(10, max_len + 2), 40)


def _format_numeric_columns(ws, df: pd.DataFrame) -> None:
    for j, col in enumerate(df.columns, start=1):
        if pd.api.types.is_numeric_dtype(df[col]):
            # percentage by name hint
            if "pct" in str(col).lower() or "accuracy" in str(col).lower() or "growth" in str(col).lower():
                fmt = "0.00%"
            else:
                fmt = "#,##0.00"
            for i in range(2, len(df) + 2):
                ws.cell(row=i, column=j).number_format = fmt


def export_excel(output_path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.book[safe_name]
            _apply_sheet_formatting(ws)
            _format_numeric_columns(ws, df)

