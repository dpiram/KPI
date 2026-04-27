from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def to_snake_case(col: str) -> str:
    s = str(col).strip().lower()
    s = s.replace("&", "and")
    s = _NON_ALNUM_RE.sub("_", s)
    s = s.strip("_")
    s = re.sub(r"_+", "_", s)
    return s or "unnamed"


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [to_snake_case(c) for c in df.columns]
    return df


def read_all_sheets(xlsx_path: Path) -> Dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(xlsx_path)
    sheets: Dict[str, pd.DataFrame] = {}
    for sheet in xl.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
        sheets[sheet] = standardize_columns(df)
    return sheets


def detect_sheet(sheets: Dict[str, pd.DataFrame], hints: Dict[str, list[str]]) -> Dict[str, str]:
    """
    Returns mapping logical_name -> actual_sheet_name.
    Detection is case-insensitive and based on substring matching against hints.
    """
    lower_map = {k.lower(): k for k in sheets.keys()}
    found: Dict[str, str] = {}
    for logical, patterns in hints.items():
        target = None
        for actual_lower, actual in lower_map.items():
            for p in patterns:
                if p.lower() in actual_lower:
                    target = actual
                    break
            if target:
                break
        if target is None:
            # fallback: exact match on normalized name
            for actual in sheets.keys():
                if to_snake_case(actual) == to_snake_case(patterns[0]):
                    target = actual
                    break
        if target is None:
            raise ValueError(f"Could not detect sheet for '{logical}'. Available: {list(sheets.keys())}")
        found[logical] = target
    return found


def backup_raw_sheets(sheets: Dict[str, pd.DataFrame], raw_dir: Path) -> Dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for name, df in sheets.items():
        out_path = raw_dir / f"{to_snake_case(name)}.csv"
        df.to_csv(out_path, index=False)
        out[name] = out_path
    return out


def extract(xlsx_path: Path, raw_dir: Path, hints: Dict[str, list[str]]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    sheets = read_all_sheets(xlsx_path)
    backup_raw_sheets(sheets, raw_dir)
    detected = detect_sheet(sheets, hints)
    return sheets, detected
