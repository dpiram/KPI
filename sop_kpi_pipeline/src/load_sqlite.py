from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
from sqlalchemy import create_engine, text


def _sqlite_engine(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}")


def load_tables(db_path: Path, tables: Dict[str, pd.DataFrame]) -> None:
    """
    Loads tables into SQLite and creates helpful indexes.

    For large-scale use, this keeps writes set-based (pandas to_sql) and then applies indexes.
    """
    engine = _sqlite_engine(db_path)
    with engine.begin() as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)

        # Indexing for query performance / incremental safety (best-effort if columns exist)
        # Composite key requested: customer + product + period
        for idx_sql in [
            "CREATE INDEX IF NOT EXISTS idx_clean_capacity_customer_product_period ON clean_capacity_model(customer, product, year_period);",
            "CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_kpis(daily_date);",
            "CREATE INDEX IF NOT EXISTS idx_monthly_year_month ON monthly_kpis(year_month);",
            "CREATE INDEX IF NOT EXISTS idx_yearly_year ON yearly_kpis(year);",
        ]:
            try:
                conn.execute(text(idx_sql))
            except Exception:
                pass

