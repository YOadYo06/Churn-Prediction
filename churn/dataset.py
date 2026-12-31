"""Reads labelled customers from PostgreSQL as a DataFrame."""
import pandas as pd

from churn.db import pool
from churn.schema import FEATURES


def labelled_customers() -> pd.DataFrame:
    with pool().connection() as conn:
        rows = conn.execute(
            f"SELECT id, {', '.join(FEATURES)}, churned FROM customers "
            "WHERE churned IS NOT NULL ORDER BY id"  # a fixed order makes the split reproducible
        ).fetchall()
    if not rows:
        raise SystemExit("no labelled customers: run `python -m churn.load` first")
    return pd.DataFrame(rows)