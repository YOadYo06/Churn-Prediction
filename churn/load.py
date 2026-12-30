"""Validates a CSV and writes it into PostgreSQL. Safe to run again: rows are updated, not duplicated.

    python -m churn.load                 # loads DATA_PATH
"""
import sys

from churn.config import settings
from churn.data import read_customers
from churn.db import migrate, pool
from churn.schema import FEATURES

COLUMNS = ["id", *FEATURES, "churned"]


def load(path: str) -> tuple[int, int]:
    migrate()
    rows, errors = read_customers(path)
    updates = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS[1:])
    sql = (f"INSERT INTO customers ({', '.join(COLUMNS)}) "
           f"VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
           f"ON CONFLICT (id) DO UPDATE SET {updates}")  # column names come from our code, never from input
    with pool().connection() as conn, conn.cursor() as cursor:  # one transaction: all or nothing
        cursor.executemany(sql, rows)
    for message in errors[:10]:
        print("skipped", message)
    return len(rows), len(errors)


if __name__ == "__main__":
    loaded, skipped = load(sys.argv[1] if len(sys.argv) > 1 else settings.data_path)
    print(f"loaded {loaded} customers, skipped {skipped}")
    pool().close()