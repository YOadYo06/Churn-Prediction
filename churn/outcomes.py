"""Records what really happened.   python -m churn.outcomes file.csv   (columns: customer_id,churned as Yes/No)"""
import csv
import sys

from churn.db import migrate, pool


def record(path: str) -> int:
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = [(r["customer_id"], {"Yes": True, "No": False}[r["churned"]]) for r in csv.DictReader(file)]
    with pool().connection() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO outcomes (customer_id, churned) VALUES (%s, %s) "
            "ON CONFLICT (customer_id) DO UPDATE SET churned = excluded.churned, observed_at = now()", rows)
    return len(rows)


if __name__ == "__main__":
    migrate()
    print(f"recorded {record(sys.argv[1])} outcomes")