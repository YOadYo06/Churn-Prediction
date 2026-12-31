"""Times the batch requirement (100k rows in under 5 minutes).

    python -m load.batch_100k
Adds 100k synthetic customers, scores everybody, then removes them again.
Stop the worker first, so it does not take the job.
"""
import time
import uuid

from churn.batch import create_job, run_next
from churn.db import migrate, pool
from churn.schema import FEATURES

columns = ", ".join(FEATURES)

if __name__ == "__main__":
    migrate()
    name = f"timing-{uuid.uuid4().hex[:8]}"
    with pool().connection() as conn:
        have = conn.execute("SELECT count(*) AS n FROM customers WHERE churned IS NOT TRUE").fetchone()["n"]
        if not have:
            raise SystemExit("load customers first: python -m churn.load")
        conn.execute(
            f"INSERT INTO customers (id, {columns}) "
            f"SELECT 'timing-' || n || '-' || id, {columns} FROM customers, generate_series(1, %s) AS n "
            "WHERE churned IS NOT TRUE LIMIT %s", (100_000 // have + 1, max(100_000 - have, 0)))
    try:
        job = create_job(name)
        start = time.perf_counter()
        run_next()
        elapsed = time.perf_counter() - start
        with pool().connection() as conn:
            done = conn.execute("SELECT status, processed FROM batch_jobs WHERE id = %s", (job["id"],)).fetchone()
        print(f"{done['status']}: {done['processed']} rows in {elapsed:.1f} s (target < 300 s)")
    finally:
        with pool().connection() as conn:
            conn.execute("DELETE FROM predictions WHERE request_id = %s", (f"batch:{name}",))
            conn.execute("DELETE FROM batch_jobs WHERE request_id = %s", (name,))
            conn.execute("DELETE FROM customers WHERE id LIKE 'timing-%'")