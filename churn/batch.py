"""Scores every customer who has not left, in chunks. Safe to run again after a crash."""
import logging

import psycopg

from churn import registry
from churn.config import settings
from churn.db import pool
from churn.schema import FEATURES
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.batch")


def create_job(request_id: str) -> dict:
    """The same request_id always gives the same job."""
    with pool().connection() as conn:
        conn.execute("INSERT INTO batch_jobs (request_id) VALUES (%s) ON CONFLICT (request_id) DO NOTHING",
                     (request_id,))
        return conn.execute("SELECT * FROM batch_jobs WHERE request_id = %s", (request_id,)).fetchone()


def _model_for(job: dict) -> registry.LoadedModel:
    """A job keeps the model it started with, even if a new one is promoted meanwhile."""
    if job["model_version_id"] is None:
        return registry.load()
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE id = %s", (job["model_version_id"],)).fetchone()
    return registry.load(row)


def _score_job(job: dict) -> None:
    model = _model_for(job)
    last, request_id = job["last_customer_id"], f"batch:{job['request_id']}"
    while True:
        with pool().connection() as conn:  # one chunk = one transaction
            customers = conn.execute(
                f"SELECT id, {', '.join(FEATURES)} FROM customers "
                "WHERE id > %s AND churned IS NOT TRUE ORDER BY id LIMIT %s",
                (last, settings.batch_chunk)).fetchall()
            if not customers:
                conn.execute("UPDATE batch_jobs SET status = 'DONE', finished_at = now(), error = NULL "
                             "WHERE id = %s", (job["id"],))
                return
            ids = [c.pop("id") for c in customers]
            with conn.cursor() as cursor:
                cursor.executemany(INSERT, records(request_id, model, ids, customers, score(model, customers)))
            last = ids[-1]
            conn.execute(
                "UPDATE batch_jobs SET last_customer_id = %s, processed = processed + %s, model_version_id = %s "
                "WHERE id = %s", (last, len(ids), model.id, job["id"]))


def run_next() -> bool:
    """Runs one unfinished job. Returns False if nothing was done, so the worker waits before retrying."""
    with pool().connection() as conn:
        waiting = conn.execute(
            "SELECT id FROM batch_jobs WHERE status IN ('PENDING', 'RUNNING') ORDER BY id").fetchall()
    for candidate in waiting:
        # This lock disappears by itself if the process dies, so a crashed job can be taken over
        with psycopg.connect(settings.database_url, autocommit=True) as lock:
            if not lock.execute("SELECT pg_try_advisory_lock(43, %s)", (candidate["id"],)).fetchone()[0]:
                continue  # another worker has it
            with pool().connection() as conn:
                job = conn.execute(
                    "UPDATE batch_jobs SET status = 'RUNNING', attempts = attempts + 1 "
                    "WHERE id = %s AND status IN ('PENDING', 'RUNNING') RETURNING *", (candidate["id"],)).fetchone()
            if not job:
                continue
            try:
                _score_job(job)
            except Exception as error:
                log.exception("batch job %s failed", job["id"])
                status = "FAILED" if job["attempts"] >= settings.max_attempts else "PENDING"
                with pool().connection() as conn:
                    conn.execute("UPDATE batch_jobs SET status = %s, error = %s WHERE id = %s",
                                 (status, type(error).__name__, job["id"]))  # no data in the message
                return False
            return True
    return False