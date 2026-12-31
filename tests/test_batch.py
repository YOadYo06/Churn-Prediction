from datetime import datetime, timezone

import pytest

from churn import batch, worker
from churn.config import settings
from churn.db import pool
from churn.load import load
from tests import factory


@pytest.fixture
def customers(tmp_path):
    with pool().connection() as conn:
        conn.execute("TRUNCATE customers, batch_jobs")
    rows = factory.customers(120, seed=3)
    load(factory.write_csv(tmp_path / "c.csv", rows))
    return sum(not r["churned"] for r in rows)  # only these should be scored


def one(sql, *params):
    with pool().connection() as conn:
        return conn.execute(sql, params).fetchone()


def scored(name):
    return one("SELECT count(*) AS n FROM predictions WHERE request_id = %s", f"batch:{name}")["n"]


def test_batch_scores_current_customers(client, customers, monkeypatch):
    monkeypatch.setattr(settings, "batch_chunk", 25)
    job = client.post("/v1/batch-jobs", json={"request_id": "monday"}).json()
    assert job["status"] == "PENDING"
    assert batch.run_next() and not batch.run_next()
    done = client.get(f"/v1/batch-jobs/{job['id']}").json()
    assert (done["status"], done["processed"], scored("monday")) == ("DONE", customers, customers)
    assert client.post("/v1/batch-jobs", json={"request_id": "monday"}).json()["id"] == job["id"]


def test_a_crashed_job_continues_without_duplicates(production, customers, monkeypatch):
    monkeypatch.setattr(settings, "batch_chunk", 25)
    real, calls = batch.score, []

    def crash_on_third_chunk(model, rows):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("power cut")
        return real(model, rows)

    monkeypatch.setattr(batch, "score", crash_on_third_chunk)
    job = batch.create_job("tuesday")
    batch.run_next()
    assert scored("tuesday") == 50
    batch.run_next()
    assert scored("tuesday") == customers
    assert one("SELECT status FROM batch_jobs WHERE id = %s", job["id"])["status"] == "DONE"


def test_the_schedule_creates_one_job_per_day(production, customers):
    noon = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
    worker.schedule(noon)
    worker.schedule(noon)
    assert one("SELECT count(*) AS n FROM batch_jobs")["n"] == 1


def test_nothing_is_scheduled_without_a_model(customers):
    with pool().connection() as conn:
        conn.execute("TRUNCATE model_versions CASCADE")
    worker.schedule(datetime(2026, 1, 5, 12, tzinfo=timezone.utc))
    assert one("SELECT count(*) AS n FROM batch_jobs")["n"] == 0