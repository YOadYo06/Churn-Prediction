from churn.db import pool
from churn.load import load
from tests import factory


def test_loading_twice_does_not_duplicate(tmp_path):
    path = factory.write_csv(tmp_path / "c.csv", factory.customers(30, seed=9))
    with pool().connection() as conn:
        conn.execute("DELETE FROM customers")
    assert load(path) == (30, 0)
    load(path)
    with pool().connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM customers").fetchone()["n"] == 30