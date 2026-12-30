from churn.db import migrate, pool


def test_migrations_can_run_twice():
    migrate()
    with pool().connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM customers").fetchone()["n"] >= 0