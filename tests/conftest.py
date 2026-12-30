import os

# Must run before the application is imported: tests never touch your real data
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "postgresql://churn:churn@localhost:5434/churn_test")

import pytest

from churn.db import migrate, pool


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield
    pool().close()