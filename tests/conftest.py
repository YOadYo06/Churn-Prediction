import os
import tempfile
from pathlib import Path

# Must run before the application is imported: tests never touch your real data
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "postgresql://churn:churn@localhost:5434/churn_test")
tmp = Path(tempfile.mkdtemp())
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
os.environ["ARTIFACTS_LOCATION"] = (tmp / "artifacts").as_uri()

import pandas as pd
import pytest

from churn.db import migrate, pool
from tests import factory


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield
    pool().close()


@pytest.fixture(scope="session")
def trained():
    from churn.train import train

    return train(pd.DataFrame(factory.customers(900)), 42)


@pytest.fixture
def production(trained):
    """A clean database with one trained model in production. Returns its version."""
    from churn.registry import promote, register

    with pool().connection() as conn:
        conn.execute("DELETE FROM model_versions")
    version = register(trained)
    promote(version)
    return version