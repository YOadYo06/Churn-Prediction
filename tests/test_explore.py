import pandas as pd

from churn.explore import explore
from tests import factory


def test_charts_are_written(tmp_path):
    files = explore(pd.DataFrame(factory.customers(100)), tmp_path)
    assert len(files) == 6 and all(f.stat().st_size > 1000 for f in files)