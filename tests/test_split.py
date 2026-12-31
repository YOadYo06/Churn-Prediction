import pandas as pd

from churn.pipeline import baseline, candidates
from churn.split import split
from churn.train import cv_pr_auc  # noqa
from tests import factory


def test_split_is_reproducible_stratified_and_disjoint():
    frame = pd.DataFrame(factory.customers(500))
    a, b = split(frame, 42), split(frame, 42)
    assert a.x_test.index.equals(b.x_test.index)
    assert not set(a.x_train.index) & (set(a.x_val.index) | set(a.x_test.index))
    assert abs(a.y_train.mean() - a.y_test.mean()) < 0.03


def test_logistic_regression_beats_the_baseline_and_accepts_new_categories():
    data = split(pd.DataFrame(factory.customers(800)), 42)
    model = candidates(42)["logistic"]
    assert cv_pr_auc(model, data.x_train, data.y_train, 42) > cv_pr_auc(baseline(), data.x_train, data.y_train, 42) + 0.1
    model.fit(data.x_train, data.y_train)
    new = data.x_test.head(1).assign(payment_method="Crypto")
    assert 0 <= model.predict_proba(new)[0, 1] <= 1