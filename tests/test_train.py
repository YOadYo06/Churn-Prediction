import numpy as np
import pandas as pd

from churn.evaluate import choose_threshold, cost
from churn.train import pick, train
from tests import factory


def test_expensive_misses_lower_the_threshold():
    rng = np.random.default_rng(0)
    probability = rng.uniform(size=2000)
    y = rng.uniform(size=2000) < probability
    assert choose_threshold(y, probability, 500, 100) < choose_threshold(y, probability, 100, 100)
    assert cost([1, 0], np.array([0.1, 0.9]), 0.5, missed=500, offer=100) == 600


def test_the_simplest_near_best_model_is_picked():
    assert pick({"simple": 0.655, "complex": 0.660}) == "simple"
    assert pick({"simple": 0.60, "complex": 0.66}) == "complex"


def test_training_beats_the_baseline_and_is_reproducible():
    frame = pd.DataFrame(factory.customers(900))
    first, second = train(frame, 42), train(frame, 42)
    assert first.test == second.test and first.threshold == second.threshold
    assert first.test["pr_auc"] > first.baseline_test["pr_auc"] + 0.1
    assert first.test["cost"] < first.baseline_test["cost"]