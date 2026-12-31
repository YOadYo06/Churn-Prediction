"""Preprocessing and model live in ONE Pipeline, so preprocessing is learned from training rows only
and exactly the same steps run in production."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.schema import CATEGORICAL, NUMERIC


def make_pipeline(model) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidates(seed: int) -> dict:
    """Ordered from simplest to most complex. The order is used to break near-ties."""
    return {
        "logistic": make_pipeline(LogisticRegression(max_iter=2000)),
        "logistic_balanced": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, random_state=seed)),
        "gradient_boosting": make_pipeline(HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=200, random_state=seed)),
    }


def baseline() -> Pipeline:
    return make_pipeline(DummyClassifier(strategy="prior"))  # always predicts the average churn rate