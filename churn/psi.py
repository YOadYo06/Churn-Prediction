"""Population Stability Index: how far is today's distribution from the training one?
Rule of thumb: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drifted."""
import numpy as np
import pandas as pd

from churn.schema import CATEGORICAL, NUMERIC


def _shares(values: pd.Series, spec: dict) -> np.ndarray:
    if "edges" in spec:  # numbers: share of values in each bin
        counts = np.bincount(np.digitize(values.astype(float), spec["edges"]), minlength=len(spec["edges"]) + 1)
    else:  # categories: share of each known value, plus "something else"
        known = [int((values == c).sum()) for c in spec["categories"]]
        counts = np.array(known + [len(values) - sum(known)])
    return counts / len(values)


def reference(frame: pd.DataFrame) -> dict:
    """Saved with the model: what the training data looked like."""
    result = {}
    for column in [*NUMERIC, "probability", *CATEGORICAL]:
        if column in CATEGORICAL:
            spec = {"categories": sorted(frame[column].unique().tolist())}
        else:
            edges = np.unique(np.quantile(frame[column].astype(float), np.linspace(0.1, 0.9, 9)))
            if len(edges) == 1:  # a yes/no number such as senior_citizen
                edges = np.array([0.5])
            spec = {"edges": edges.tolist()}
        spec["shares"] = _shares(frame[column], spec).tolist()
        result[column] = spec
    return result


def psi(spec: dict, values: pd.Series) -> float:
    expected = np.clip(np.array(spec["shares"]), 1e-4, None)  # avoid log(0)
    actual = np.clip(_shares(values, spec), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(value: float) -> str:
    return "stable" if value < 0.1 else "watch" if value < 0.25 else "DRIFT"