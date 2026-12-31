"""Used by both the API and the batch job, so both score exactly the same way."""
import pandas as pd
from psycopg.types.json import Jsonb

from churn.registry import LoadedModel
from churn.schema import FEATURES

INSERT = """
INSERT INTO predictions (request_id, customer_id, model_version_id, features, probability)
VALUES (%s, %s, %s, %s, %s) ON CONFLICT (request_id, customer_id) DO NOTHING
"""


def score(model: LoadedModel, rows: list[dict]) -> list[float]:
    frame = pd.DataFrame(rows, columns=FEATURES)
    return [float(p) for p in model.pipeline.predict_proba(frame)[:, 1]]


def records(request_id: str, model: LoadedModel, customer_ids, rows, probabilities) -> list[tuple]:
    return [(request_id, customer_id, model.id, Jsonb(row), probability)
            for customer_id, row, probability in zip(customer_ids, rows, probabilities)]