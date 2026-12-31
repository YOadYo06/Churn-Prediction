"""Saves models in MLflow and records in PostgreSQL which one is in production."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
from mlflow import MlflowClient
from psycopg.types.json import Jsonb
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.db import pool
from churn.psi import reference
from churn.train import Result

# MLflow stores models with "skops", which refuses unknown types (safer than pickle).
# These are the internal tree types of scikit-learn that our candidates use.
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


class NoModel(Exception):
    pass


@dataclass
class LoadedModel:
    id: int            # row in model_versions
    version: int       # version in the MLflow registry
    pipeline: Pipeline
    threshold: float
    model_type: str
    metrics: dict
    run_id: str


def use_tracking_server() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if not mlflow.get_experiment_by_name("churn"):
        mlflow.create_experiment("churn", artifact_location=settings.artifacts_location or None)
    mlflow.set_experiment("churn")


def data_fingerprint(result: Result) -> str:
    """Changes if any training, validation or test value changes."""
    data = result.data
    text = "".join(part.to_csv() for part in (data.x_train, data.y_train, data.x_val, data.y_val,
                                              data.x_test, data.y_test))
    return hashlib.sha256(text.encode()).hexdigest()


def register(result: Result) -> int:
    """One MLflow run + one new model version with status 'candidate'."""
    use_tracking_server()
    with mlflow.start_run(run_name=result.name) as run:
        mlflow.log_params({"model": result.name, "seed": settings.seed, "threshold": result.threshold,
                           "cost_missed_churner": settings.cost_missed_churner,
                           "cost_unneeded_offer": settings.cost_unneeded_offer,
                           "data_sha256": data_fingerprint(result)})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.test.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in result.baseline_test.items()})
        mlflow.log_metrics({f"cv_pr_auc_{k}": v for k, v in result.cv_scores.items()})
        mlflow.log_dict({"groups": result.groups, "factors": result.factors}, "report.json")
        train_rows = result.data.x_train
        probability = result.model.predict_proba(train_rows)[:, 1]
        mlflow.log_dict(reference(train_rows.assign(probability=probability)), "reference.json")
        info = mlflow.sklearn.log_model(result.model, name="model", registered_model_name=settings.model_name,
                                        skops_trusted_types=TRUSTED_TYPES)
    version = int(info.registered_model_version)
    summary = {"test": result.test, "baseline": result.baseline_test, "factors": result.factors}
    with pool().connection() as conn:
        conn.execute(
            "INSERT INTO model_versions (mlflow_run_id, mlflow_version, model_type, metrics, threshold) "
            "VALUES (%s, %s, %s, %s, %s)",
            (run.info.run_id, version, result.name, Jsonb(summary), result.threshold))
    return version


def promote(version: int, force: bool = False) -> None:
    """Manual approval. Rolling back = promoting an older version with --force."""
    use_tracking_server()
    with pool().connection() as conn:  # one transaction
        conn.execute("LOCK TABLE model_versions IN SHARE ROW EXCLUSIVE MODE")  # one promotion at a time
        new = conn.execute("SELECT * FROM model_versions WHERE mlflow_version = %s", (version,)).fetchone()
        if not new:
            raise NoModel(f"version {version} does not exist")
        old = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
        if old and not force and new["metrics"]["test"]["pr_auc"] < old["metrics"]["test"]["pr_auc"] - 0.005:
            raise ValueError("the new model has a lower test PR-AUC than production; use --force to insist")
        conn.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'production'")
        conn.execute("UPDATE model_versions SET status = 'production' WHERE id = %s", (new["id"],))
        MlflowClient().set_registered_model_alias(settings.model_name, "production", str(version))


def production_row() -> dict:
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
    if not row:
        raise NoModel("no production model yet: train, then promote")
    return row


def load(row: dict | None = None) -> LoadedModel:
    """Loads the production model, or the version described by `row`."""
    row = row or production_row()
    use_tracking_server()
    pipeline = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{row['mlflow_version']}")
    return LoadedModel(row["id"], row["mlflow_version"], pipeline, row["threshold"], row["model_type"],
                       row["metrics"], row["mlflow_run_id"])