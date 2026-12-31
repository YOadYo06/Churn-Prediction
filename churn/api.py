import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from prometheus_client import make_asgi_app
from pydantic import BaseModel, ConfigDict, Field

from churn import batch, metrics, registry
from churn.config import settings
from churn.db import migrate, pool
from churn.schema import Features
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    migrate()
    try:
        app.state.model = registry.load()  # loaded once, not on every request
    except Exception:
        log.exception("no model loaded")
        app.state.model = None
    yield


def require_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


def current_model(request: Request) -> registry.LoadedModel:
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    return request.app.state.model


app = FastAPI(title="Churn API", lifespan=lifespan)
v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    customer_id: str = Field(min_length=1, max_length=50)
    features: Features


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class Prediction(BaseModel):
    request_id: str
    customer_id: str
    probability: float
    will_churn: bool
    threshold: float
    model_version: int


@v1.post("/predictions", response_model=Prediction)
def predict(body: PredictionRequest, model: registry.LoadedModel = Depends(current_model)):
    started = time.perf_counter()
    request_id = body.request_id or uuid.uuid4().hex
    features = body.features.model_dump()
    probability = score(model, [features])[0]
    used_version, threshold = model.version, model.threshold
    with pool().connection() as conn:
        new = conn.execute(INSERT, records(request_id, model, [body.customer_id], [features], [probability])[0])
        if new.rowcount == 0:  # a retry: return what we answered the first time
            old = conn.execute(
                "SELECT p.features, p.probability, m.threshold, m.mlflow_version FROM predictions p "
                "JOIN model_versions m ON m.id = p.model_version_id "
                "WHERE p.request_id = %s AND p.customer_id = %s", (request_id, body.customer_id)).fetchone()
            if old["features"] != features:
                raise HTTPException(409, "this request_id was already used with different features")
            probability, threshold, used_version = old["probability"], old["threshold"], old["mlflow_version"]
    elapsed = time.perf_counter() - started
    metrics.LATENCY.observe(elapsed)
    metrics.PREDICTIONS.labels(str(probability >= threshold).lower()).inc()
    # No customer id and no features in logs: the request_id is enough to find the row
    log.info("prediction request_id=%s model=%s ms=%.0f", request_id, used_version, elapsed * 1000)
    return Prediction(request_id=request_id, customer_id=body.customer_id, probability=probability,
                      will_churn=probability >= threshold, threshold=threshold, model_version=used_version)


@v1.post("/batch-jobs", status_code=202)  # accepted: the worker does it later
def start_batch(body: BatchRequest, _: registry.LoadedModel = Depends(current_model)):
    return batch.create_job(body.request_id or uuid.uuid4().hex)


@v1.get("/batch-jobs/{job_id}")
def batch_status(job_id: int):
    with pool().connection() as conn:
        job = conn.execute("SELECT * FROM batch_jobs WHERE id = %s", (job_id,)).fetchone()
    if not job:
        raise HTTPException(404, "job not found")
    return job


@v1.get("/models/current")
def model_info(model: registry.LoadedModel = Depends(current_model)):
    return {"version": model.version, "type": model.model_type, "threshold": model.threshold,
            "mlflow_run_id": model.run_id, "test_metrics": model.metrics["test"],
            # sorted here: the JSONB column does not keep the order of keys
            "main_factors": sorted(model.metrics["factors"].items(), key=lambda f: f[1], reverse=True)[:8],
            "note": "factors show what the model relies on, not what causes churn"}


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    with pool().connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "UP", "model_version": request.app.state.model.version}


app.include_router(v1)
app.mount("/metrics", make_asgi_app())  # keep this private in production
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")