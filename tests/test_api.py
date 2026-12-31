from fastapi.testclient import TestClient

from churn.api import app
from churn.db import pool
from tests import factory

FEATURES = {k: v for k, v in factory.customers(1)[0].items() if k not in ("id", "churned")}


def body(**changes):
    return {"customer_id": "C-1", "features": {**FEATURES, **changes}}


def count(request_id):
    with pool().connection() as conn:
        return conn.execute("SELECT count(*) AS n FROM predictions WHERE request_id = %s",
                            (request_id,)).fetchone()["n"]


def test_predict_logs_the_prediction_once(client, production):
    request = {**body(), "request_id": "retry-me"}
    first = client.post("/v1/predictions", json=request)
    assert first.status_code == 200
    assert 0 <= first.json()["probability"] <= 1 and first.json()["model_version"] == production
    assert client.post("/v1/predictions", json=request).json() == first.json()
    assert count("retry-me") == 1
    different = {**body(tenure=1), "request_id": "retry-me"}
    assert client.post("/v1/predictions", json=different).status_code == 409


def test_bad_input_gives_422_with_the_field_name(client):
    response = client.post("/v1/predictions", json=body(tenure=-1))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "tenure"


def test_unknown_category_still_gets_a_score(client):
    assert client.post("/v1/predictions", json=body(payment_method="Crypto")).status_code == 200


def test_key_is_required_and_model_is_described(client):
    assert client.get("/v1/models/current", headers={"X-API-Key": "nope"}).status_code == 401
    info = client.get("/v1/models/current").json()
    assert info["type"] and len(info["main_factors"]) == 8
    weights = [weight for _, weight in info["main_factors"]]
    assert weights == sorted(weights, reverse=True)
    assert client.get("/health").json()["status"] == "UP"


def test_health_fails_without_a_model():
    with pool().connection() as conn:
        conn.execute("TRUNCATE model_versions CASCADE")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503