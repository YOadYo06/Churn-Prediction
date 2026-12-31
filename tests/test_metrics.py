import logging

from tests.test_api import body


def test_metrics_and_no_personal_data_in_logs(client, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/v1/predictions", json={**body(), "customer_id": "SECRET-CUSTOMER", "request_id": "r-1"})
    assert "request_id=r-1" in caplog.text
    assert "SECRET-CUSTOMER" not in caplog.text and body()["features"]["payment_method"] not in caplog.text
    assert "prediction_seconds_count" in client.get("/metrics/").text