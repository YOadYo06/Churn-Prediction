import pytest
from pydantic import ValidationError

from churn.data import read_customers, snake
from churn.schema import Features
from tests import factory

VALID = {k: v for k, v in factory.customers(1)[0].items() if k not in ("id", "churned")}


def test_column_names():
    assert [snake(n) for n in ("customerID", "SeniorCitizen", "StreamingTV")] == [
        "customer_id", "senior_citizen", "streaming_tv"]


def test_csv_is_read(tmp_path):
    rows, errors = read_customers(factory.write_csv(tmp_path / "c.csv", factory.customers(50)))
    assert len(rows) == 50 and errors == []


def test_blank_total_charges_is_allowed_only_for_new_customers():
    assert Features(**{**VALID, "tenure": 0, "total_charges": " "}).total_charges == 0
    with pytest.raises(ValidationError):
        Features(**{**VALID, "tenure": 5, "total_charges": " "})


def test_bad_values_are_rejected_but_new_categories_are_kept(caplog):
    with pytest.raises(ValidationError):
        Features(**{**VALID, "monthly_charges": -1})
    with pytest.raises(ValidationError):
        Features(**{**VALID, "surprise": 1})
    assert Features(**{**VALID, "payment_method": "Crypto"}).payment_method == "Crypto"
    assert "unknown category in field payment_method" in caplog.text
    assert "Crypto" not in caplog.text


def test_a_mostly_broken_file_is_refused(tmp_path):
    rows = factory.customers(20)
    for row in rows[:5]:
        row["tenure"] = -3
    with pytest.raises(ValueError, match="5 invalid rows"):
        read_customers(factory.write_csv(tmp_path / "bad.csv", rows))