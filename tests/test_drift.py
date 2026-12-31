import pandas as pd
import pytest

from churn.db import pool
from churn.drift import drift, real_results
from churn.outcomes import record
from churn.psi import psi, reference
from churn.schema import FEATURES
from tests import factory


def send(client, rows):
    for row in rows:
        features = {k: row[k] for k in FEATURES}
        client.post("/v1/predictions", json={"customer_id": row["id"], "features": features})


def test_psi_is_zero_for_the_same_data_and_high_for_shifted_data():
    frame = pd.DataFrame(factory.customers(1000)).assign(probability=0.5)
    spec = reference(frame)
    assert psi(spec["tenure"], frame["tenure"]) == pytest.approx(0)
    assert psi(spec["tenure"], frame["tenure"] // 10) > 0.25
    assert psi(spec["contract"], frame["contract"].replace("Two year", "Weekly")) > 0.25


def test_report_flags_the_changed_feature_and_scores_real_outcomes(client, tmp_path):
    with pool().connection() as conn:
        conn.execute("TRUNCATE predictions, outcomes")
    with pytest.raises(ValueError, match="at least"):
        drift(out=tmp_path)
    changed = [{**r, "monthly_charges": 900} for r in factory.customers(250, seed=5)]
    send(client, changed)
    scores = drift(out=tmp_path)
    assert next(iter(scores)) == "monthly_charges" and scores["monthly_charges"] > 0.25
    assert "| monthly_charges |" in (tmp_path / "drift.md").read_text()

    assert real_results() is None
    (tmp_path / "o.csv").write_text("customer_id,churned\n" + f"{changed[0]['id']},Yes\n")
    assert record(str(tmp_path / "o.csv")) == 1
    assert real_results()["customers"] == 1