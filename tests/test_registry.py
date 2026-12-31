import pytest

from churn import registry
from churn.db import pool
from churn.pipeline import candidates


def statuses():
    with pool().connection() as conn:
        return dict((r["mlflow_version"], r["status"]) for r in conn.execute("SELECT * FROM model_versions"))


def test_register_promote_load_and_roll_back(production, trained):
    second = registry.register(trained)
    assert statuses() == {production: "production", second: "candidate"}
    registry.promote(second)
    assert statuses() == {production: "archived", second: "production"}
    registry.promote(production, force=True)  # roll back
    model = registry.load()
    assert model.version == production
    assert 0 <= model.pipeline.predict_proba(trained.data.x_test.head(1))[0, 1] <= 1


def test_a_worse_model_needs_force(production, trained):
    worse = registry.register(trained)
    with pool().connection() as conn:
        conn.execute("UPDATE model_versions SET metrics = jsonb_set(metrics, '{test,pr_auc}', '0.1') "
                     "WHERE mlflow_version = %s", (worse,))
    with pytest.raises(ValueError, match="lower test PR-AUC"):
        registry.promote(worse)


@pytest.mark.parametrize("name", list(candidates(1)))
def test_every_candidate_type_can_be_saved_and_loaded(name, trained, monkeypatch):
    data = trained.data
    monkeypatch.setattr(trained, "model", candidates(1)[name].fit(data.x_train, data.y_train))
    version = registry.register(trained)
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE mlflow_version = %s", (version,)).fetchone()
    assert registry.load(row).pipeline.predict_proba(data.x_test.head(2)).shape == (2, 2)