# ADR 0005: PostgreSQL says which model is in production

**Status:** accepted

**Decision:** model_versions.status is the single source of truth.

**Alternatives:** The MLflow alias.

**Reason:** Predictions reference the same table, and a unique index allows only one production model.

**Cost we accept:** The MLflow alias can be out of date if changed by hand.