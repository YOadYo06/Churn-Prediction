CREATE TABLE model_versions (
    id             serial PRIMARY KEY,
    mlflow_run_id  text             NOT NULL,
    mlflow_version int              NOT NULL UNIQUE,
    model_type     text             NOT NULL,
    metrics        jsonb            NOT NULL,
    threshold      double precision NOT NULL,
    status         text             NOT NULL DEFAULT 'candidate'
                   CHECK (status IN ('candidate', 'production', 'archived')),
    created_at     timestamptz      NOT NULL DEFAULT now()
);
-- the database guarantees there is never more than one production model
CREATE UNIQUE INDEX one_production_model ON model_versions (status) WHERE status = 'production';