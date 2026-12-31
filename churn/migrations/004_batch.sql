CREATE TABLE batch_jobs (
    id               serial PRIMARY KEY,
    request_id       text        NOT NULL UNIQUE,
    status           text        NOT NULL DEFAULT 'PENDING'
                     CHECK (status IN ('PENDING', 'RUNNING', 'DONE', 'FAILED')),
    model_version_id int         REFERENCES model_versions (id),
    last_customer_id text        NOT NULL DEFAULT '',   -- where to continue after a crash
    processed        int         NOT NULL DEFAULT 0,
    attempts         int         NOT NULL DEFAULT 0,
    error            text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    finished_at      timestamptz
);