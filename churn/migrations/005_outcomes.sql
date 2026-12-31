CREATE TABLE outcomes (
    customer_id text        PRIMARY KEY,
    churned     boolean     NOT NULL,
    observed_at timestamptz NOT NULL DEFAULT now()
);