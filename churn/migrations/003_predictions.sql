CREATE TABLE predictions (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id       text             NOT NULL,
    customer_id      text             NOT NULL,
    model_version_id int              NOT NULL REFERENCES model_versions (id),
    features         jsonb            NOT NULL,
    probability      double precision NOT NULL,
    created_at       timestamptz      NOT NULL DEFAULT now(),
    UNIQUE (request_id, customer_id)   -- repeating a request can never create a second row
);
CREATE INDEX predictions_customer_idx ON predictions (customer_id, created_at DESC);
CREATE INDEX predictions_created_idx ON predictions (created_at);