# Architecture

## Context
A telecom company wants to contact customers before they leave. 100k customers are scored daily in one
batch; single customers can be scored through the API.

| Target | Value |
|---|---|
| Online prediction | p95 < 200 ms |
| Batch of 100k rows | < 5 min |
| Availability | 99.5 % (a goal; one Compose machine does not guarantee it) |

## Diagram
```mermaid
flowchart LR
  C[CSV] --> V[Validation] --> P[(PostgreSQL)]
  P --> T[Training] --> M[(MLflow runs + registry)]
  Client --> A[FastAPI]
  M -- production model --> A
  A --> P
  W[Worker: schedule + batch] --> P
  M --> W
  P --> D[Drift report]
```

**Which model is in production?** The row with `status = 'production'` in `model_versions`. The MLflow
alias `production` is only a label for the MLflow UI.

## Data model and API
Tables: `churn/migrations`. API: `http://localhost:8000/docs`, stored copy in `docs/openapi.json`.
Decisions: `docs/adr`. Model: `docs/model-card.md`.

## Runbook
| Failure | How you notice | What to do |
|---|---|---|
| Bad input | HTTP 422 naming the field | Fix the caller. |
| New category value | "unknown category in field X" in the log | The customer is still scored. Check the source; retrain if it is permanent. |
| Model cannot load | `/health` returns 503 | Check MLflow is up and a version is promoted, then restart the API. Compose does **not** keep the old container running: that needs a rolling deploy. |
| New model is worse | drift report or outcomes drop | `python -m churn.promote <old version> --force`, restart the API. |
| Batch crashes | job stays `RUNNING` or goes back to `PENDING` | The worker continues from the last finished chunk. After 3 attempts it is `FAILED`: read the worker log. |
| Database down | 500 errors, `/health` fails | Restart PostgreSQL. Predictions are not returned unless they can be logged. |

## Measured (2 CPUs, one API process, API, database and k6 on the same machine)
| Test | Result |
|---|---|
| 20 requests/s for 30 s | p95 11 ms, 0 errors |
| 100 requests/s for 20 s | p95 1.1 s: **over the target**, the machine is saturated |
| Batch of 100,000 rows | 5.6 s |

Run your own: `k6 run load/predict.js`, `python -m load.batch_100k`.