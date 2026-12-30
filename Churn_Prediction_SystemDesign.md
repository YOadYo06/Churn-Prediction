# AI Exercise 02: Customer Churn Prediction

**Goal:** predict which customers are likely to leave, and serve the predictions through an API.
**Stack:** Python, Pandas, Matplotlib, scikit-learn, MLflow, FastAPI, PostgreSQL, Docker Compose.
**Data:** IBM Telco Customer Churn sample dataset (about 7,000 customers).

## 1. Requirements
**Functional:** load and validate data, train and compare models, register the best one, single and batch scoring, show main factors, log predictions, monitor drift.

**Non-functional (targets):** online prediction p95 < 200 ms, batch of 100k rows < 5 min, reproducible training, 99.5% availability, no personal data in logs.

**Back-of-envelope (design assumptions):** 100k customers scored daily is about 1.2 rows/s on average, run as one batch. 100k prediction rows/day x 0.5 KB = 50 MB/day, about 18 GB/year. One machine is enough.

## 2. Architecture
```
CSV -> Validation -> PostgreSQL -> Training pipeline -> MLflow registry
                                                            |
Client -> FastAPI (/predict) <------- loads "production" model
              |
              +-> predictions table -> Drift report
Scheduler -> Batch scoring -> predictions table
```

**Data model**
```
customers(id, tenure, contract, monthly_charges, total_charges, ..., churned)
model_versions(id, mlflow_run_id, metrics JSONB, threshold, status, created_at)
predictions(id, request_id, customer_id, model_version_id, features JSONB,
            probability, created_at, UNIQUE(request_id, customer_id))
outcomes(customer_id, churned, observed_at)
```

**API**
```
POST /v1/predictions            POST /v1/batch-jobs
GET  /v1/batch-jobs/{id}        GET  /v1/models/current
GET  /health
```

## 3. Deep dives
- **Leakage:** split before fitting any preprocessing; put preprocessing and model in one scikit-learn `Pipeline`.
- **Models:** dummy baseline, logistic regression, random forest, gradient boosting. Use stratified cross-validation.
- **Imbalance:** try class weights. Report precision, recall, F1 and PR-AUC, not only accuracy.
- **Threshold:** choose it on validation data from the cost of a missed churner versus an unnecessary offer.
- **Test set:** keep it untouched until the final choice.
- **Explainability:** permutation importance overall; these factors are not proof of cause.
- **Drift:** compare live feature distributions with training data (PSI), and check real outcomes when available.

## 4. Trade-offs
| Choice | Pick | Alternative | Reason |
|---|---|---|---|
| Model | Simplest one near the best score | Deep learning | Small tabular dataset |
| Serving | Batch + REST | Streaming | Churn does not change by the second |
| Tracking | MLflow | Spreadsheet | Reproducible runs and versions |
| Retraining | Manual approval | Fully automatic | Prevents releasing a worse model |

## 5. Failure scenarios
- **Bad input:** reject with 422 and field errors.
- **New category:** encoder ignores unknown values; log a warning.
- **Model fails to load:** `/health` fails and the previous container stays in service.
- **New model is worse:** roll back to the previous registry version.
- **Batch crashes:** rerun safely thanks to the unique `request_id`.

## 6. Documentation
Write `ARCHITECTURE.md` with context, diagram, data model, OpenAPI spec, ADRs, runbook and a model card (data, metrics, limits, bias checks).

## Roadmap
- **Week 1:** data exploration and charts, validation, baseline.
- **Week 2:** model comparison, threshold, MLflow.
- **Week 3:** FastAPI, batch scoring, tests, Docker.
- **Week 4:** drift report, load test with k6, documentation, cloud deploy.

**Done when:** the model clearly beats the baseline on the untouched test set, training reproduces from one command, and k6 confirms the latency target.
