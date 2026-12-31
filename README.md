# Customer Churn Prediction

Predicts which telecom customers are likely to leave, and serves the predictions through an API.

Python · pandas · scikit-learn · MLflow · FastAPI · PostgreSQL · Docker Compose

```bash
docker compose --profile app up -d --build
docker compose --profile app run --rm api sh -c \
  "python -m churn.data download && python -m churn.load && python -m churn.train && python -m churn.promote 1"
docker compose --profile app restart api          # http://localhost:8000/docs
```

See [ARCHITECTURE.md](ARCHITECTURE.md) and [the model card](docs/model-card.md).