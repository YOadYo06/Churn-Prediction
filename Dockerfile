FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && mkdir -p /mlflow data reports && chown app /mlflow data reports
USER app
ENV MLFLOW_DISABLE_TELEMETRY=true
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]