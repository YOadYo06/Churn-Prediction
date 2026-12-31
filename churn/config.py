from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every value can be overridden by an environment variable of the same name."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://churn:churn@localhost:5434/churn"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    model_name: str = "churn"
    artifacts_location: str = ""  # empty = MLflow's default (./mlruns)
    data_path: str = "data/telco.csv"

    seed: int = 42
    # Business assumptions used to choose the decision threshold. Change them to yours.
    cost_missed_churner: float = 500.0
    cost_unneeded_offer: float = 100.0

    api_key: str = "dev-key"
    batch_chunk: int = 5000
    max_attempts: int = 3
    daily_batch_hour: int = 2  # UTC hour of the scheduled batch; -1 turns the schedule off


settings = Settings()