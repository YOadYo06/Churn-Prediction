# Build a Customer Churn Prediction Service

A follow-along guide, like a coding video: each step has the commands (Git Bash), complete files, the reasons, a way to try it, and a commit.

**Stack:** Python 3.13 · pandas · Matplotlib · scikit-learn · MLflow · FastAPI · PostgreSQL · Docker Compose · k6

## What was tested

I built it on Linux with the **real IBM dataset** and ran the tests at every step.

| Tested | Not tested |
|---|---|
| All tests, step by step (PostgreSQL 16) | Building and running the Docker images |
| Training, MLflow server, API, worker, batch, drift on the real data | The GitHub Actions workflow |
| k6 load test and a 100k-row batch | **Windows**: the Windows commands are unverified |

## Results you are aiming for

| On the untouched test set | Offer to everybody | Model |
|---|---|---|
| PR-AUC | 0.265 | 0.646 |
| Assumed cost | 103,500 | 62,300 |

## Roadmap

| Week | Steps |
|---|---|
| 1: data, charts, validation, baseline | 1 to 6 |
| 2: comparison, threshold, MLflow | 7 and 8 |
| 3: API, batch, tests, Docker | 9, 10, 13 |
| 4: drift, metrics, load test, docs | 11, 12, 14, 15 |

Follow the numbers in order.

## Step 0: install the tools

In PowerShell, once (skip what you already have):

```powershell
winget install Git.Git
winget install Python.Python.3.13
winget install Docker.DockerDesktop
winget install Microsoft.VisualStudioCode
winget install GrafanaLabs.k6
```

Restart, start Docker Desktop, open Git Bash:

```bash
echo 'export PYTHONUTF8=1' >> ~/.bashrc && source ~/.bashrc
python --version && docker compose version && k6 version
```

Stop your other projects first: this one uses ports 5434, 8000 and 5000.

## Create the repository

Create an empty GitHub repository named `churn-prediction`, then:

```bash
mkdir -p ~/projects/churn && cd ~/projects/churn
git init -b main
git remote add origin https://github.com/<your-username>/churn-prediction.git
code .
```

Run every command from `~/projects/churn` with the virtual environment active (`source .venv/Scripts/activate`).


---

## Step 1: Project skeleton and PostgreSQL

**Goal:** A database, settings, migrations, the `customers` table and a first test.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn churn/migrations docker tests
touch .gitattributes \
      .gitignore \
      churn/__init__.py \
      churn/config.py \
      churn/db.py \
      churn/migrations/001_customers.sql \
      docker-compose.yml \
      docker/init-test-db.sql \
      pytest.ini \
      requirements.txt \
      tests/conftest.py \
      tests/test_db.py
```

### 1.1 New file: `.gitattributes`

~~~~text
* text=auto eol=lf
~~~~

### 1.2 New file: `.gitignore`

~~~~text
__pycache__/
.venv/
.pytest_cache/
.env
data/
reports/
mlflow.db
mlartifacts/
mlruns/
~~~~

### 1.3 New file: `churn/__init__.py`

Leave it empty.

### 1.4 New file: `churn/config.py`

~~~~python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every value can be overridden by an environment variable of the same name."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://churn:churn@localhost:5434/churn"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    model_name: str = "churn"
    data_path: str = "data/telco.csv"

    seed: int = 42
    # Business assumptions used to choose the decision threshold. Change them to yours.
    cost_missed_churner: float = 500.0
    cost_unneeded_offer: float = 100.0

    api_key: str = "dev-key"
    batch_chunk: int = 5000
    max_attempts: int = 3


settings = Settings()
~~~~

### 1.5 New file: `churn/db.py`

~~~~python
from functools import lru_cache
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from churn.config import settings

MIGRATIONS = Path(__file__).parent / "migrations"


def migrate() -> None:
    """Runs each .sql file once, in name order. The lock stops two processes migrating together."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(42)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        for file in sorted(MIGRATIONS.glob("*.sql")):
            if file.name in done:
                continue
            with conn.transaction():
                conn.execute(file.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (file.name,))


@lru_cache
def pool() -> ConnectionPool:
    """`with pool().connection()` commits on success and rolls back on error."""
    return ConnectionPool(settings.database_url, min_size=1, max_size=10, open=True,
                          kwargs={"row_factory": dict_row})
~~~~

### 1.6 New file: `churn/migrations/001_customers.sql`

~~~~sql
CREATE TABLE customers (
    id                text PRIMARY KEY,
    gender            text    NOT NULL,
    senior_citizen    int     NOT NULL,
    partner           text    NOT NULL,
    dependents        text    NOT NULL,
    tenure            int     NOT NULL,
    phone_service     text    NOT NULL,
    multiple_lines    text    NOT NULL,
    internet_service  text    NOT NULL,
    online_security   text    NOT NULL,
    online_backup     text    NOT NULL,
    device_protection text    NOT NULL,
    tech_support      text    NOT NULL,
    streaming_tv      text    NOT NULL,
    streaming_movies  text    NOT NULL,
    contract          text    NOT NULL,
    paperless_billing text    NOT NULL,
    payment_method    text    NOT NULL,
    monthly_charges   double precision NOT NULL,
    total_charges     double precision NOT NULL,
    churned           boolean          -- NULL = not known yet
);
~~~~

### 1.7 New file: `docker-compose.yml`

~~~~yaml
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: churn
      POSTGRES_PASSWORD: churn
      POSTGRES_DB: churn
    ports: ["5434:5432"]          # 5434, so it does not clash with your other projects
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./docker/init-test-db.sql:/docker-entrypoint-initdb.d/init-test-db.sql:ro
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "churn"]
      interval: 3s
      retries: 20

volumes:
  pgdata:
~~~~

### 1.8 New file: `docker/init-test-db.sql`

~~~~sql
CREATE DATABASE churn_test;
~~~~

### 1.9 New file: `pytest.ini`

~~~~ini
[pytest]
pythonpath = .
testpaths = tests
~~~~

### 1.10 New file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
~~~~

### 1.11 New file: `tests/conftest.py`

~~~~python
import os

# Must run before the application is imported: tests never touch your real data
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "postgresql://churn:churn@localhost:5434/churn_test")

import pytest

from churn.db import migrate, pool


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield
    pool().close()
~~~~

### 1.12 New file: `tests/test_db.py`

~~~~python
from churn.db import migrate, pool


def test_migrations_can_run_twice():
    migrate()
    with pool().connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM customers").fetchone()["n"] >= 0
~~~~

### What to understand

- `config.py` holds every setting. An environment variable with the same name overrides it.
- Each `.sql` file in `migrations/` runs once. Never edit one that already ran; add a new one.
- Tests use a second database, `churn_test`.

### Try it

```bash
cd ~/projects/churn
docker compose up -d
docker compose ps                  # wait for "healthy"
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 1 passed
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "chore: bootstrap project with PostgreSQL and migrations"
git push -u origin main
```


---

## Step 2: CI

**Goal:** Every push runs the tests with a real PostgreSQL.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p .github/workflows
touch .github/workflows/ci.yml
```

### 2.1 New file: `.github/workflows/ci.yml`

~~~~yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    services:
      postgres:
        image: postgres:16
        env:
          POSTGRES_USER: churn
          POSTGRES_PASSWORD: churn
          POSTGRES_DB: churn_test
        ports: ["5434:5432"]
        options: >-
          --health-cmd "pg_isready -U churn" --health-interval 3s --health-retries 20
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install -r requirements.txt
      - run: pytest -q
~~~~

### What to understand

- Set this up first, so every later step is checked automatically.

### Try it

Push, then open the **Actions** tab on GitHub and wait for the green check.

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "ci: run tests with GitHub Actions"
git push
```


---

## Step 3: Get the data and validate it

**Goal:** Download the IBM file and define what a valid customer is.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/data.py \
      churn/schema.py \
      tests/factory.py \
      tests/test_data.py
```

### 3.1 New file: `churn/data.py`

~~~~python
"""Download, read and validate the IBM Telco dataset.

    python -m churn.data download
"""
import csv
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

from pydantic import ValidationError

from churn.config import settings
from churn.schema import Features

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
MAX_BAD_ROWS = 0.01  # above 1 % invalid rows, something is wrong with the file itself


def download(path: str = settings.data_path) -> None:
    """Fetches the file and checks it is exactly the one this project was built with."""
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("the downloaded file is not the expected one (checksum differs)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(content)
    print(f"saved {path}")


def snake(name: str) -> str:
    """customerID -> customer_id, StreamingTV -> streaming_tv"""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


def read_customers(path: str) -> tuple[list[dict], list[str]]:
    """Returns (valid rows, error messages)."""
    rows, errors, seen = [], [], set()
    with open(path, newline="", encoding="utf-8-sig") as file:
        for line, raw in enumerate(csv.DictReader(file), start=2):
            record = {snake(k): v for k, v in raw.items()}
            customer_id = record.pop("customer_id", "").strip()
            churn = record.pop("churn", "").strip()
            try:
                if not customer_id or customer_id in seen:
                    raise ValueError("missing or duplicate customer id")
                if churn not in ("Yes", "No", ""):
                    raise ValueError("churn must be Yes, No or empty")
                features = Features(**record).model_dump()
            except ValidationError as error:
                fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
                errors.append(f"line {line}: invalid {fields}")  # field names only, no values
                continue
            except ValueError as error:
                errors.append(f"line {line}: {error}")
                continue
            seen.add(customer_id)
            rows.append({"id": customer_id, **features,
                         "churned": None if churn == "" else churn == "Yes"})
    if len(errors) > MAX_BAD_ROWS * (len(rows) + len(errors)):
        raise ValueError(f"{len(errors)} invalid rows, for example: {errors[:3]}")
    return rows, errors


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        print(__doc__)
~~~~

### 3.2 New file: `churn/schema.py`

~~~~python
"""ONE definition of a valid customer, used for the training CSV and for the API.
If the two used different rules, the model would see different data in production."""
import logging

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

log = logging.getLogger(__name__)

YES_NO = {"Yes", "No"}
INTERNET_ADDON = {"Yes", "No", "No internet service"}
KNOWN = {
    "gender": {"Female", "Male"},
    "partner": YES_NO,
    "dependents": YES_NO,
    "phone_service": YES_NO,
    "multiple_lines": {"Yes", "No", "No phone service"},
    "internet_service": {"DSL", "Fiber optic", "No"},
    "online_security": INTERNET_ADDON,
    "online_backup": INTERNET_ADDON,
    "device_protection": INTERNET_ADDON,
    "tech_support": INTERNET_ADDON,
    "streaming_tv": INTERNET_ADDON,
    "streaming_movies": INTERNET_ADDON,
    "contract": {"Month-to-month", "One year", "Two year"},
    "paperless_billing": YES_NO,
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer (automatic)",
                       "Credit card (automatic)"},
}
CATEGORICAL = list(KNOWN)
NUMERIC = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
FEATURES = NUMERIC + CATEGORICAL


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    gender: str = Field(min_length=1, max_length=50)
    senior_citizen: int = Field(ge=0, le=1)
    partner: str = Field(min_length=1, max_length=50)
    dependents: str = Field(min_length=1, max_length=50)
    tenure: int = Field(ge=0, le=120, description="months as a customer")
    phone_service: str = Field(min_length=1, max_length=50)
    multiple_lines: str = Field(min_length=1, max_length=50)
    internet_service: str = Field(min_length=1, max_length=50)
    online_security: str = Field(min_length=1, max_length=50)
    online_backup: str = Field(min_length=1, max_length=50)
    device_protection: str = Field(min_length=1, max_length=50)
    tech_support: str = Field(min_length=1, max_length=50)
    streaming_tv: str = Field(min_length=1, max_length=50)
    streaming_movies: str = Field(min_length=1, max_length=50)
    contract: str = Field(min_length=1, max_length=50)
    paperless_billing: str = Field(min_length=1, max_length=50)
    payment_method: str = Field(min_length=1, max_length=50)
    monthly_charges: float = Field(ge=0, le=1000, allow_inf_nan=False)
    total_charges: float = Field(ge=0, le=100_000, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def blank_total_for_new_customers(cls, data):
        # In the IBM file, customers with tenure 0 have an empty TotalCharges: they paid nothing yet
        if isinstance(data, dict) and str(data.get("total_charges", "x")).strip() == "":
            if str(data.get("tenure")).strip() == "0":
                data = {**data, "total_charges": 0}
        return data

    @field_validator(*CATEGORICAL)
    @classmethod
    def warn_on_new_category(cls, value: str, info: ValidationInfo) -> str:
        # Not an error: the encoder ignores unknown values. But someone should know.
        if value not in KNOWN[info.field_name]:
            log.warning("unknown category in field %s", info.field_name)  # never log the value
        return value
~~~~

### 3.3 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
~~~~

### 3.4 New file: `tests/factory.py`

~~~~python
"""Invents customers for tests, so tests never need the real file or the internet.
Short tenure + monthly contract + fiber means more churn, so a model can learn something."""
import csv
import random

from churn.schema import KNOWN


def customer(number: int, rng: random.Random) -> dict:
    features = {name: rng.choice(sorted(values)) for name, values in KNOWN.items()}
    tenure = rng.randint(0, 72)
    monthly = round(rng.uniform(20, 110), 2)
    risk = 0.05 + 0.4 * (features["contract"] == "Month-to-month") + 0.25 * (tenure < 12)
    risk += 0.15 * (features["internet_service"] == "Fiber optic")
    return {"id": f"T{number:05d}", **features, "senior_citizen": rng.randint(0, 1), "tenure": tenure,
            "monthly_charges": monthly, "total_charges": round(monthly * tenure, 2),
            "churned": rng.random() < risk}


def customers(count: int = 600, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    return [customer(i, rng) for i in range(count)]


def write_csv(path, rows: list[dict]) -> str:
    """Writes rows with the same column names as the IBM file."""
    names = {"id": "customerID", "senior_citizen": "SeniorCitizen", "streaming_tv": "StreamingTV",
             "churned": "Churn"}
    header = [names.get(k, "".join(p.capitalize() for p in k.split("_"))) for k in rows[0]]
    header = [h[0].lower() + h[1:] if h in ("Gender", "Tenure") else h for h in header]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow([("Yes" if v else "No") if k == "churned" else v for k, v in row.items()])
    return str(path)
~~~~

### 3.5 New file: `tests/test_data.py`

~~~~python
import pytest
from pydantic import ValidationError

from churn.data import read_customers, snake
from churn.schema import Features
from tests import factory

VALID = {k: v for k, v in factory.customers(1)[0].items() if k not in ("id", "churned")}


def test_column_names():
    assert [snake(n) for n in ("customerID", "SeniorCitizen", "StreamingTV")] == [
        "customer_id", "senior_citizen", "streaming_tv"]


def test_csv_is_read(tmp_path):
    rows, errors = read_customers(factory.write_csv(tmp_path / "c.csv", factory.customers(50)))
    assert len(rows) == 50 and errors == []


def test_blank_total_charges_is_allowed_only_for_new_customers():
    assert Features(**{**VALID, "tenure": 0, "total_charges": " "}).total_charges == 0
    with pytest.raises(ValidationError):
        Features(**{**VALID, "tenure": 5, "total_charges": " "})


def test_bad_values_are_rejected_but_new_categories_are_kept(caplog):
    with pytest.raises(ValidationError):
        Features(**{**VALID, "monthly_charges": -1})
    with pytest.raises(ValidationError):
        Features(**{**VALID, "surprise": 1})
    assert Features(**{**VALID, "payment_method": "Crypto"}).payment_method == "Crypto"
    assert "unknown category in field payment_method" in caplog.text
    assert "Crypto" not in caplog.text


def test_a_mostly_broken_file_is_refused(tmp_path):
    rows = factory.customers(20)
    for row in rows[:5]:
        row["tenure"] = -3
    with pytest.raises(ValueError, match="5 invalid rows"):
        read_customers(factory.write_csv(tmp_path / "bad.csv", rows))
~~~~

### What to understand

- **One schema** (`Features`) validates both the training file and API requests. Two sets of rules would mean the model sees different data in production.
- 11 customers have `tenure = 0` and a blank `TotalCharges`. They have paid nothing yet, so it becomes 0. Any other blank is an error.
- A **new category** is accepted with a warning; an **impossible number** is rejected.
- The checksum proves you train on the same file I did.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 6 passed
python -m churn.data download      # saved data/telco.csv
head -3 data/telco.csv
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(data): download and validate the Telco dataset"
git push
```


---

## Step 4: Load into PostgreSQL

**Goal:** 7,043 validated customers in the database.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/load.py \
      tests/test_load.py
```

### 4.1 New file: `churn/load.py`

~~~~python
"""Validates a CSV and writes it into PostgreSQL. Safe to run again: rows are updated, not duplicated.

    python -m churn.load                 # loads DATA_PATH
"""
import sys

from churn.config import settings
from churn.data import read_customers
from churn.db import migrate, pool
from churn.schema import FEATURES

COLUMNS = ["id", *FEATURES, "churned"]


def load(path: str) -> tuple[int, int]:
    migrate()
    rows, errors = read_customers(path)
    updates = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS[1:])
    sql = (f"INSERT INTO customers ({', '.join(COLUMNS)}) "
           f"VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
           f"ON CONFLICT (id) DO UPDATE SET {updates}")  # column names come from our code, never from input
    with pool().connection() as conn, conn.cursor() as cursor:  # one transaction: all or nothing
        cursor.executemany(sql, rows)
    for message in errors[:10]:
        print("skipped", message)
    return len(rows), len(errors)


if __name__ == "__main__":
    loaded, skipped = load(sys.argv[1] if len(sys.argv) > 1 else settings.data_path)
    print(f"loaded {loaded} customers, skipped {skipped}")
    pool().close()
~~~~

### 4.2 New file: `tests/test_load.py`

~~~~python
from churn.db import pool
from churn.load import load
from tests import factory


def test_loading_twice_does_not_duplicate(tmp_path):
    path = factory.write_csv(tmp_path / "c.csv", factory.customers(30, seed=9))
    with pool().connection() as conn:
        conn.execute("DELETE FROM customers")
    assert load(path) == (30, 0)
    load(path)
    with pool().connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM customers").fetchone()["n"] == 30
~~~~

### What to understand

- **Upsert** (`ON CONFLICT ... DO UPDATE`): running the load twice does not duplicate anything.
- One transaction: either the whole file is loaded or nothing.

### Try it

```bash
pytest -q                          # 7 passed
python -m churn.load               # loaded 7043 customers, skipped 0
docker compose exec postgres psql -U churn -c "select churned, count(*) from customers group by 1"
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(data): load validated customers into PostgreSQL"
git push
```


---

## Step 5: Explore the data

**Goal:** See who leaves before building any model.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/dataset.py \
      churn/explore.py \
      tests/test_explore.py
```

### 5.1 New file: `churn/dataset.py`

~~~~python
"""Reads labelled customers from PostgreSQL as a DataFrame."""
import pandas as pd

from churn.db import pool
from churn.schema import FEATURES


def labelled_customers() -> pd.DataFrame:
    with pool().connection() as conn:
        rows = conn.execute(
            f"SELECT id, {', '.join(FEATURES)}, churned FROM customers "
            "WHERE churned IS NOT NULL ORDER BY id"  # a fixed order makes the split reproducible
        ).fetchall()
    if not rows:
        raise SystemExit("no labelled customers: run `python -m churn.load` first")
    return pd.DataFrame(rows)
~~~~

### 5.2 New file: `churn/explore.py`

~~~~python
"""Week 1: look at the data before modelling.   python -m churn.explore   -> reports/*.png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from churn.dataset import labelled_customers


def explore(frame: pd.DataFrame, out: Path = Path("reports")) -> list[Path]:
    out.mkdir(exist_ok=True)
    files = []

    def save(name: str) -> None:
        files.append(out / f"{name}.png")
        plt.tight_layout()
        plt.savefig(files[-1], dpi=120)
        plt.close()

    for column in ["contract", "internet_service", "payment_method", "senior_citizen"]:
        rate = frame.groupby(column)["churned"].mean().sort_values()
        rate.plot.barh(figsize=(7, 3), title=f"Churn rate by {column}")
        plt.xlabel("share of customers who left")
        save(f"churn_by_{column}")

    for column in ["tenure", "monthly_charges"]:
        plt.figure(figsize=(7, 3))
        for churned, label in ((False, "stayed"), (True, "left")):
            plt.hist(frame[frame["churned"] == churned][column], bins=30, alpha=0.6, label=label)
        plt.title(column)
        plt.legend()
        save(f"hist_{column}")
    return files


if __name__ == "__main__":
    data = labelled_customers()
    print(f"{len(data)} customers, {data['churned'].mean():.1%} left")
    for column in ["contract", "internet_service"]:
        print(data.groupby(column)["churned"].mean().round(3).to_string(), "\n")
    for file in explore(data):
        print("wrote", file)
~~~~

### 5.3 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
matplotlib==3.11.2
~~~~

### 5.4 New file: `tests/test_explore.py`

~~~~python
import pandas as pd

from churn.explore import explore
from tests import factory


def test_charts_are_written(tmp_path):
    files = explore(pd.DataFrame(factory.customers(100)), tmp_path)
    assert len(files) == 6 and all(f.stat().st_size > 1000 for f in files)
~~~~

### What to understand

- 26.5 % of customers left. So a model that says "nobody leaves" is 73.5 % accurate and useless: **accuracy misleads here**.
- Month-to-month contracts: 42.7 % left, against 2.8 % for two-year contracts. Fiber: 41.9 %.
- These are associations. They do not prove that changing the contract would keep the customer.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 8 passed
python -m churn.explore            # then open the PNG files in reports/
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(explore): churn charts with Matplotlib"
git push
```


---

## Step 6: Split, pipeline, baseline

**Goal:** A fair way to measure, and a score to beat.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/pipeline.py \
      churn/split.py \
      churn/train.py \
      tests/test_split.py
```

### 6.1 Replace the whole file: `churn/db.py`

~~~~python
import atexit
from functools import lru_cache
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from churn.config import settings

MIGRATIONS = Path(__file__).parent / "migrations"


def migrate() -> None:
    """Runs each .sql file once, in name order. The lock stops two processes migrating together."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(42)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        for file in sorted(MIGRATIONS.glob("*.sql")):
            if file.name in done:
                continue
            with conn.transaction():
                conn.execute(file.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (file.name,))


@lru_cache
def pool() -> ConnectionPool:
    """`with pool().connection()` commits on success and rolls back on error."""
    connections = ConnectionPool(settings.database_url, min_size=1, max_size=10, open=True,
                                 kwargs={"row_factory": dict_row})
    atexit.register(connections.close)  # scripts exit cleanly
    return connections
~~~~

### 6.2 New file: `churn/pipeline.py`

~~~~python
"""Preprocessing and model live in ONE Pipeline, so preprocessing is learned from training rows only
and exactly the same steps run in production."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.schema import CATEGORICAL, NUMERIC


def make_pipeline(model) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidates(seed: int) -> dict:
    """Ordered from simplest to most complex. The order is used to break near-ties."""
    return {
        "logistic": make_pipeline(LogisticRegression(max_iter=2000)),
        "logistic_balanced": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, random_state=seed)),
        "gradient_boosting": make_pipeline(HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=200, random_state=seed)),
    }


def baseline() -> Pipeline:
    return make_pipeline(DummyClassifier(strategy="prior"))  # always predicts the average churn rate
~~~~

### 6.3 New file: `churn/split.py`

~~~~python
"""60 % train (fit), 20 % validation (choose the threshold), 20 % test (look once, at the end)."""
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.schema import FEATURES


@dataclass
class Split:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_val: pd.DataFrame
    y_val: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series


def split(frame: pd.DataFrame, seed: int) -> Split:
    x, y = frame[FEATURES], frame["churned"].astype(int)
    # stratify keeps the same share of churners in every part
    x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=seed)
    return Split(x_train, y_train, x_val, y_val, x_test, y_test)
~~~~

### 6.4 New file: `churn/train.py`

~~~~python
"""Week 1: a baseline to beat.   python -m churn.train"""
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import settings
from churn.dataset import labelled_customers
from churn.pipeline import baseline, candidates
from churn.split import split


def cv_pr_auc(pipeline, x, y, seed: int) -> float:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(pipeline, x, y, cv=folds, scoring="average_precision").mean())


if __name__ == "__main__":
    data = split(labelled_customers(), settings.seed)
    for name, pipeline in [("dummy", baseline()), ("logistic", candidates(settings.seed)["logistic"])]:
        print(f"{name:10} PR-AUC {cv_pr_auc(pipeline, data.x_train, data.y_train, settings.seed):.3f}")
~~~~

### 6.5 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
matplotlib==3.11.2
scikit-learn==1.10.0
~~~~

### 6.6 New file: `tests/test_split.py`

~~~~python
import pandas as pd

from churn.pipeline import baseline, candidates
from churn.split import split
from churn.train import cv_pr_auc
from tests import factory


def test_split_is_reproducible_stratified_and_disjoint():
    frame = pd.DataFrame(factory.customers(500))
    a, b = split(frame, 42), split(frame, 42)
    assert a.x_test.index.equals(b.x_test.index)
    assert not set(a.x_train.index) & (set(a.x_val.index) | set(a.x_test.index))
    assert abs(a.y_train.mean() - a.y_test.mean()) < 0.03


def test_logistic_regression_beats_the_baseline_and_accepts_new_categories():
    data = split(pd.DataFrame(factory.customers(800)), 42)
    model = candidates(42)["logistic"]
    assert cv_pr_auc(model, data.x_train, data.y_train, 42) > cv_pr_auc(baseline(), data.x_train, data.y_train, 42) + 0.1
    model.fit(data.x_train, data.y_train)
    new = data.x_test.head(1).assign(payment_method="Crypto")
    assert 0 <= model.predict_proba(new)[0, 1] <= 1
~~~~

### What to understand

- **Leakage:** we split first. The scaler and encoder are inside the `Pipeline`, so they learn from training rows only.
- **Three parts:** train fits, validation chooses the threshold, test is used at the very end.
- **PR-AUC** measures how well churners are ranked at the top. Random guessing scores about 0.265 here (the churn rate).
- **Cross-validation:** 5 different train/check rounds inside the training part, then the average.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 10 passed
python -m churn.train
```
You should see about `dummy 0.265` and `logistic 0.669`.

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(model): split, pipeline and baseline"
git push
```


---

## Step 7: Compare models, choose the threshold

**Goal:** Pick a model, decide when to call someone a risk, and look at the test set.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/evaluate.py \
      tests/test_train.py
```

### 7.1 New file: `churn/evaluate.py`

~~~~python
"""Metrics and the decision threshold."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)


def cost(y, probability, threshold: float, missed: float, offer: float) -> float:
    """Money lost: churners we missed, plus offers sent to people who would have stayed."""
    predicted = probability >= threshold
    y = np.asarray(y).astype(bool)
    return float(missed * np.sum(y & ~predicted) + offer * np.sum(~y & predicted))


def choose_threshold(y, probability, missed: float, offer: float) -> float:
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    return float(min(grid, key=lambda t: cost(y, probability, t, missed, offer)))


def metrics(y, probability, threshold: float) -> dict:
    predicted = probability >= threshold
    return {
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),  # lower = better probabilities
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "accuracy": float(np.mean(predicted == np.asarray(y).astype(bool))),
    }
~~~~

### 7.2 Replace the whole file: `churn/train.py`

~~~~python
"""Compare models, choose a threshold, then look at the test set once.   python -m churn.train"""
from dataclasses import dataclass

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.dataset import labelled_customers
from churn.evaluate import choose_threshold, cost, metrics
from churn.pipeline import baseline, candidates
from churn.split import Split, split

NEAR = 0.01  # a simpler model wins if it is this close to the best PR-AUC


@dataclass
class Result:
    name: str
    model: Pipeline
    threshold: float
    cv_scores: dict
    test: dict
    baseline_test: dict
    groups: dict
    factors: dict
    data: Split


def cv_pr_auc(pipeline, x, y, seed: int) -> float:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(pipeline, x, y, cv=folds, scoring="average_precision").mean())


def pick(scores: dict) -> str:
    """`scores` is ordered from simplest to most complex."""
    best = max(scores.values())
    return next(name for name, score in scores.items() if score >= best - NEAR)


def train(frame: pd.DataFrame, seed: int = settings.seed) -> Result:
    data = split(frame, seed)
    models = candidates(seed)

    # 1. Choose the model with cross-validation on the training part only
    scores = {name: cv_pr_auc(m, data.x_train, data.y_train, seed) for name, m in models.items()}
    name = pick(scores)
    model = models[name].fit(data.x_train, data.y_train)

    # 2. Choose the threshold on the validation part
    missed, offer = settings.cost_missed_churner, settings.cost_unneeded_offer
    threshold = choose_threshold(data.y_val, model.predict_proba(data.x_val)[:, 1], missed, offer)

    # 3. Which columns matter? Shuffle one at a time and see how much the score drops
    drop = permutation_importance(model, data.x_val, data.y_val, scoring="average_precision",
                                  n_repeats=10, random_state=seed)
    factors = dict(sorted(((c, float(v)) for c, v in zip(data.x_val.columns, drop.importances_mean)),
                          key=lambda item: item[1], reverse=True))

    # 4. Only now: the test set
    probability = model.predict_proba(data.x_test)[:, 1]
    test = metrics(data.y_test, probability, threshold)
    test["cost"] = cost(data.y_test, probability, threshold, missed, offer)
    dummy = baseline().fit(data.x_train, data.y_train).predict_proba(data.x_test)[:, 1]
    dummy_threshold = choose_threshold(data.y_train, dummy[:1].repeat(len(data.y_train)), missed, offer)
    baseline_test = metrics(data.y_test, dummy, dummy_threshold)
    baseline_test["cost"] = cost(data.y_test, dummy, dummy_threshold, missed, offer)

    # Bias check: does the model work equally well for each group?
    groups = {}
    for column in ("gender", "senior_citizen"):
        for value in sorted(data.x_test[column].unique()):
            mask = (data.x_test[column] == value).to_numpy()
            y, p = data.y_test[mask], probability[mask]
            if y.nunique() == 2:
                part = metrics(y, p, threshold)
                groups[f"{column}={value}"] = {"rows": int(mask.sum()), "churn_rate": float(y.mean()),
                                               "recall": part["recall"], "precision": part["precision"]}
    return Result(name, model, threshold, scores, test, baseline_test, groups, factors, data)


def report(result: Result) -> None:
    for name, score in result.cv_scores.items():
        print(f"  cv PR-AUC {name:18} {score:.3f}")
    print(f"chosen: {result.name}, threshold {result.threshold}")
    for label, values in (("baseline", result.baseline_test), ("model", result.test)):
        print(f"  test {label:9}", "  ".join(f"{k} {v:.3f}" for k, v in values.items() if k != "cost"),
              f" cost {values['cost']:.0f}")
    print("main factors:", ", ".join(list(result.factors)[:5]))
    for group, values in result.groups.items():
        print(f"  {group:18} rows {values['rows']:5}  recall {values['recall']:.3f}  "
              f"precision {values['precision']:.3f}")


if __name__ == "__main__":
    report(train(labelled_customers()))
~~~~

### 7.3 Replace the whole file: `tests/test_split.py`

~~~~python
import pandas as pd

from churn.pipeline import baseline, candidates
from churn.split import split
from churn.train import cv_pr_auc  # noqa
from tests import factory


def test_split_is_reproducible_stratified_and_disjoint():
    frame = pd.DataFrame(factory.customers(500))
    a, b = split(frame, 42), split(frame, 42)
    assert a.x_test.index.equals(b.x_test.index)
    assert not set(a.x_train.index) & (set(a.x_val.index) | set(a.x_test.index))
    assert abs(a.y_train.mean() - a.y_test.mean()) < 0.03


def test_logistic_regression_beats_the_baseline_and_accepts_new_categories():
    data = split(pd.DataFrame(factory.customers(800)), 42)
    model = candidates(42)["logistic"]
    assert cv_pr_auc(model, data.x_train, data.y_train, 42) > cv_pr_auc(baseline(), data.x_train, data.y_train, 42) + 0.1
    model.fit(data.x_train, data.y_train)
    new = data.x_test.head(1).assign(payment_method="Crypto")
    assert 0 <= model.predict_proba(new)[0, 1] <= 1
~~~~

### 7.4 New file: `tests/test_train.py`

~~~~python
import numpy as np
import pandas as pd

from churn.evaluate import choose_threshold, cost
from churn.train import pick, train
from tests import factory


def test_expensive_misses_lower_the_threshold():
    rng = np.random.default_rng(0)
    probability = rng.uniform(size=2000)
    y = rng.uniform(size=2000) < probability
    assert choose_threshold(y, probability, 500, 100) < choose_threshold(y, probability, 100, 100)
    assert cost([1, 0], np.array([0.1, 0.9]), 0.5, missed=500, offer=100) == 600


def test_the_simplest_near_best_model_is_picked():
    assert pick({"simple": 0.655, "complex": 0.660}) == "simple"
    assert pick({"simple": 0.60, "complex": 0.66}) == "complex"


def test_training_beats_the_baseline_and_is_reproducible():
    frame = pd.DataFrame(factory.customers(900))
    first, second = train(frame, 42), train(frame, 42)
    assert first.test == second.test and first.threshold == second.threshold
    assert first.test["pr_auc"] > first.baseline_test["pr_auc"] + 0.1
    assert first.test["cost"] < first.baseline_test["cost"]
~~~~

### What to understand

- All four models score 0.667 to 0.672, so the rule picks the **simplest** one: logistic regression.
- **Class weights** (`logistic_balanced`) did not improve PR-AUC.
- **Threshold:** a missed churner costs 500 and a useless offer 100 (my assumptions, change them in `config.py`). That gives **0.16**, not 0.5.
- **Baseline cost** 103,500 (offer everyone) against **model cost** 62,300. Recall 0.89, precision 0.44: we catch most leavers and accept extra offers.
- **Permutation importance:** shuffle a column and see how much the score drops.
- Once you have seen the test score, do not keep tuning to improve it. It stops being a fair test.

### Try it

```bash
pytest -q                          # 13 passed
python -m churn.train
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(model): compare models, choose threshold, evaluate on the test set"
git push
```


---

## Step 8: MLflow: tracking and registry

**Goal:** Every training run is recorded; a person decides which model goes live.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn churn/migrations tests
touch churn/migrations/002_models.sql \
      churn/promote.py \
      churn/registry.py \
      tests/test_registry.py
```

### 8.1 Replace the whole file: `churn/config.py`

~~~~python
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


settings = Settings()
~~~~

### 8.2 New file: `churn/migrations/002_models.sql`

~~~~sql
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
~~~~

### 8.3 New file: `churn/promote.py`

~~~~python
"""python -m churn.promote <version> [--force]"""
import sys

from churn.db import migrate, pool
from churn.registry import promote

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or not args[0].isdigit():
        raise SystemExit(__doc__)
    migrate()
    promote(int(args[0]), force="--force" in args)
    print(f"version {args[0]} is now in production (restart the API to load it)")
    pool().close()
~~~~

### 8.4 New file: `churn/registry.py`

~~~~python
"""Saves models in MLflow and records in PostgreSQL which one is in production."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
from mlflow import MlflowClient
from psycopg.types.json import Jsonb
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.db import pool
from churn.train import Result

# MLflow stores models with "skops", which refuses unknown types (safer than pickle).
# These are the internal tree types of scikit-learn that our candidates use.
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


class NoModel(Exception):
    pass


@dataclass
class LoadedModel:
    id: int            # row in model_versions
    version: int       # version in the MLflow registry
    pipeline: Pipeline
    threshold: float
    model_type: str
    metrics: dict
    run_id: str


def use_tracking_server() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if not mlflow.get_experiment_by_name("churn"):
        mlflow.create_experiment("churn", artifact_location=settings.artifacts_location or None)
    mlflow.set_experiment("churn")


def data_fingerprint(result: Result) -> str:
    """Changes if any training, validation or test value changes."""
    data = result.data
    text = "".join(part.to_csv() for part in (data.x_train, data.y_train, data.x_val, data.y_val,
                                              data.x_test, data.y_test))
    return hashlib.sha256(text.encode()).hexdigest()


def register(result: Result) -> int:
    """One MLflow run + one new model version with status 'candidate'."""
    use_tracking_server()
    with mlflow.start_run(run_name=result.name) as run:
        mlflow.log_params({"model": result.name, "seed": settings.seed, "threshold": result.threshold,
                           "cost_missed_churner": settings.cost_missed_churner,
                           "cost_unneeded_offer": settings.cost_unneeded_offer,
                           "data_sha256": data_fingerprint(result)})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.test.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in result.baseline_test.items()})
        mlflow.log_metrics({f"cv_pr_auc_{k}": v for k, v in result.cv_scores.items()})
        mlflow.log_dict({"groups": result.groups, "factors": result.factors}, "report.json")
        info = mlflow.sklearn.log_model(result.model, name="model", registered_model_name=settings.model_name,
                                        skops_trusted_types=TRUSTED_TYPES)
    version = int(info.registered_model_version)
    summary = {"test": result.test, "baseline": result.baseline_test, "factors": result.factors}
    with pool().connection() as conn:
        conn.execute(
            "INSERT INTO model_versions (mlflow_run_id, mlflow_version, model_type, metrics, threshold) "
            "VALUES (%s, %s, %s, %s, %s)",
            (run.info.run_id, version, result.name, Jsonb(summary), result.threshold))
    return version


def promote(version: int, force: bool = False) -> None:
    """Manual approval. Rolling back = promoting an older version with --force."""
    use_tracking_server()
    with pool().connection() as conn:  # one transaction
        conn.execute("LOCK TABLE model_versions IN SHARE ROW EXCLUSIVE MODE")  # one promotion at a time
        new = conn.execute("SELECT * FROM model_versions WHERE mlflow_version = %s", (version,)).fetchone()
        if not new:
            raise NoModel(f"version {version} does not exist")
        old = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
        if old and not force and new["metrics"]["test"]["pr_auc"] < old["metrics"]["test"]["pr_auc"] - 0.005:
            raise ValueError("the new model has a lower test PR-AUC than production; use --force to insist")
        conn.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'production'")
        conn.execute("UPDATE model_versions SET status = 'production' WHERE id = %s", (new["id"],))
        MlflowClient().set_registered_model_alias(settings.model_name, "production", str(version))


def production_row() -> dict:
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
    if not row:
        raise NoModel("no production model yet: train, then promote")
    return row


def load(row: dict | None = None) -> LoadedModel:
    """Loads the production model, or the version described by `row`."""
    row = row or production_row()
    use_tracking_server()
    pipeline = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{row['mlflow_version']}")
    return LoadedModel(row["id"], row["mlflow_version"], pipeline, row["threshold"], row["model_type"],
                       row["metrics"], row["mlflow_run_id"])
~~~~

### 8.5 Replace the whole file: `churn/train.py`

~~~~python
"""Compare models, choose a threshold, then look at the test set once, and register the result.

    python -m churn.train
"""
from dataclasses import dataclass

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.dataset import labelled_customers
from churn.db import migrate
from churn.evaluate import choose_threshold, cost, metrics
from churn.pipeline import baseline, candidates
from churn.split import Split, split

NEAR = 0.01  # a simpler model wins if it is this close to the best PR-AUC


@dataclass
class Result:
    name: str
    model: Pipeline
    threshold: float
    cv_scores: dict
    test: dict
    baseline_test: dict
    groups: dict
    factors: dict
    data: Split


def cv_pr_auc(pipeline, x, y, seed: int) -> float:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(pipeline, x, y, cv=folds, scoring="average_precision").mean())


def pick(scores: dict) -> str:
    """`scores` is ordered from simplest to most complex."""
    best = max(scores.values())
    return next(name for name, score in scores.items() if score >= best - NEAR)


def train(frame: pd.DataFrame, seed: int = settings.seed) -> Result:
    data = split(frame, seed)
    models = candidates(seed)

    # 1. Choose the model with cross-validation on the training part only
    scores = {name: cv_pr_auc(m, data.x_train, data.y_train, seed) for name, m in models.items()}
    name = pick(scores)
    model = models[name].fit(data.x_train, data.y_train)

    # 2. Choose the threshold on the validation part
    missed, offer = settings.cost_missed_churner, settings.cost_unneeded_offer
    threshold = choose_threshold(data.y_val, model.predict_proba(data.x_val)[:, 1], missed, offer)

    # 3. Which columns matter? Shuffle one at a time and see how much the score drops
    drop = permutation_importance(model, data.x_val, data.y_val, scoring="average_precision",
                                  n_repeats=10, random_state=seed)
    factors = dict(sorted(((c, float(v)) for c, v in zip(data.x_val.columns, drop.importances_mean)),
                          key=lambda item: item[1], reverse=True))

    # 4. Only now: the test set
    probability = model.predict_proba(data.x_test)[:, 1]
    test = metrics(data.y_test, probability, threshold)
    test["cost"] = cost(data.y_test, probability, threshold, missed, offer)
    dummy = baseline().fit(data.x_train, data.y_train).predict_proba(data.x_test)[:, 1]
    dummy_threshold = choose_threshold(data.y_train, dummy[:1].repeat(len(data.y_train)), missed, offer)
    baseline_test = metrics(data.y_test, dummy, dummy_threshold)
    baseline_test["cost"] = cost(data.y_test, dummy, dummy_threshold, missed, offer)

    # Bias check: does the model work equally well for each group?
    groups = {}
    for column in ("gender", "senior_citizen"):
        for value in sorted(data.x_test[column].unique()):
            mask = (data.x_test[column] == value).to_numpy()
            y, p = data.y_test[mask], probability[mask]
            if y.nunique() == 2:
                part = metrics(y, p, threshold)
                groups[f"{column}={value}"] = {"rows": int(mask.sum()), "churn_rate": float(y.mean()),
                                               "recall": part["recall"], "precision": part["precision"]}
    return Result(name, model, threshold, scores, test, baseline_test, groups, factors, data)


def report(result: Result) -> None:
    for name, score in result.cv_scores.items():
        print(f"  cv PR-AUC {name:18} {score:.3f}")
    print(f"chosen: {result.name}, threshold {result.threshold}")
    for label, values in (("baseline", result.baseline_test), ("model", result.test)):
        print(f"  test {label:9}", "  ".join(f"{k} {v:.3f}" for k, v in values.items() if k != "cost"),
              f" cost {values['cost']:.0f}")
    print("main factors:", ", ".join(list(result.factors)[:5]))
    for group, values in result.groups.items():
        print(f"  {group:18} rows {values['rows']:5}  recall {values['recall']:.3f}  "
              f"precision {values['precision']:.3f}")


def main() -> None:
    from churn.registry import register  # imported here: registry imports this module

    migrate()
    result = train(labelled_customers())
    report(result)
    version = register(result)
    print(f"registered version {version}; to use it: python -m churn.promote {version}")


if __name__ == "__main__":
    main()
~~~~

### 8.6 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
matplotlib==3.11.2
scikit-learn==1.10.0
mlflow==3.19.0
~~~~

### 8.7 Replace the whole file: `tests/conftest.py`

~~~~python
import os
import tempfile
from pathlib import Path

# Must run before the application is imported: tests never touch your real data
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "postgresql://churn:churn@localhost:5434/churn_test")
tmp = Path(tempfile.mkdtemp())
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
os.environ["ARTIFACTS_LOCATION"] = (tmp / "artifacts").as_uri()

import pandas as pd
import pytest

from churn.db import migrate, pool
from tests import factory


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield
    pool().close()


@pytest.fixture(scope="session")
def trained():
    from churn.train import train

    return train(pd.DataFrame(factory.customers(900)), 42)


@pytest.fixture
def production(trained):
    """A clean database with one trained model in production. Returns its version."""
    from churn.registry import promote, register

    with pool().connection() as conn:
        conn.execute("DELETE FROM model_versions")
    version = register(trained)
    promote(version)
    return version
~~~~

### 8.8 New file: `tests/test_registry.py`

~~~~python
import pytest

from churn import registry
from churn.db import pool
from churn.pipeline import candidates


def statuses():
    with pool().connection() as conn:
        return dict((r["mlflow_version"], r["status"]) for r in conn.execute("SELECT * FROM model_versions"))


def test_register_promote_load_and_roll_back(production, trained):
    second = registry.register(trained)
    assert statuses() == {production: "production", second: "candidate"}
    registry.promote(second)
    assert statuses() == {production: "archived", second: "production"}
    registry.promote(production, force=True)  # roll back
    model = registry.load()
    assert model.version == production
    assert 0 <= model.pipeline.predict_proba(trained.data.x_test.head(1))[0, 1] <= 1


def test_a_worse_model_needs_force(production, trained):
    worse = registry.register(trained)
    with pool().connection() as conn:
        conn.execute("UPDATE model_versions SET metrics = jsonb_set(metrics, '{test,pr_auc}', '0.1') "
                     "WHERE mlflow_version = %s", (worse,))
    with pytest.raises(ValueError, match="lower test PR-AUC"):
        registry.promote(worse)


@pytest.mark.parametrize("name", list(candidates(1)))
def test_every_candidate_type_can_be_saved_and_loaded(name, trained, monkeypatch):
    data = trained.data
    monkeypatch.setattr(trained, "model", candidates(1)[name].fit(data.x_train, data.y_train))
    version = registry.register(trained)
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE mlflow_version = %s", (version,)).fetchone()
    assert registry.load(row).pipeline.predict_proba(data.x_test.head(2)).shape == (2, 2)
~~~~

### What to understand

- A **run** stores parameters, metrics and files. A **model version** is a saved model. A new one is only a *candidate*.
- `promote` refuses a clearly worse model unless you add `--force`, which is also how you roll back.
- A unique index allows only one `production` row, even if two people promote at once.
- MLflow saves models with `skops`, which refuses unknown types. When I tested it, random forest and gradient boosting **failed to load** until their tree types were listed in `TRUSTED_TYPES`. A test now covers all four.
- Same data, seed and library versions give the same result. That is reproducibility.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 19 passed (slower now)
python -m churn.train              # registered version 1
python -m churn.promote 1
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000, Ctrl+C to stop
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(registry): track runs in MLflow and promote models manually"
git push
```


---

## Step 9: FastAPI: predictions

**Goal:** Score one customer over HTTP and log it.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn churn/migrations tests
touch churn/api.py \
      churn/migrations/003_predictions.sql \
      churn/scoring.py \
      tests/test_api.py
```

### 9.1 New file: `churn/api.py`

~~~~python
import logging
import secrets
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from churn import registry
from churn.config import settings
from churn.db import migrate, pool
from churn.schema import Features
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    migrate()
    try:
        app.state.model = registry.load()  # loaded once, not on every request
    except Exception:
        log.exception("no model loaded")
        app.state.model = None
    yield


def require_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


def current_model(request: Request) -> registry.LoadedModel:
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    return request.app.state.model


app = FastAPI(title="Churn API", lifespan=lifespan)
v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    customer_id: str = Field(min_length=1, max_length=50)
    features: Features


class Prediction(BaseModel):
    request_id: str
    customer_id: str
    probability: float
    will_churn: bool
    threshold: float
    model_version: int


@v1.post("/predictions", response_model=Prediction)
def predict(body: PredictionRequest, model: registry.LoadedModel = Depends(current_model)):
    request_id = body.request_id or uuid.uuid4().hex
    features = body.features.model_dump()
    probability = score(model, [features])[0]
    used_version, threshold = model.version, model.threshold
    with pool().connection() as conn:
        new = conn.execute(INSERT, records(request_id, model, [body.customer_id], [features], [probability])[0])
        if new.rowcount == 0:  # a retry: return what we answered the first time
            old = conn.execute(
                "SELECT p.features, p.probability, m.threshold, m.mlflow_version FROM predictions p "
                "JOIN model_versions m ON m.id = p.model_version_id "
                "WHERE p.request_id = %s AND p.customer_id = %s", (request_id, body.customer_id)).fetchone()
            if old["features"] != features:
                raise HTTPException(409, "this request_id was already used with different features")
            probability, threshold, used_version = old["probability"], old["threshold"], old["mlflow_version"]
    return Prediction(request_id=request_id, customer_id=body.customer_id, probability=probability,
                      will_churn=probability >= threshold, threshold=threshold, model_version=used_version)


@v1.get("/models/current")
def model_info(model: registry.LoadedModel = Depends(current_model)):
    return {"version": model.version, "type": model.model_type, "threshold": model.threshold,
            "mlflow_run_id": model.run_id, "test_metrics": model.metrics["test"],
            # sorted here: the JSONB column does not keep the order of keys
            "main_factors": sorted(model.metrics["factors"].items(), key=lambda f: f[1], reverse=True)[:8],
            "note": "factors show what the model relies on, not what causes churn"}


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    with pool().connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "UP", "model_version": request.app.state.model.version}


app.include_router(v1)
~~~~

### 9.2 New file: `churn/migrations/003_predictions.sql`

~~~~sql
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
~~~~

### 9.3 New file: `churn/scoring.py`

~~~~python
"""Used by both the API and the batch job, so both score exactly the same way."""
import pandas as pd
from psycopg.types.json import Jsonb

from churn.registry import LoadedModel
from churn.schema import FEATURES

INSERT = """
INSERT INTO predictions (request_id, customer_id, model_version_id, features, probability)
VALUES (%s, %s, %s, %s, %s) ON CONFLICT (request_id, customer_id) DO NOTHING
"""


def score(model: LoadedModel, rows: list[dict]) -> list[float]:
    frame = pd.DataFrame(rows, columns=FEATURES)
    return [float(p) for p in model.pipeline.predict_proba(frame)[:, 1]]


def records(request_id: str, model: LoadedModel, customer_ids, rows, probabilities) -> list[tuple]:
    return [(request_id, customer_id, model.id, Jsonb(row), probability)
            for customer_id, row, probability in zip(customer_ids, rows, probabilities)]
~~~~

### 9.4 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
matplotlib==3.11.2
scikit-learn==1.10.0
mlflow==3.19.0
fastapi==0.170.4
uvicorn[standard]==0.58.0
httpx==0.29.0
~~~~

### 9.5 Replace the whole file: `tests/conftest.py`

~~~~python
import os
import tempfile
from pathlib import Path

# Must run before the application is imported: tests never touch your real data
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "postgresql://churn:churn@localhost:5434/churn_test")
tmp = Path(tempfile.mkdtemp())
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
os.environ["ARTIFACTS_LOCATION"] = (tmp / "artifacts").as_uri()

import pandas as pd
import pytest

from churn.db import migrate, pool
from tests import factory


@pytest.fixture(scope="session", autouse=True)
def database():
    migrate()
    yield
    pool().close()


@pytest.fixture(scope="session")
def trained():
    from churn.train import train

    return train(pd.DataFrame(factory.customers(900)), 42)


@pytest.fixture
def production(trained):
    """A clean database with one trained model in production. Returns its version."""
    from churn.registry import promote, register

    with pool().connection() as conn:
        conn.execute("TRUNCATE model_versions CASCADE")
    version = register(trained)
    promote(version)
    return version


@pytest.fixture
def client(production):
    from fastapi.testclient import TestClient

    from churn.api import app

    with TestClient(app, headers={"X-API-Key": "dev-key"}) as c:  # "with" loads the model
        yield c
~~~~

### 9.6 New file: `tests/test_api.py`

~~~~python
from fastapi.testclient import TestClient

from churn.api import app
from churn.db import pool
from tests import factory

FEATURES = {k: v for k, v in factory.customers(1)[0].items() if k not in ("id", "churned")}


def body(**changes):
    return {"customer_id": "C-1", "features": {**FEATURES, **changes}}


def count(request_id):
    with pool().connection() as conn:
        return conn.execute("SELECT count(*) AS n FROM predictions WHERE request_id = %s",
                            (request_id,)).fetchone()["n"]


def test_predict_logs_the_prediction_once(client, production):
    request = {**body(), "request_id": "retry-me"}
    first = client.post("/v1/predictions", json=request)
    assert first.status_code == 200
    assert 0 <= first.json()["probability"] <= 1 and first.json()["model_version"] == production
    assert client.post("/v1/predictions", json=request).json() == first.json()
    assert count("retry-me") == 1
    different = {**body(tenure=1), "request_id": "retry-me"}
    assert client.post("/v1/predictions", json=different).status_code == 409


def test_bad_input_gives_422_with_the_field_name(client):
    response = client.post("/v1/predictions", json=body(tenure=-1))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "tenure"


def test_unknown_category_still_gets_a_score(client):
    assert client.post("/v1/predictions", json=body(payment_method="Crypto")).status_code == 200


def test_key_is_required_and_model_is_described(client):
    assert client.get("/v1/models/current", headers={"X-API-Key": "nope"}).status_code == 401
    info = client.get("/v1/models/current").json()
    assert info["type"] and len(info["main_factors"]) == 8
    weights = [weight for _, weight in info["main_factors"]]
    assert weights == sorted(weights, reverse=True)
    assert client.get("/health").json()["status"] == "UP"


def test_health_fails_without_a_model():
    with pool().connection() as conn:
        conn.execute("TRUNCATE model_versions CASCADE")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
~~~~

### What to understand

- The model loads **once** at startup. After promoting, restart the API.
- **Idempotency:** the same `request_id` returns the same stored answer; with different features it returns 409.
- Bad input returns 422 naming the field. Without a model, `/health` returns 503.
- `X-API-Key` is minimal protection. Set a real `API_KEY` anywhere other than your computer.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 24 passed
uvicorn churn.api:app --reload     # terminal 1; docs on http://localhost:8000/docs
```
Terminal 2:
```bash
curl -s localhost:8000/v1/models/current -H 'X-API-Key: dev-key'
curl -s -X POST localhost:8000/v1/predictions -H 'X-API-Key: dev-key' -H 'Content-Type: application/json' -d '{
 "customer_id":"demo-1","features":{"gender":"Female","senior_citizen":0,"partner":"No","dependents":"No","tenure":2,
 "phone_service":"Yes","multiple_lines":"No","internet_service":"Fiber optic","online_security":"No",
 "online_backup":"No","device_protection":"No","tech_support":"No","streaming_tv":"No","streaming_movies":"No",
 "contract":"Month-to-month","paperless_billing":"Yes","payment_method":"Electronic check",
 "monthly_charges":70.7,"total_charges":151.65}}'
```
I got a probability of about **0.73**, above the 0.16 threshold.

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(api): online predictions with validation and logging"
git push
```


---

## Step 10: Batch scoring

**Goal:** Score every current customer, once a day or on request.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn churn/migrations tests
touch churn/batch.py \
      churn/migrations/004_batch.sql \
      churn/worker.py \
      tests/test_batch.py
```

### 10.1 Replace the whole file: `churn/api.py`

~~~~python
import logging
import secrets
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from churn import batch, registry
from churn.config import settings
from churn.db import migrate, pool
from churn.schema import Features
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    migrate()
    try:
        app.state.model = registry.load()  # loaded once, not on every request
    except Exception:
        log.exception("no model loaded")
        app.state.model = None
    yield


def require_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


def current_model(request: Request) -> registry.LoadedModel:
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    return request.app.state.model


app = FastAPI(title="Churn API", lifespan=lifespan)
v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    customer_id: str = Field(min_length=1, max_length=50)
    features: Features


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class Prediction(BaseModel):
    request_id: str
    customer_id: str
    probability: float
    will_churn: bool
    threshold: float
    model_version: int


@v1.post("/predictions", response_model=Prediction)
def predict(body: PredictionRequest, model: registry.LoadedModel = Depends(current_model)):
    request_id = body.request_id or uuid.uuid4().hex
    features = body.features.model_dump()
    probability = score(model, [features])[0]
    used_version, threshold = model.version, model.threshold
    with pool().connection() as conn:
        new = conn.execute(INSERT, records(request_id, model, [body.customer_id], [features], [probability])[0])
        if new.rowcount == 0:  # a retry: return what we answered the first time
            old = conn.execute(
                "SELECT p.features, p.probability, m.threshold, m.mlflow_version FROM predictions p "
                "JOIN model_versions m ON m.id = p.model_version_id "
                "WHERE p.request_id = %s AND p.customer_id = %s", (request_id, body.customer_id)).fetchone()
            if old["features"] != features:
                raise HTTPException(409, "this request_id was already used with different features")
            probability, threshold, used_version = old["probability"], old["threshold"], old["mlflow_version"]
    return Prediction(request_id=request_id, customer_id=body.customer_id, probability=probability,
                      will_churn=probability >= threshold, threshold=threshold, model_version=used_version)


@v1.post("/batch-jobs", status_code=202)  # accepted: the worker does it later
def start_batch(body: BatchRequest, _: registry.LoadedModel = Depends(current_model)):
    return batch.create_job(body.request_id or uuid.uuid4().hex)


@v1.get("/batch-jobs/{job_id}")
def batch_status(job_id: int):
    with pool().connection() as conn:
        job = conn.execute("SELECT * FROM batch_jobs WHERE id = %s", (job_id,)).fetchone()
    if not job:
        raise HTTPException(404, "job not found")
    return job


@v1.get("/models/current")
def model_info(model: registry.LoadedModel = Depends(current_model)):
    return {"version": model.version, "type": model.model_type, "threshold": model.threshold,
            "mlflow_run_id": model.run_id, "test_metrics": model.metrics["test"],
            # sorted here: the JSONB column does not keep the order of keys
            "main_factors": sorted(model.metrics["factors"].items(), key=lambda f: f[1], reverse=True)[:8],
            "note": "factors show what the model relies on, not what causes churn"}


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    with pool().connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "UP", "model_version": request.app.state.model.version}


app.include_router(v1)
~~~~

### 10.2 New file: `churn/batch.py`

~~~~python
"""Scores every customer who has not left, in chunks. Safe to run again after a crash."""
import logging

import psycopg

from churn import registry
from churn.config import settings
from churn.db import pool
from churn.schema import FEATURES
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.batch")


def create_job(request_id: str) -> dict:
    """The same request_id always gives the same job."""
    with pool().connection() as conn:
        conn.execute("INSERT INTO batch_jobs (request_id) VALUES (%s) ON CONFLICT (request_id) DO NOTHING",
                     (request_id,))
        return conn.execute("SELECT * FROM batch_jobs WHERE request_id = %s", (request_id,)).fetchone()


def _model_for(job: dict) -> registry.LoadedModel:
    """A job keeps the model it started with, even if a new one is promoted meanwhile."""
    if job["model_version_id"] is None:
        return registry.load()
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE id = %s", (job["model_version_id"],)).fetchone()
    return registry.load(row)


def _score_job(job: dict) -> None:
    model = _model_for(job)
    last, request_id = job["last_customer_id"], f"batch:{job['request_id']}"
    while True:
        with pool().connection() as conn:  # one chunk = one transaction
            customers = conn.execute(
                f"SELECT id, {', '.join(FEATURES)} FROM customers "
                "WHERE id > %s AND churned IS NOT TRUE ORDER BY id LIMIT %s",
                (last, settings.batch_chunk)).fetchall()
            if not customers:
                conn.execute("UPDATE batch_jobs SET status = 'DONE', finished_at = now(), error = NULL "
                             "WHERE id = %s", (job["id"],))
                return
            ids = [c.pop("id") for c in customers]
            with conn.cursor() as cursor:
                cursor.executemany(INSERT, records(request_id, model, ids, customers, score(model, customers)))
            last = ids[-1]
            conn.execute(
                "UPDATE batch_jobs SET last_customer_id = %s, processed = processed + %s, model_version_id = %s "
                "WHERE id = %s", (last, len(ids), model.id, job["id"]))


def run_next() -> bool:
    """Runs one unfinished job. Returns False if nothing was done, so the worker waits before retrying."""
    with pool().connection() as conn:
        waiting = conn.execute(
            "SELECT id FROM batch_jobs WHERE status IN ('PENDING', 'RUNNING') ORDER BY id").fetchall()
    for candidate in waiting:
        # This lock disappears by itself if the process dies, so a crashed job can be taken over
        with psycopg.connect(settings.database_url, autocommit=True) as lock:
            if not lock.execute("SELECT pg_try_advisory_lock(43, %s)", (candidate["id"],)).fetchone()[0]:
                continue  # another worker has it
            with pool().connection() as conn:
                job = conn.execute(
                    "UPDATE batch_jobs SET status = 'RUNNING', attempts = attempts + 1 "
                    "WHERE id = %s AND status IN ('PENDING', 'RUNNING') RETURNING *", (candidate["id"],)).fetchone()
            if not job:
                continue
            try:
                _score_job(job)
            except Exception as error:
                log.exception("batch job %s failed", job["id"])
                status = "FAILED" if job["attempts"] >= settings.max_attempts else "PENDING"
                with pool().connection() as conn:
                    conn.execute("UPDATE batch_jobs SET status = %s, error = %s WHERE id = %s",
                                 (status, type(error).__name__, job["id"]))  # no data in the message
                return False
            return True
    return False
~~~~

### 10.3 Replace the whole file: `churn/config.py`

~~~~python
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
~~~~

### 10.4 New file: `churn/migrations/004_batch.sql`

~~~~sql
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
~~~~

### 10.5 New file: `churn/worker.py`

~~~~python
"""Scheduler + batch worker:   python -m churn.worker"""
import logging
import time
from datetime import datetime, timezone

from churn.batch import create_job, run_next
from churn.config import settings
from churn.db import migrate
from churn.registry import NoModel, production_row


def schedule(now: datetime) -> None:
    """One job per day. The date in request_id makes calling this repeatedly harmless."""
    if 0 <= settings.daily_batch_hour <= now.hour:
        try:
            production_row()
        except NoModel:
            return  # nothing to score with yet: try again later
        create_job(f"daily-{now.date().isoformat()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    migrate()
    logging.getLogger("churn.worker").info("worker ready")
    while True:
        try:
            schedule(datetime.now(timezone.utc))
            if run_next():
                continue
        except Exception:
            logging.getLogger("churn.worker").exception("worker error")
        time.sleep(5)


if __name__ == "__main__":
    main()
~~~~

### 10.6 New file: `tests/test_batch.py`

~~~~python
from datetime import datetime, timezone

import pytest

from churn import batch, worker
from churn.config import settings
from churn.db import pool
from churn.load import load
from tests import factory


@pytest.fixture
def customers(tmp_path):
    with pool().connection() as conn:
        conn.execute("TRUNCATE customers, batch_jobs")
    rows = factory.customers(120, seed=3)
    load(factory.write_csv(tmp_path / "c.csv", rows))
    return sum(not r["churned"] for r in rows)  # only these should be scored


def one(sql, *params):
    with pool().connection() as conn:
        return conn.execute(sql, params).fetchone()


def scored(name):
    return one("SELECT count(*) AS n FROM predictions WHERE request_id = %s", f"batch:{name}")["n"]


def test_batch_scores_current_customers(client, customers, monkeypatch):
    monkeypatch.setattr(settings, "batch_chunk", 25)
    job = client.post("/v1/batch-jobs", json={"request_id": "monday"}).json()
    assert job["status"] == "PENDING"
    assert batch.run_next() and not batch.run_next()
    done = client.get(f"/v1/batch-jobs/{job['id']}").json()
    assert (done["status"], done["processed"], scored("monday")) == ("DONE", customers, customers)
    assert client.post("/v1/batch-jobs", json={"request_id": "monday"}).json()["id"] == job["id"]


def test_a_crashed_job_continues_without_duplicates(production, customers, monkeypatch):
    monkeypatch.setattr(settings, "batch_chunk", 25)
    real, calls = batch.score, []

    def crash_on_third_chunk(model, rows):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("power cut")
        return real(model, rows)

    monkeypatch.setattr(batch, "score", crash_on_third_chunk)
    job = batch.create_job("tuesday")
    batch.run_next()
    assert scored("tuesday") == 50
    batch.run_next()
    assert scored("tuesday") == customers
    assert one("SELECT status FROM batch_jobs WHERE id = %s", job["id"])["status"] == "DONE"


def test_the_schedule_creates_one_job_per_day(production, customers):
    noon = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
    worker.schedule(noon)
    worker.schedule(noon)
    assert one("SELECT count(*) AS n FROM batch_jobs")["n"] == 1


def test_nothing_is_scheduled_without_a_model(customers):
    with pool().connection() as conn:
        conn.execute("TRUNCATE model_versions CASCADE")
    worker.schedule(datetime(2026, 1, 5, 12, tzinfo=timezone.utc))
    assert one("SELECT count(*) AS n FROM batch_jobs")["n"] == 0
~~~~

### What to understand

- A **job** is a row in the database. A separate **worker** picks it up, so the API answers at once.
- Each chunk of 5,000 is one transaction that also saves where it stopped. After a crash it **continues** there.
- The advisory lock disappears if the worker dies, so another can take over.
- The daily job is named `daily-<date>`, so it cannot be created twice. Nothing is scheduled before a model is in production.
- Only customers who have not left are scored.

### Try it

```bash
pytest -q                          # 28 passed
python -m churn.worker             # terminal 2 (venv active)
```
Terminal 3:
```bash
curl -s -X POST localhost:8000/v1/batch-jobs -H 'X-API-Key: dev-key' -H 'Content-Type: application/json' -d '{"request_id":"first-batch"}'
curl -s localhost:8000/v1/batch-jobs/1 -H 'X-API-Key: dev-key'     # use the id you got
```
It should end `DONE` with 5174 processed. Restart the API first if it was not reloading.

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(batch): resumable batch scoring with a daily schedule"
git push
```


---

## Step 11: Drift and real outcomes

**Goal:** Notice when live customers stop looking like the training data.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn churn/migrations tests
touch churn/drift.py \
      churn/migrations/005_outcomes.sql \
      churn/outcomes.py \
      churn/psi.py \
      tests/test_drift.py
```

### 11.1 New file: `churn/drift.py`

~~~~python
"""python -m churn.drift [days]     -> reports/drift.md and reports/drift.png"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from churn import registry
from churn.db import migrate, pool
from churn.psi import psi, status

MIN_ROWS = 200  # with less data PSI is mostly noise


def live_data(model_id: int, days: int) -> pd.DataFrame:
    """The latest prediction of each customer, so daily batches do not count people many times."""
    with pool().connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT ON (customer_id) features, probability FROM predictions "
            "WHERE model_version_id = %s AND created_at > now() - make_interval(days => %s) "
            "ORDER BY customer_id, created_at DESC", (model_id, days)).fetchall()
    return pd.DataFrame([{**r["features"], "probability": r["probability"]} for r in rows])


def real_results() -> dict | None:
    """Compares what we predicted BEFORE the outcome was known with what really happened."""
    with pool().connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT ON (o.customer_id) o.churned, p.probability >= m.threshold AS predicted "
            "FROM outcomes o JOIN predictions p ON p.customer_id = o.customer_id AND p.created_at < o.observed_at "
            "JOIN model_versions m ON m.id = p.model_version_id "
            "ORDER BY o.customer_id, p.created_at DESC").fetchall()
    if not rows:
        return None
    hit = sum(r["churned"] and r["predicted"] for r in rows)
    predicted, real = sum(r["predicted"] for r in rows), sum(r["churned"] for r in rows)
    return {"customers": len(rows), "precision": hit / predicted if predicted else 0.0,
            "recall": hit / real if real else 0.0}


def drift(days: int = 7, out: Path = Path("reports")) -> dict:
    row = registry.production_row()
    registry.use_tracking_server()
    spec = mlflow.artifacts.load_dict(f"runs:/{row['mlflow_run_id']}/reference.json")
    live = live_data(row["id"], days)
    if len(live) < MIN_ROWS:
        raise ValueError(f"only {len(live)} recent predictions, need at least {MIN_ROWS}")
    scores = dict(sorted(((c, psi(s, live[c])) for c, s in spec.items()), key=lambda i: i[1], reverse=True))

    out.mkdir(exist_ok=True)
    lines = [f"# Drift report (model version {row['mlflow_version']}, {len(live)} customers, {days} days)", "",
             "| Feature | PSI | Status |", "|---|---|---|"]
    lines += [f"| {c} | {v:.3f} | {status(v)} |" for c, v in scores.items()]
    results = real_results()
    lines += ["", f"Real outcomes: {results}" if results else "No real outcomes recorded yet."]
    (out / "drift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt.figure(figsize=(7, 6))
    plt.barh(list(scores)[::-1], list(scores.values())[::-1])
    plt.axvline(0.25, color="red", linestyle="--")
    plt.title("PSI by feature")
    plt.tight_layout()
    plt.savefig(out / "drift.png", dpi=120)
    plt.close()
    return scores


if __name__ == "__main__":
    migrate()
    result = drift(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    for name, value in list(result.items())[:8]:
        print(f"{name:20} {value:.3f} {status(value)}")
    print("full report: reports/drift.md")
~~~~

### 11.2 New file: `churn/migrations/005_outcomes.sql`

~~~~sql
CREATE TABLE outcomes (
    customer_id text        PRIMARY KEY,
    churned     boolean     NOT NULL,
    observed_at timestamptz NOT NULL DEFAULT now()
);
~~~~

### 11.3 New file: `churn/outcomes.py`

~~~~python
"""Records what really happened.   python -m churn.outcomes file.csv   (columns: customer_id,churned as Yes/No)"""
import csv
import sys

from churn.db import migrate, pool


def record(path: str) -> int:
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = [(r["customer_id"], {"Yes": True, "No": False}[r["churned"]]) for r in csv.DictReader(file)]
    with pool().connection() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO outcomes (customer_id, churned) VALUES (%s, %s) "
            "ON CONFLICT (customer_id) DO UPDATE SET churned = excluded.churned, observed_at = now()", rows)
    return len(rows)


if __name__ == "__main__":
    migrate()
    print(f"recorded {record(sys.argv[1])} outcomes")
~~~~

### 11.4 New file: `churn/psi.py`

~~~~python
"""Population Stability Index: how far is today's distribution from the training one?
Rule of thumb: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drifted."""
import numpy as np
import pandas as pd

from churn.schema import CATEGORICAL, NUMERIC


def _shares(values: pd.Series, spec: dict) -> np.ndarray:
    if "edges" in spec:  # numbers: share of values in each bin
        counts = np.bincount(np.digitize(values.astype(float), spec["edges"]), minlength=len(spec["edges"]) + 1)
    else:  # categories: share of each known value, plus "something else"
        known = [int((values == c).sum()) for c in spec["categories"]]
        counts = np.array(known + [len(values) - sum(known)])
    return counts / len(values)


def reference(frame: pd.DataFrame) -> dict:
    """Saved with the model: what the training data looked like."""
    result = {}
    for column in [*NUMERIC, "probability", *CATEGORICAL]:
        if column in CATEGORICAL:
            spec = {"categories": sorted(frame[column].unique().tolist())}
        else:
            edges = np.unique(np.quantile(frame[column].astype(float), np.linspace(0.1, 0.9, 9)))
            if len(edges) == 1:  # a yes/no number such as senior_citizen
                edges = np.array([0.5])
            spec = {"edges": edges.tolist()}
        spec["shares"] = _shares(frame[column], spec).tolist()
        result[column] = spec
    return result


def psi(spec: dict, values: pd.Series) -> float:
    expected = np.clip(np.array(spec["shares"]), 1e-4, None)  # avoid log(0)
    actual = np.clip(_shares(values, spec), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(value: float) -> str:
    return "stable" if value < 0.1 else "watch" if value < 0.25 else "DRIFT"
~~~~

### 11.5 Replace the whole file: `churn/registry.py`

~~~~python
"""Saves models in MLflow and records in PostgreSQL which one is in production."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
from mlflow import MlflowClient
from psycopg.types.json import Jsonb
from sklearn.pipeline import Pipeline

from churn.config import settings
from churn.db import pool
from churn.psi import reference
from churn.train import Result

# MLflow stores models with "skops", which refuses unknown types (safer than pickle).
# These are the internal tree types of scikit-learn that our candidates use.
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


class NoModel(Exception):
    pass


@dataclass
class LoadedModel:
    id: int            # row in model_versions
    version: int       # version in the MLflow registry
    pipeline: Pipeline
    threshold: float
    model_type: str
    metrics: dict
    run_id: str


def use_tracking_server() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if not mlflow.get_experiment_by_name("churn"):
        mlflow.create_experiment("churn", artifact_location=settings.artifacts_location or None)
    mlflow.set_experiment("churn")


def data_fingerprint(result: Result) -> str:
    """Changes if any training, validation or test value changes."""
    data = result.data
    text = "".join(part.to_csv() for part in (data.x_train, data.y_train, data.x_val, data.y_val,
                                              data.x_test, data.y_test))
    return hashlib.sha256(text.encode()).hexdigest()


def register(result: Result) -> int:
    """One MLflow run + one new model version with status 'candidate'."""
    use_tracking_server()
    with mlflow.start_run(run_name=result.name) as run:
        mlflow.log_params({"model": result.name, "seed": settings.seed, "threshold": result.threshold,
                           "cost_missed_churner": settings.cost_missed_churner,
                           "cost_unneeded_offer": settings.cost_unneeded_offer,
                           "data_sha256": data_fingerprint(result)})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.test.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in result.baseline_test.items()})
        mlflow.log_metrics({f"cv_pr_auc_{k}": v for k, v in result.cv_scores.items()})
        mlflow.log_dict({"groups": result.groups, "factors": result.factors}, "report.json")
        train_rows = result.data.x_train
        probability = result.model.predict_proba(train_rows)[:, 1]
        mlflow.log_dict(reference(train_rows.assign(probability=probability)), "reference.json")
        info = mlflow.sklearn.log_model(result.model, name="model", registered_model_name=settings.model_name,
                                        skops_trusted_types=TRUSTED_TYPES)
    version = int(info.registered_model_version)
    summary = {"test": result.test, "baseline": result.baseline_test, "factors": result.factors}
    with pool().connection() as conn:
        conn.execute(
            "INSERT INTO model_versions (mlflow_run_id, mlflow_version, model_type, metrics, threshold) "
            "VALUES (%s, %s, %s, %s, %s)",
            (run.info.run_id, version, result.name, Jsonb(summary), result.threshold))
    return version


def promote(version: int, force: bool = False) -> None:
    """Manual approval. Rolling back = promoting an older version with --force."""
    use_tracking_server()
    with pool().connection() as conn:  # one transaction
        conn.execute("LOCK TABLE model_versions IN SHARE ROW EXCLUSIVE MODE")  # one promotion at a time
        new = conn.execute("SELECT * FROM model_versions WHERE mlflow_version = %s", (version,)).fetchone()
        if not new:
            raise NoModel(f"version {version} does not exist")
        old = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
        if old and not force and new["metrics"]["test"]["pr_auc"] < old["metrics"]["test"]["pr_auc"] - 0.005:
            raise ValueError("the new model has a lower test PR-AUC than production; use --force to insist")
        conn.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'production'")
        conn.execute("UPDATE model_versions SET status = 'production' WHERE id = %s", (new["id"],))
        MlflowClient().set_registered_model_alias(settings.model_name, "production", str(version))


def production_row() -> dict:
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
    if not row:
        raise NoModel("no production model yet: train, then promote")
    return row


def load(row: dict | None = None) -> LoadedModel:
    """Loads the production model, or the version described by `row`."""
    row = row or production_row()
    use_tracking_server()
    pipeline = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{row['mlflow_version']}")
    return LoadedModel(row["id"], row["mlflow_version"], pipeline, row["threshold"], row["model_type"],
                       row["metrics"], row["mlflow_run_id"])
~~~~

### 11.6 New file: `tests/test_drift.py`

~~~~python
import pandas as pd
import pytest

from churn.db import pool
from churn.drift import drift, real_results
from churn.outcomes import record
from churn.psi import psi, reference
from churn.schema import FEATURES
from tests import factory


def send(client, rows):
    for row in rows:
        features = {k: row[k] for k in FEATURES}
        client.post("/v1/predictions", json={"customer_id": row["id"], "features": features})


def test_psi_is_zero_for_the_same_data_and_high_for_shifted_data():
    frame = pd.DataFrame(factory.customers(1000)).assign(probability=0.5)
    spec = reference(frame)
    assert psi(spec["tenure"], frame["tenure"]) == pytest.approx(0)
    assert psi(spec["tenure"], frame["tenure"] // 10) > 0.25
    assert psi(spec["contract"], frame["contract"].replace("Two year", "Weekly")) > 0.25


def test_report_flags_the_changed_feature_and_scores_real_outcomes(client, tmp_path):
    with pool().connection() as conn:
        conn.execute("TRUNCATE predictions, outcomes")
    with pytest.raises(ValueError, match="at least"):
        drift(out=tmp_path)
    changed = [{**r, "monthly_charges": 900} for r in factory.customers(250, seed=5)]
    send(client, changed)
    scores = drift(out=tmp_path)
    assert next(iter(scores)) == "monthly_charges" and scores["monthly_charges"] > 0.25
    assert "| monthly_charges |" in (tmp_path / "drift.md").read_text()

    assert real_results() is None
    (tmp_path / "o.csv").write_text("customer_id,churned\n" + f"{changed[0]['id']},Yes\n")
    assert record(str(tmp_path / "o.csv")) == 1
    assert real_results()["customers"] == 1
~~~~

### What to understand

- **PSI** compares the share of values per bin: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drifted.
- The training distribution is saved **with each model**, so **train and promote again** after this step.
- Expect `probability` around 0.14 ("watch") on this sample: the batch scores only customers who stayed, while training included those who left.
- Drift is a warning, not proof the model is wrong. Only real outcomes show that: `python -m churn.outcomes file.csv`.

### Try it

```bash
pytest -q                          # 30 passed
python -m churn.train              # note the new version number
python -m churn.promote <version>
```
Restart the API and the worker, create a batch job with a **new** `request_id`, wait for `DONE`, then:
```bash
python -m churn.drift              # reports/drift.md and drift.png
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(drift): PSI drift report and real outcomes"
git push
```


---

## Step 12: Metrics and safe logs

**Goal:** Measure latency; keep customer data out of logs.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p churn tests
touch churn/metrics.py \
      tests/test_metrics.py
```

### 12.1 Replace the whole file: `churn/api.py`

~~~~python
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from prometheus_client import make_asgi_app
from pydantic import BaseModel, ConfigDict, Field

from churn import batch, metrics, registry
from churn.config import settings
from churn.db import migrate, pool
from churn.schema import Features
from churn.scoring import INSERT, records, score

log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    migrate()
    try:
        app.state.model = registry.load()  # loaded once, not on every request
    except Exception:
        log.exception("no model loaded")
        app.state.model = None
    yield


def require_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


def current_model(request: Request) -> registry.LoadedModel:
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    return request.app.state.model


app = FastAPI(title="Churn API", lifespan=lifespan)
v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    customer_id: str = Field(min_length=1, max_length=50)
    features: Features


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class Prediction(BaseModel):
    request_id: str
    customer_id: str
    probability: float
    will_churn: bool
    threshold: float
    model_version: int


@v1.post("/predictions", response_model=Prediction)
def predict(body: PredictionRequest, model: registry.LoadedModel = Depends(current_model)):
    started = time.perf_counter()
    request_id = body.request_id or uuid.uuid4().hex
    features = body.features.model_dump()
    probability = score(model, [features])[0]
    used_version, threshold = model.version, model.threshold
    with pool().connection() as conn:
        new = conn.execute(INSERT, records(request_id, model, [body.customer_id], [features], [probability])[0])
        if new.rowcount == 0:  # a retry: return what we answered the first time
            old = conn.execute(
                "SELECT p.features, p.probability, m.threshold, m.mlflow_version FROM predictions p "
                "JOIN model_versions m ON m.id = p.model_version_id "
                "WHERE p.request_id = %s AND p.customer_id = %s", (request_id, body.customer_id)).fetchone()
            if old["features"] != features:
                raise HTTPException(409, "this request_id was already used with different features")
            probability, threshold, used_version = old["probability"], old["threshold"], old["mlflow_version"]
    elapsed = time.perf_counter() - started
    metrics.LATENCY.observe(elapsed)
    metrics.PREDICTIONS.labels(str(probability >= threshold).lower()).inc()
    # No customer id and no features in logs: the request_id is enough to find the row
    log.info("prediction request_id=%s model=%s ms=%.0f", request_id, used_version, elapsed * 1000)
    return Prediction(request_id=request_id, customer_id=body.customer_id, probability=probability,
                      will_churn=probability >= threshold, threshold=threshold, model_version=used_version)


@v1.post("/batch-jobs", status_code=202)  # accepted: the worker does it later
def start_batch(body: BatchRequest, _: registry.LoadedModel = Depends(current_model)):
    return batch.create_job(body.request_id or uuid.uuid4().hex)


@v1.get("/batch-jobs/{job_id}")
def batch_status(job_id: int):
    with pool().connection() as conn:
        job = conn.execute("SELECT * FROM batch_jobs WHERE id = %s", (job_id,)).fetchone()
    if not job:
        raise HTTPException(404, "job not found")
    return job


@v1.get("/models/current")
def model_info(model: registry.LoadedModel = Depends(current_model)):
    return {"version": model.version, "type": model.model_type, "threshold": model.threshold,
            "mlflow_run_id": model.run_id, "test_metrics": model.metrics["test"],
            # sorted here: the JSONB column does not keep the order of keys
            "main_factors": sorted(model.metrics["factors"].items(), key=lambda f: f[1], reverse=True)[:8],
            "note": "factors show what the model relies on, not what causes churn"}


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "no model loaded")
    with pool().connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "UP", "model_version": request.app.state.model.version}


app.include_router(v1)
app.mount("/metrics", make_asgi_app())  # keep this private in production
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
~~~~

### 12.2 New file: `churn/metrics.py`

~~~~python
from prometheus_client import Counter, Histogram

LATENCY = Histogram("prediction_seconds", "Time to answer one online prediction",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2))  # 0.2 = the target
PREDICTIONS = Counter("predictions_total", "Online predictions", ["will_churn"])
~~~~

### 12.3 Replace the whole file: `requirements.txt`

~~~~text
psycopg[binary,pool]==3.3.11
pydantic==2.14.4
pydantic-settings==2.16.4
pytest==9.2.0
pandas==3.1.2
numpy==2.6.0
matplotlib==3.11.2
scikit-learn==1.10.0
mlflow==3.19.0
fastapi==0.170.4
uvicorn[standard]==0.58.0
httpx==0.29.0
prometheus-client==0.27.0
~~~~

### 12.4 New file: `tests/test_metrics.py`

~~~~python
import logging

from tests.test_api import body


def test_metrics_and_no_personal_data_in_logs(client, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/v1/predictions", json={**body(), "customer_id": "SECRET-CUSTOMER", "request_id": "r-1"})
    assert "request_id=r-1" in caplog.text
    assert "SECRET-CUSTOMER" not in caplog.text and body()["features"]["payment_method"] not in caplog.text
    assert "prediction_seconds_count" in client.get("/metrics/").text
~~~~

### What to understand

- Logs hold the `request_id`, never the customer id or features. A test enforces it.
- The `0.2` bucket is the latency target.

### Try it

```bash
pip install -r requirements.txt
pytest -q                          # 31 passed
curl -s localhost:8000/metrics/ | grep prediction_seconds
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "feat(metrics): latency metrics and logs without personal data"
git push
```


---

## Step 13: Docker: the whole stack

**Goal:** PostgreSQL, MLflow server, API and worker with Compose.

Create the new files:

```bash
cd ~/projects/churn
touch .dockerignore \
      Dockerfile
```

### 13.1 New file: `.dockerignore`

~~~~text
.venv
__pycache__
.pytest_cache
.env
data
reports
mlflow.db
mlruns
mlartifacts
.git
~~~~

### 13.2 New file: `Dockerfile`

~~~~dockerfile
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
~~~~

### 13.3 Replace the whole file: `docker-compose.yml`

~~~~yaml
# Database only:           docker compose up -d
# The whole application:   docker compose --profile app up -d --build
x-app: &app
  build: .
  image: churn-app
  profiles: ["app"]
  environment:
    DATABASE_URL: postgresql://churn:churn@postgres:5432/churn
    MLFLOW_TRACKING_URI: http://mlflow:5000
    API_KEY: ${API_KEY:-dev-key}
  restart: unless-stopped
  depends_on:
    postgres: { condition: service_healthy }
    mlflow: { condition: service_healthy }

services:
  mlflow:
    build: .
    image: churn-app
    profiles: ["app"]
    command: >-
      mlflow server --host 0.0.0.0 --port 5000
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --artifacts-destination /mlflow/artifacts
      --allowed-hosts mlflow:5000,localhost:5000,127.0.0.1:5000
    ports: ["127.0.0.1:5000:5000"]     # no login: only reachable from your computer
    volumes: ["mlflow:/mlflow"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"]
      interval: 5s
      retries: 30
    restart: unless-stopped

  api:
    <<: *app
    ports: ["8000:8000"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 10s
      retries: 6

  worker:
    <<: *app
    command: ["python", "-m", "churn.worker"]

  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: churn
      POSTGRES_PASSWORD: churn
      POSTGRES_DB: churn
    ports: ["5434:5432"]          # 5434, so it does not clash with your other projects
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./docker/init-test-db.sql:/docker-entrypoint-initdb.d/init-test-db.sql:ro
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "churn"]
      interval: 3s
      retries: 20

volumes:
  pgdata:
  mlflow:
~~~~

### What to understand

- One image, three roles: MLflow server, API, worker.
- MLflow has no login here, so its port is bound to `127.0.0.1` only.
- The full stack has **its own** MLflow registry. The database must start empty too, or its version numbers clash with the ones from your local runs.
- I validated the Compose file and ran an MLflow server with the same options, but **could not build or run the images**.

### Try it

`down -v` **deletes your local database**. Stop your local API, worker and `mlflow ui` first.
```bash
docker compose down -v
docker compose --profile app up -d --build
docker compose --profile app run --rm api sh -c \
  "python -m churn.data download && python -m churn.load && python -m churn.train && python -m churn.promote 1"
docker compose --profile app restart api
curl -s localhost:8000/health
```
Stop with `docker compose --profile app down`. To go back to local development, run `docker compose down -v`, then `up -d`, and repeat load, train, promote.

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "build: Dockerfile and Compose stack with MLflow, API and worker"
git push
```


---

## Step 14: Load tests

**Goal:** Check both speed requirements.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p load
touch load/batch_100k.py \
      load/predict.js
```

### 14.1 New file: `load/batch_100k.py`

~~~~python
"""Times the batch requirement (100k rows in under 5 minutes).

    python -m load.batch_100k
Adds 100k synthetic customers, scores everybody, then removes them again.
Stop the worker first, so it does not take the job.
"""
import time
import uuid

from churn.batch import create_job, run_next
from churn.db import migrate, pool
from churn.schema import FEATURES

columns = ", ".join(FEATURES)

if __name__ == "__main__":
    migrate()
    name = f"timing-{uuid.uuid4().hex[:8]}"
    with pool().connection() as conn:
        have = conn.execute("SELECT count(*) AS n FROM customers WHERE churned IS NOT TRUE").fetchone()["n"]
        if not have:
            raise SystemExit("load customers first: python -m churn.load")
        conn.execute(
            f"INSERT INTO customers (id, {columns}) "
            f"SELECT 'timing-' || n || '-' || id, {columns} FROM customers, generate_series(1, %s) AS n "
            "WHERE churned IS NOT TRUE LIMIT %s", (100_000 // have + 1, max(100_000 - have, 0)))
    try:
        job = create_job(name)
        start = time.perf_counter()
        run_next()
        elapsed = time.perf_counter() - start
        with pool().connection() as conn:
            done = conn.execute("SELECT status, processed FROM batch_jobs WHERE id = %s", (job["id"],)).fetchone()
        print(f"{done['status']}: {done['processed']} rows in {elapsed:.1f} s (target < 300 s)")
    finally:
        with pool().connection() as conn:
            conn.execute("DELETE FROM predictions WHERE request_id = %s", (f"batch:{name}",))
            conn.execute("DELETE FROM batch_jobs WHERE request_id = %s", (name,))
            conn.execute("DELETE FROM customers WHERE id LIKE 'timing-%'")
~~~~

### 14.2 New file: `load/predict.js`

~~~~text
// k6 run load/predict.js          Change the load with:  k6 run -e RATE=50 load/predict.js
import http from "k6/http";
import { check } from "k6";

export const options = {
  scenarios: {
    steady: {
      executor: "constant-arrival-rate", // a fixed rate, even if the server slows down
      rate: Number(__ENV.RATE || 20),
      timeUnit: "1s",
      duration: __ENV.DURATION || "30s",
      preAllocatedVUs: 50,
      maxVUs: 200,
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<200"], // the requirement
    http_req_failed: ["rate<0.01"],
  },
};

const url = (__ENV.URL || "http://localhost:8000") + "/v1/predictions";
const headers = { "Content-Type": "application/json", "X-API-Key": __ENV.API_KEY || "dev-key" };

export default function () {
  const tenure = Math.floor(Math.random() * 72);
  const body = {
    customer_id: `load-${__VU}-${__ITER}`,
    features: {
      gender: "Female", senior_citizen: 0, partner: "No", dependents: "No", tenure: tenure,
      phone_service: "Yes", multiple_lines: "No", internet_service: "Fiber optic", online_security: "No",
      online_backup: "No", device_protection: "No", tech_support: "No", streaming_tv: "No",
      streaming_movies: "No", contract: "Month-to-month", paperless_billing: "Yes",
      payment_method: "Electronic check", monthly_charges: 70.5, total_charges: 70.5 * tenure,
    },
  };
  const response = http.post(url, JSON.stringify(body), { headers });
  check(response, { "status is 200": (r) => r.status === 200 });
}
~~~~

### What to understand

- k6 sends at a **fixed rate**, even if the server slows down.
- My 2-CPU machine: p95 **11 ms at 20 requests/s**; at 100 requests/s it saturated (p95 1.1 s). One API process has a limit, so know where yours is.
- 100,000 rows took **5.6 s**, against a 5-minute target.
- Availability (99.5 %) cannot be shown by a load test.
- Load-test predictions are stored like real ones and will distort the drift report. Remove them: `delete from predictions where customer_id like 'load-%'`.

### Try it

With the API running (local setup or Compose):
```bash
k6 run load/predict.js
k6 run -e RATE=100 load/predict.js       # find the limit
python -m load.batch_100k                # local setup; stop the worker first
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "test(load): k6 test and 100k batch timing"
git push
```


---

## Step 15: Documentation and delivery

**Goal:** Architecture, model card, decisions, API spec, and publishing the image.

Create the new files:

```bash
cd ~/projects/churn
mkdir -p docs docs/adr
touch ARCHITECTURE.md \
      README.md \
      docs/adr/0001-simple-model.md \
      docs/adr/0002-batch-and-rest.md \
      docs/adr/0003-mlflow.md \
      docs/adr/0004-manual-promotion.md \
      docs/adr/0005-production-pointer.md \
      docs/model-card.md
```

### 15.1 Replace the whole file: `.github/workflows/ci.yml`

~~~~yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    services:
      postgres:
        image: postgres:16
        env:
          POSTGRES_USER: churn
          POSTGRES_PASSWORD: churn
          POSTGRES_DB: churn_test
        ports: ["5434:5432"]
        options: >-
          --health-cmd "pg_isready -U churn" --health-interval 3s --health-retries 20
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install -r requirements.txt
      - run: pytest -q

  image:                          # CD: publish the image after tests pass on main
    needs: test
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - name: Lowercase image name (the registry rejects capitals)
        run: echo "IMAGE=ghcr.io/${GITHUB_REPOSITORY,,}" >> "$GITHUB_ENV"
      - uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/build-push-action@v7
        with:
          context: .
          push: true
          tags: |
            ${{ env.IMAGE }}:latest
            ${{ env.IMAGE }}:${{ github.sha }}
~~~~

### 15.2 New file: `ARCHITECTURE.md`

~~~~markdown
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
~~~~

### 15.3 New file: `README.md`

~~~~markdown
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
~~~~

### 15.4 New file: `docs/adr/0001-simple-model.md`

~~~~markdown
# ADR 0001: the simplest model near the best

**Status:** accepted

**Decision:** Pick the simplest candidate within 0.01 PR-AUC of the best.

**Alternatives:** Always the best score; deep learning.

**Reason:** Small tabular data; easier to explain and run.

**Cost we accept:** Possibly a tiny amount of accuracy.
~~~~

### 15.5 New file: `docs/adr/0002-batch-and-rest.md`

~~~~markdown
# ADR 0002: batch plus REST

**Status:** accepted

**Decision:** A daily batch job and an online endpoint.

**Alternatives:** Streaming.

**Reason:** Churn does not change by the second.

**Cost we accept:** Scores can be up to a day old.
~~~~

### 15.6 New file: `docs/adr/0003-mlflow.md`

~~~~markdown
# ADR 0003: MLflow for runs and versions

**Status:** accepted

**Decision:** Track runs and store models in MLflow.

**Alternatives:** A spreadsheet and files.

**Reason:** Reproducible and versioned.

**Cost we accept:** One more service.
~~~~

### 15.7 New file: `docs/adr/0004-manual-promotion.md`

~~~~markdown
# ADR 0004: manual approval

**Status:** accepted

**Decision:** Training registers a candidate; a person promotes it.

**Alternatives:** Automatic promotion.

**Reason:** A worse model cannot go live by itself.

**Cost we accept:** Someone has to do it.
~~~~

### 15.8 New file: `docs/adr/0005-production-pointer.md`

~~~~markdown
# ADR 0005: PostgreSQL says which model is in production

**Status:** accepted

**Decision:** model_versions.status is the single source of truth.

**Alternatives:** The MLflow alias.

**Reason:** Predictions reference the same table, and a unique index allows only one production model.

**Cost we accept:** The MLflow alias can be out of date if changed by hand.
~~~~

### 15.9 New file: `docs/model-card.md`

~~~~markdown
# Model card: telecom churn

**Purpose:** rank current customers by risk of leaving, to decide who gets a retention offer.
**Not for:** refusing service, changing prices, or any decision that harms a customer.

**Data:** IBM Telco Customer Churn sample, 7,043 customers, 26.5 % left. 11 customers with tenure 0 had
no total charges (set to 0). It is a sample dataset with no dates, so we cannot test on "future" customers.

**Model:** logistic regression, chosen because no other candidate was more than 0.01 better
(5-fold CV PR-AUC: logistic 0.669, balanced 0.667, random forest 0.672, gradient boosting 0.672).
Split 60/20/20, seed 42. Threshold 0.16, chosen on validation data assuming a missed churner costs 500 and
an unneeded offer costs 100. **These costs are assumptions.**

| Test set (1,409 rows) | Contact everybody (baseline) | Model |
|---|---|---|
| PR-AUC | 0.265 | 0.646 |
| ROC-AUC | 0.500 | 0.840 |
| Precision | 0.265 | 0.443 |
| Recall | 1.000 | 0.890 |
| F1 | 0.420 | 0.592 |
| Accuracy | 0.265 | 0.674 |
| Assumed cost | 103,500 | 62,300 |

Accuracy is low on purpose: with a low threshold we accept extra offers to miss fewer churners.

**Main factors:** tenure, total charges, internet service, contract, payment method. They show what the
model uses, not what causes churn. Tenure and total charges are correlated, which splits their importance.

**Bias check (test set)**

| Group | Rows | Recall | Precision |
|---|---|---|---|
| Female | 716 | 0.897 | 0.429 |
| Male | 693 | 0.884 | 0.459 |
| Not senior | 1175 | 0.867 | 0.417 |
| Senior | 234 | 0.958 | 0.532 |

Senior customers are flagged differently; their group is small. Gender and age group are model inputs:
ask whether your company may use them before real use. This check is not a fairness audit.

**Limits:** one company, one moment in time; no usage or support history; probabilities were not
separately calibrated (Brier 0.139); retraining on new data needs new outcomes.
~~~~

### What to understand

- The **model card** says what the model is for, how good it is and where it fails. Put **your** numbers in it if you change anything.
- The image is published only if tests pass. **Cloud deploy is not covered**: it needs a server or account of yours. Ask me when you choose one.

### Try it

```bash
python -c "import json; from churn.api import app; open('docs/openapi.json','w').write(json.dumps(app.openapi(), indent=1))"
```

### Commit

```bash
cd ~/projects/churn
git add .
git status          # read what you are about to commit
git commit -m "docs: architecture, model card, ADRs, OpenAPI and image publishing"
git push
```


---

## Done when

- [ ] The model clearly beats the baseline on the untouched test set
- [ ] `python -m churn.train` reproduces the same metrics twice
- [ ] `k6 run load/predict.js` passes its p95 < 200 ms threshold on your machine
- [ ] You can explain why the threshold is 0.16, and what would change it

## If something goes wrong

| Problem | Fix |
|---|---|
| `port is already allocated` | Another project uses it. Stop that one. |
| `database "churn_test" does not exist` | `docker compose down -v`, then `up -d` (erases data). |
| `/health` says 503 | Train, promote, then restart the API. |
| Error about a duplicate `mlflow_version`, or a model version not found | The database and MLflow storage are out of step (you deleted `mlflow.db` or switched to Compose). `docker compose down -v`, delete `mlflow.db` and `mlruns/`, start again. |
| `no labelled customers` | Run `python -m churn.load`. |
| Drift says it needs more predictions | Run a batch job, after promoting a model trained with step 11's code. |

## Questions to practise for interviews

1. Why is accuracy the wrong main metric here?
2. What is data leakage, and where did you prevent it?
3. Why choose logistic regression over gradient boosting?
4. Your drift report turns red. What do you do before retraining?
