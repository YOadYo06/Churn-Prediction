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