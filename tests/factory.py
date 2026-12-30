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