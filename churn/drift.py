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