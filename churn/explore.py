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