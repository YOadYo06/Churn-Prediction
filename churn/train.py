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