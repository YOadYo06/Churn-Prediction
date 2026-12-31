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