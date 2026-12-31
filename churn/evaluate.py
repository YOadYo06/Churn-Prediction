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