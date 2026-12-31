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