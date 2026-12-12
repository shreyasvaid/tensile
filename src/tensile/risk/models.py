"""
The learners Tensile can train. Hyperparameters are fixed here, not tuned on
evaluation windows, so a backtest compares learners rather than tuning runs.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DEFAULT_MODEL = "logreg"


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """log(1 + |x|) with x's sign: tames heavy tails (churn, LOC) and keeps 0 at 0."""
    return np.sign(x) * np.log1p(np.abs(x))


def _logreg() -> LogisticRegression:
    return LogisticRegression(max_iter=5000, class_weight="balanced")


def make_model(name: str) -> Pipeline:
    """
    logreg      standardized logistic regression on raw features
    logreg_log  the same after signed log1p, so a few huge files can't dominate
    hgb         gradient-boosted trees: nonlinear, interactions, scale-free
    """
    if name == "logreg":
        steps = [("scaler", StandardScaler()), ("clf", _logreg())]
    elif name == "logreg_log":
        steps = [
            ("log", FunctionTransformer(signed_log1p)),
            ("scaler", StandardScaler()),
            ("clf", _logreg()),
        ]
    elif name == "hgb":
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=0,
        )
        steps = [("clf", clf)]
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}")
    return Pipeline(steps=steps)


MODEL_NAMES = ("logreg", "logreg_log", "hgb")
