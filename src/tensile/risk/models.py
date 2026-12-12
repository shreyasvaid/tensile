"""
The learners Tensile can train. Hyperparameters are fixed here, not tuned on
evaluation windows, so a backtest compares learners rather than tuning runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Chosen on the backtest's selection windows (2023-06 to 2024-06) over five
# repos, then confirmed on later windows: log-scaled logistic regression,
# trained on three pooled snapshots, without graph or code features (both
# lowered ROC-AUC in every repo). See docs/results.md.
DEFAULT_MODEL = "logreg_log@3:-g_,c_"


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


@dataclass(frozen=True)
class Spec:
    text: str
    learner: str | None  # None for a raw baseline
    pool: int = 1
    keep: tuple[str, ...] = ()
    drop_prefixes: tuple[str, ...] = ()

    @property
    def baseline_of(self) -> str | None:
        """For a learned scorer, its churn-and-size twin (same learner and pool)."""
        if self.learner is None or self.keep:
            return None
        return f"{self.learner}{'' if self.pool == 1 else f'@{self.pool}'}:+h_recent_churn,c_loc"

    def columns(self, available: list[str]) -> list[str]:
        if self.keep:
            return [c for c in self.keep if c in available]
        return [c for c in available if not c.startswith(self.drop_prefixes or ("\0",))]


def parse_model_spec(text: str) -> Spec:
    """LEARNER[@POOL][:+keep,cols | :-drop_prefixes], e.g. logreg_log@3:-g_,c_"""
    head, _, feats = text.partition(":")
    learner, _, pool = head.partition("@")
    if learner not in MODEL_NAMES:
        raise ValueError(f"Unknown model {text!r}: learner must be one of {', '.join(MODEL_NAMES)}")
    if pool and not (pool.isdigit() and int(pool) >= 1):
        raise ValueError(f"Bad pool size in {text!r}")
    keep: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    if feats.startswith("+"):
        keep = tuple(f for f in feats[1:].split(",") if f)
    elif feats.startswith("-"):
        drop = tuple(f for f in feats[1:].split(",") if f)
    elif feats:
        raise ValueError(f"Features in {text!r} must start with + (keep) or - (drop)")
    return Spec(text, learner, int(pool or 1), keep, drop)
