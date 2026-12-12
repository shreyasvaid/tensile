from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from tensile.risk.models import DEFAULT_MODEL, make_model, parse_model_spec

LABEL_COL = "y_bugfix_next"
CHANGED_COL = "y_changed_next"  # outcome in the label window, for evaluation only
ID_COL = "file"

# Columns we do NOT train on: identifiers and anything from the label window
DROP_COLS = {ID_COL, LABEL_COL, CHANGED_COL}


@dataclass(frozen=True)
class TrainResult:
    model: Pipeline
    feature_cols: list[str]
    name: str
    reference: dict[str, float]  # training medians, the baseline for explanations


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP_COLS]


def fit_model(df: pd.DataFrame, feature_cols: list[str], name: str = "logreg") -> Pipeline:
    """Fit learner `name` (see tensile.risk.models) on `feature_cols` of a labeled dataset."""
    X = df.reindex(columns=feature_cols, fill_value=0).astype(float).to_numpy()
    y = df[LABEL_COL].astype(int).to_numpy()
    if len(set(y.tolist())) < 2:
        raise ValueError(
            f"Training labels are all {int(y[0]) if len(y) else 0}: the model needs both "
            "files with and without bug fixes in the training window. "
            "Use an earlier training date or a longer horizon."
        )
    model = make_model(name)
    model.fit(X, y)
    return model


def train_model(dataset_labeled_csvs: Path | list[Path], spec: str = DEFAULT_MODEL) -> TrainResult:
    """
    Train model `spec` (e.g. "logreg_log@3:-g_,c_"; see tensile.risk.models) on
    one labeled dataset or several stacked ones, newest first. The spec's pool
    size is the most it will use; a young repo may not have that many.
    """
    paths = (
        [dataset_labeled_csvs] if isinstance(dataset_labeled_csvs, Path) else dataset_labeled_csvs
    )
    parsed = parse_model_spec(spec)
    if not 1 <= len(paths) <= parsed.pool:
        raise ValueError(
            f"Model {spec!r} trains on 1 to {parsed.pool} snapshot(s), got {len(paths)}"
        )
    frames = [pd.read_csv(p) for p in paths]
    cols = parsed.columns(feature_columns(frames[0]))
    if not cols:
        raise ValueError(f"Model {spec!r} leaves no feature columns")
    df = pd.concat(frames, ignore_index=True)
    reference = df[cols].astype(float).median().to_dict()
    assert parsed.learner is not None
    return TrainResult(fit_model(df, cols, parsed.learner), cols, spec, reference)


def save_model(out_path: Path, tr: TrainResult) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": tr.model,
            "feature_cols": tr.feature_cols,
            "name": tr.name,
            "reference": tr.reference,
        },
        out_path,
    )


def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def load_model(path: Path):
    obj = load_bundle(path)
    return obj["model"], obj["feature_cols"]
