from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tensile.risk.train import LABEL_COL, load_model


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    idx = np.argsort(-scores, kind="stable")[:k]
    return float(y_true[idx].mean()) if k > 0 else 0.0


def _auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC-AUC, or None when only one class is present (it is undefined then)."""
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, scores))


def evaluate(
    dataset_labeled_csv: Path,
    model_path: Path,
    out_json: Path,
    ks: list[int] | None = None,
    extra: dict | None = None,
) -> dict:
    if ks is None:
        ks = [10, 20, 50]
    df = pd.read_csv(dataset_labeled_csv)
    y = df[LABEL_COL].astype(int).to_numpy()

    model, feat_cols = load_model(model_path)
    X = df.reindex(columns=feat_cols, fill_value=0).astype(float).to_numpy()
    scores = model.predict_proba(X)[:, 1]

    # Baselines
    baselines = {
        "recent_churn": df.get("h_recent_churn", pd.Series([0] * len(df))).astype(float).to_numpy(),
        "pagerank": df.get("g_pagerank", pd.Series([0] * len(df))).astype(float).to_numpy(),
        "loc": df.get("c_loc", pd.Series([0] * len(df))).astype(float).to_numpy(),
    }

    results = {
        "n_files": int(len(df)),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "ks": ks,
        "model": {},
        "baselines": {},
        **(extra or {}),
    }

    # ROC-AUC can be unstable with very small positives but still useful
    results["model"]["roc_auc"] = _auc(y, scores)

    results["model"]["precision_at_k"] = {str(k): precision_at_k(y, scores, k) for k in ks}

    for name, b in baselines.items():
        results["baselines"][name] = {
            "roc_auc": _auc(y, b),
            "precision_at_k": {str(k): precision_at_k(y, b, k) for k in ks},
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
