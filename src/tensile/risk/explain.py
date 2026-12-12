from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tensile.risk.train import ID_COL, load_bundle


@dataclass(frozen=True)
class Explanation:
    file: str
    score: float
    top_positive: list[tuple[str, float]]
    top_negative: list[tuple[str, float]]


def explain_file(
    dataset_labeled_csv: Path,
    model_path: Path,
    file: str,
    topn: int = 8,
) -> Explanation:
    df = pd.read_csv(dataset_labeled_csv)
    if file not in set(df[ID_COL]):
        raise ValueError(f"File not found in dataset: {file}")

    bundle = load_bundle(model_path)
    model, feat_cols = bundle["model"], bundle["feature_cols"]

    row = df[df[ID_COL] == file].iloc[0]
    x = pd.to_numeric(row.reindex(feat_cols), errors="coerce").fillna(0.0).to_numpy(float)[None, :]
    score = float(model.predict_proba(x)[0, 1])

    reference = bundle.get("reference")
    if reference is None:  # models saved before references were stored: linear only
        z = model.named_steps["scaler"].transform(x).reshape(-1)
        contrib = model.named_steps["clf"].coef_.reshape(-1) * z
    else:
        # Works for any model: how much the score drops if this one feature
        # were typical (the training median) and everything else stayed put.
        probes = np.repeat(x, len(feat_cols), axis=0)
        for j, f in enumerate(feat_cols):
            probes[j, j] = reference.get(f, 0.0)
        contrib = score - model.predict_proba(probes)[:, 1]

    pairs = list(zip(feat_cols, contrib, strict=True))
    top_pos = [(f, float(v)) for f, v in sorted(pairs, key=lambda t: t[1], reverse=True)[:topn]]
    top_neg = [(f, float(v)) for f, v in sorted(pairs, key=lambda t: t[1])[:topn]]

    return Explanation(file=file, score=score, top_positive=top_pos, top_negative=top_neg)
