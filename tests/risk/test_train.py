from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tensile.risk.explain import explain_file
from tensile.risk.models import MODEL_NAMES, make_model
from tensile.risk.train import save_model, train_model


def test_label_window_columns_are_never_features(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "file": ["a.c", "b.c", "c.c", "d.c"],
            "h_recent_churn": [10.0, 0.0, 5.0, 1.0],
            "y_bugfix_next": [1, 0, 1, 0],
            "y_changed_next": [1, 0, 1, 1],
        }
    )
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    assert train_model(p).feature_cols == ["h_recent_churn"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_trains_and_explains(name: str, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n = 200
    churn = rng.exponential(10, n)
    df = pd.DataFrame(
        {
            "file": [f"f{i}.c" for i in range(n)],
            "h_recent_churn": churn,
            "c_loc": rng.integers(10, 5000, n).astype(float),
            "y_bugfix_next": (churn + rng.normal(0, 5, n) > 15).astype(int),
        }
    )
    data = tmp_path / "d.csv"
    df.to_csv(data, index=False)
    tr = train_model(data, name)
    model_path = tmp_path / "m.joblib"
    save_model(model_path, tr)

    hot = df.loc[df["h_recent_churn"].idxmax(), "file"]
    ex = explain_file(data, model_path, hot, topn=2)
    assert ex.score > 0.5
    assert ex.top_positive[0][0] == "h_recent_churn"


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("svm")
