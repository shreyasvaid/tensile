from __future__ import annotations

from pathlib import Path

import pandas as pd

from tensile.risk.train import train_logreg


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
    assert train_logreg(p).feature_cols == ["h_recent_churn"]
