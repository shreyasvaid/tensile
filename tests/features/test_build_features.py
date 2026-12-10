from __future__ import annotations

from pathlib import Path

import pandas as pd

from tensile.features.build_features import build_dataset
from tensile.graph.io import write_graph_json


def test_missing_history_is_not_treated_as_just_changed(tmp_path: Path) -> None:
    graph = tmp_path / "graph.json"
    write_graph_json(graph, ["old.c", "new.c", "gen.h"], [])
    pd.DataFrame({"file": ["old.c", "new.c", "gen.h"], "g_pagerank": [0.3, 0.3, 0.4]}).to_csv(
        tmp_path / "metrics.csv", index=False
    )
    pd.DataFrame(
        {
            "file": ["old.c", "new.c", "gen.h"],
            "h_commit_count": [5, 1, 0],
            "h_days_since_last_change": [100, 2, None],
            "h_file_age_days": [400, 2, None],
        }
    ).to_csv(tmp_path / "history.csv", index=False)
    pd.DataFrame({"file": ["old.c", "new.c"], "c_loc": [10, 20]}).to_csv(
        tmp_path / "code.csv", index=False
    )

    df = build_dataset(
        tmp_path, graph, tmp_path / "metrics.csv", tmp_path / "history.csv", tmp_path / "code.csv"
    ).set_index("file")

    assert df.loc["gen.h", "h_no_history"] == 1
    assert df.loc["old.c", "h_no_history"] == 0
    # Older than every file with history, not "changed today"
    assert df.loc["gen.h", "h_days_since_last_change"] == 101
    assert df.loc["gen.h", "h_file_age_days"] == 0
    assert df.loc["gen.h", "c_loc"] == 0
    assert not df.isna().any().any()
