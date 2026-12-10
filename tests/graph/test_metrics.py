from __future__ import annotations

import pandas as pd

from tensile.graph.io import GraphEdge
from tensile.graph.metrics import compute_file_metrics


def test_compute_file_metrics_basic() -> None:
    nodes = ["a.c", "b.c", "c.c"]
    edges = [
        GraphEdge(src="a.c", dst="b.c", type="include"),
        GraphEdge(src="b.c", dst="c.c", type="include"),
        GraphEdge(src="c.c", dst="a.c", type="include"),
        GraphEdge(src="a.c", dst="c.c", type="other"),  # ignored
    ]

    df = compute_file_metrics(nodes, edges)
    assert isinstance(df, pd.DataFrame)
    assert set(df["file"]) == set(nodes)
    assert set(df.columns) >= {"file", "g_in_nbrs", "g_out_nbrs", "g_pagerank", "g_scc_size"}

    scc = dict(zip(df["file"], df["g_scc_size"], strict=False))
    assert scc["a.c"] == 3
    assert scc["b.c"] == 3
    assert scc["c.c"] == 3
