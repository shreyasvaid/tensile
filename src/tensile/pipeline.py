"""
Build a labeled, point-in-time dataset for one as-of date.

For as-of date T and horizon H:
  - graph + code features come from the source tree at the last commit <= T
  - history features use commits up to the end of day T
  - labels mark files touched by bug-fix commits in (T, T+H]
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from tensile.features.build_features import build_dataset
from tensile.features.code_stats import compute_code_stats
from tensile.graph.build_includes import build_includes_graph
from tensile.graph.io import write_graph_json
from tensile.graph.metrics import GraphMetricsConfig, compute_file_metrics, write_metrics_csv
from tensile.history.git_mine import GitHistoryConfig, extract_file_history
from tensile.history.gitlog import RepoLog
from tensile.history.labels import build_bugfix_labels
from tensile.paths import SnapshotPaths
from tensile.risk.train import CHANGED_COL, LABEL_COL
from tensile.snapshot import commit_at, export_c_sources


def shift_date(day: str, days: int) -> str:
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return (d + timedelta(days=days)).strftime("%Y-%m-%d")


def build_snapshot(
    repo_root: Path,
    asof: str,
    horizon_days: int,
    half_life_days: float,
    out: SnapshotPaths,
    log=print,
    repo_log: RepoLog | None = None,
) -> dict:
    """
    Write all artifacts for one snapshot into `out.dir` and return its metadata.
    Pass `repo_log` (the repo's parsed history) to share it across snapshots.
    """
    repo_root = repo_root.resolve()
    if repo_log is None:
        repo_log = RepoLog.load(repo_root)
    sha = commit_at(repo_root, asof)
    if sha is None:
        raise ValueError(f"No commits at or before {asof}; pick a later as-of date.")

    out.dir.mkdir(parents=True, exist_ok=True)

    # 1) Graph + code stats from the source tree as of T
    with tempfile.TemporaryDirectory(prefix="tensile-snapshot-") as tmp:
        tree = Path(tmp)
        n_exported = export_c_sources(repo_root, sha, tree)
        graph = build_includes_graph(tree)
        write_graph_json(
            out.graph_json,
            nodes=graph.nodes,
            edges=graph.edges,
            meta={
                "asof": asof,
                "commit": sha,
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "include_directives_total": int(sum(graph.include_total.values())),
                "unresolved_includes_total": int(sum(graph.unresolved_includes.values())),
            },
        )
        metrics = compute_file_metrics(
            graph.nodes, graph.edges, cfg=GraphMetricsConfig(compute_betweenness=False)
        )
        write_metrics_csv(metrics, out.metrics_csv)
        compute_code_stats(tree, graph.nodes).to_csv(out.code_stats_csv, index=False)
    log(f"[{asof}] snapshot {sha[:12]}: {len(graph.nodes)} files, {len(graph.edges)} include edges")
    if n_exported == 0:
        log(f"[{asof}] warning: no .c/.h files at this commit")

    # 2) History up to T
    history = extract_file_history(
        repo_root,
        graph.nodes,
        asof=asof,
        cfg=GitHistoryConfig(half_life_days=half_life_days),
        repo_log=repo_log,
    )
    history.to_csv(out.history_csv, index=False)
    log(f"[{asof}] history extracted")

    # 3) Joined features
    dataset = build_dataset(
        repo_root=repo_root,
        graph_json=out.graph_json,
        metrics_csv=out.metrics_csv,
        history_csv=out.history_csv,
        code_stats_csv=out.code_stats_csv,
    )
    dataset.to_csv(out.dataset_csv, index=False)

    # 4) Labels from (T, T+H]
    labels = build_bugfix_labels(
        repo_root, graph.nodes, asof=asof, horizon_days=horizon_days, repo_log=repo_log
    )
    labels.to_csv(out.labels_csv, index=False)
    labeled = dataset.merge(labels, on="file", how="left")
    for col in (LABEL_COL, CHANGED_COL):
        labeled[col] = labeled[col].fillna(0).astype(int)
    labeled.to_csv(out.dataset_labeled_csv, index=False)

    n_pos = int(labeled[LABEL_COL].sum())
    meta = {
        "asof": asof,
        "commit": sha,
        "horizon_days": horizon_days,
        "label_window": f"({asof}, {shift_date(asof, horizon_days)}]",
        "effective_horizon_days": labels.attrs.get("effective_horizon_days"),
        "bugfix_commit_count": labels.attrs.get("bugfix_commit_count"),
        "n_files": int(len(labeled)),
        "n_positive": n_pos,
        "positive_rate": n_pos / len(labeled) if len(labeled) else 0.0,
    }
    out.meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[{asof}] labels: {n_pos}/{len(labeled)} positive, window {meta['label_window']}")
    return meta


def read_snapshot_meta(out: SnapshotPaths) -> dict:
    return json.loads(out.meta_json.read_text(encoding="utf-8"))


def load_features(path: Path, feature_cols: list[str]) -> pd.DataFrame:
    """Read a dataset and align it to the model's feature columns (missing -> 0)."""
    df = pd.read_csv(path)
    return df.reindex(columns=feature_cols, fill_value=0).astype(float)
