from __future__ import annotations

from pathlib import Path

import pandas as pd

from tensile.graph.io import read_graph_json


def _fill_missing_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Files with no commits before the as-of date have no "days since last change"
    or "file age". Filling those with 0 would make them look like they changed
    that very day, the strongest risk signal. Instead, flag them explicitly and
    treat them as older than any file that has history.
    """
    df = df.copy()
    commits = df["h_commit_count"] if "h_commit_count" in df else pd.Series(0, index=df.index)
    no_history = commits.fillna(0) == 0
    df["h_no_history"] = no_history.astype(int)

    if "h_days_since_last_change" in df:
        observed = df.loc[~no_history, "h_days_since_last_change"].dropna()
        stale = float(observed.max()) + 1 if len(observed) else 0.0
        df.loc[no_history, "h_days_since_last_change"] = stale
    if "h_file_age_days" in df:
        df.loc[no_history, "h_file_age_days"] = 0
    return df


def build_dataset(
    repo_root: Path,
    graph_json: Path,
    metrics_csv: Path,
    history_csv: Path,
    code_stats_csv: Path,
) -> pd.DataFrame:
    """
    Join graph metrics + git history + code stats into one row per file.
    """
    nodes, _, _ = read_graph_json(graph_json)
    base = pd.DataFrame({"file": nodes})

    metrics = pd.read_csv(metrics_csv)
    history = pd.read_csv(history_csv)
    code = pd.read_csv(code_stats_csv)

    df = base.merge(metrics, on="file", how="left")
    df = df.merge(history, on="file", how="left")
    df = df.merge(code, on="file", how="left")

    df = _fill_missing_history(df)

    # Fill remaining NaNs (e.g., code stats for files missing on disk)
    for c in df.columns:
        if c == "file":
            continue
        df[c] = df[c].fillna(0)

    return df
