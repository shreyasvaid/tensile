from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tensile.history.gitlog import RepoLog


@dataclass(frozen=True)
class GitHistoryConfig:
    half_life_days: float = 30.0


def _parse_asof(asof: str) -> datetime:
    # asof is YYYY-MM-DD; ages are measured from its start, as before
    return datetime.strptime(asof, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _decay_weight(delta_days: float, half_life_days: float) -> float:
    return 2.0 ** (-delta_days / half_life_days)


def extract_file_history(
    repo_root: Path,
    files: Iterable[str],
    asof: str,
    cfg: GitHistoryConfig | None = None,
    repo_log: RepoLog | None = None,
) -> pd.DataFrame:
    """
    Per-file git history features up to and including `asof` (YYYY-MM-DD, UTC).

    Renames are followed back, and lines changed under a file's earlier names
    count toward it. Pass `repo_log` to reuse one parsed history across snapshots.

    Columns:
      file
      h_commit_count
      h_author_count
      h_loc_added
      h_loc_deleted
      h_loc_churn
      h_days_since_last_change
      h_file_age_days
      h_recent_churn
      h_recent_commits
    """
    cfg = cfg or GitHistoryConfig()
    files = list(files)
    if repo_log is None:
        repo_log = RepoLog.load(repo_root, until=asof)
    T = _parse_asof(asof)
    per_file = repo_log.follow(files, asof)

    rows: list[dict] = []
    for f in files:
        authors: set[str] = set()
        times: list[datetime] = []
        added_total = deleted_total = 0
        recent_churn = recent_commits = 0.0

        for commit, change in per_file[f]:
            t = datetime.fromtimestamp(commit.authored, tz=timezone.utc)
            authors.add(commit.author)
            times.append(t)
            w = _decay_weight((T - t).total_seconds() / 86400, cfg.half_life_days)
            recent_commits += w
            if change.added is None or change.deleted is None:  # binary
                continue
            added_total += change.added
            deleted_total += change.deleted
            recent_churn += w * (change.added + change.deleted)

        if times:
            days_since_last = (T - max(times)).days
            file_age_days = (T - min(times)).days
        else:
            days_since_last = file_age_days = None

        rows.append(
            dict(
                file=f,
                h_commit_count=len(times),
                h_author_count=len(authors),
                h_loc_added=added_total,
                h_loc_deleted=deleted_total,
                h_loc_churn=added_total + deleted_total,
                h_days_since_last_change=days_since_last,
                h_file_age_days=file_age_days,
                h_recent_churn=recent_churn,
                h_recent_commits=recent_commits,
            )
        )

    return pd.DataFrame(rows)
