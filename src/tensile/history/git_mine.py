from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tensile.history.gitlog import DEFAULT_BUGFIX_RE, RepoLog


@dataclass(frozen=True)
class GitHistoryConfig:
    half_life_days: float = 30.0
    recent_days: int = 90  # window for h_commits_recent
    cochange_days: int = 365  # window for h_cochange_partners
    # Commits touching more files than this (reformatting, license headers,
    # vendored imports) say little about which files depend on each other.
    cochange_max_files: int = 50
    minor_author_share: float = 0.05  # below this share of a file's commits


def _is_bugfix(subject: str) -> bool:
    return bool(DEFAULT_BUGFIX_RE.search(subject or ""))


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
      h_commits_recent       commits in the last `recent_days`
      h_bugfix_commits       past commits whose subject looks like a bug fix
      h_recent_bugfixes      the same, recency-weighted
      h_bugfix_ratio         bug-fix commits / commits
      h_top_author_share     share of commits by the file's most frequent author
      h_minor_authors        authors below `minor_author_share` of its commits
      h_cochange_partners    distinct files changed in the same commits, last `cochange_days`
    """
    cfg = cfg or GitHistoryConfig()
    files = list(files)
    if repo_log is None:
        repo_log = RepoLog.load(repo_root, until=asof)
    T = _parse_asof(asof)
    per_file = repo_log.follow(files, asof)

    rows: list[dict] = []
    for f in files:
        author_commits: Counter[str] = Counter()
        times: list[datetime] = []
        added_total = deleted_total = 0
        recent_churn = recent_commits = recent_bugfixes = 0.0
        commits_recent = bugfixes = 0
        partners: set[str] = set()

        for commit, change in per_file[f]:
            t = datetime.fromtimestamp(commit.authored, tz=timezone.utc)
            age_days = (T - t).total_seconds() / 86400
            author_commits[commit.author] += 1
            times.append(t)
            w = _decay_weight(age_days, cfg.half_life_days)
            recent_commits += w
            if age_days <= cfg.recent_days:
                commits_recent += 1
            if _is_bugfix(commit.subject):
                bugfixes += 1
                recent_bugfixes += w
            if age_days <= cfg.cochange_days and len(commit.changes) <= cfg.cochange_max_files:
                partners.update(ch.new_path for ch in commit.changes if ch is not change)
            if change.added is None or change.deleted is None:  # binary
                continue
            added_total += change.added
            deleted_total += change.deleted
            recent_churn += w * (change.added + change.deleted)

        n = len(times)
        if times:
            days_since_last = (T - max(times)).days
            file_age_days = (T - min(times)).days
        else:
            days_since_last = file_age_days = None
        top_share = max(author_commits.values()) / n if n else 0.0
        minor = (
            sum(1 for c in author_commits.values() if c / n < cfg.minor_author_share) if n else 0
        )

        rows.append(
            dict(
                file=f,
                h_commit_count=n,
                h_author_count=len(author_commits),
                h_loc_added=added_total,
                h_loc_deleted=deleted_total,
                h_loc_churn=added_total + deleted_total,
                h_days_since_last_change=days_since_last,
                h_file_age_days=file_age_days,
                h_recent_churn=recent_churn,
                h_recent_commits=recent_commits,
                h_commits_recent=commits_recent,
                h_bugfix_commits=bugfixes,
                h_recent_bugfixes=recent_bugfixes,
                h_bugfix_ratio=bugfixes / n if n else 0.0,
                h_top_author_share=top_share,
                h_minor_authors=minor,
                h_cochange_partners=len(partners),
            )
        )

    return pd.DataFrame(rows)
