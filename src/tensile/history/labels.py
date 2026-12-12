from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from tensile.history.gitlog import DEFAULT_BUGFIX_RE, RepoLog


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root)] + args,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git command failed")
    return proc.stdout


def _parse_day(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def latest_commit_time(repo_root: Path) -> datetime | None:
    """Commit time of HEAD (UTC), or None if it cannot be determined."""
    try:
        out = _run_git(repo_root, ["log", "-1", "--format=%ct", "HEAD"]).strip()
    except Exception:
        return None
    if not out.isdigit():
        return None
    return datetime.fromtimestamp(int(out), tz=timezone.utc)


def effective_horizon_days(
    asof: str, horizon_days: int, latest_commit: datetime | None
) -> float | None:
    """
    How many days of the label window (T, T+Δ] the repo history actually covers.

    Returns None if the latest commit is unknown. A value below `horizon_days`
    means labels are truncated: files can't be labeled positive for fixes that
    haven't happened in this checkout yet.
    """
    if latest_commit is None:
        return None
    window_start = _parse_day(asof) + timedelta(days=1)  # end of day T; T is exclusive
    covered = (latest_commit - window_start).total_seconds() / 86400
    return float(max(0.0, min(float(horizon_days), covered)))


def build_bugfix_labels(
    repo_root: Path,
    files: Iterable[str],
    asof: str,
    horizon_days: int = 180,
    bugfix_regex: re.Pattern = DEFAULT_BUGFIX_RE,
    repo_log: RepoLog | None = None,
) -> pd.DataFrame:
    """
    Label file u as 1 if it is modified by a bug-fix commit in (T, T+Δ], else 0.
    Also record whether u is modified by any commit in that window.
    T = asof date (YYYY-MM-DD), Δ = horizon_days, in whole UTC days.

    The window starts after the end of day T, because history features include
    all of day T; a commit on day T must not be both a feature and a label.
    Pass `repo_log` to reuse one parsed history across snapshots.
    """
    repo_root = repo_root.resolve()
    end = (_parse_day(asof) + timedelta(days=horizon_days)).strftime("%Y-%m-%d")
    if repo_log is None:
        repo_log = RepoLog.load(repo_root, until=end)
    touched, n_bugfix = repo_log.touched_by_bugfixes(asof, end, bugfix_regex)
    changed = repo_log.touched(asof, end)

    # y_changed_next is not a training target or feature: it lets evaluation
    # ask whether a ranking separates fixed files from files that merely changed.
    df = pd.DataFrame(
        [
            {"file": f, "y_bugfix_next": int(f in touched), "y_changed_next": int(f in changed)}
            for f in files
        ],
        columns=["file", "y_bugfix_next", "y_changed_next"],
    )

    # Useful metadata for debugging
    df.attrs["bugfix_commit_count"] = n_bugfix
    df.attrs["horizon_days"] = horizon_days
    df.attrs["asof"] = asof
    df.attrs["effective_horizon_days"] = effective_horizon_days(
        asof, horizon_days, latest_commit_time(repo_root)
    )

    return df
