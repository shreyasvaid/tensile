from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DEFAULT_BUGFIX_RE = re.compile(
    r"(?i)\b(fix|bug|crash|segfault|overflow|leak|regression|uaf|use-after-free|null)\b"
)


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
) -> pd.DataFrame:
    """
    Label file u as 1 if it is modified by a bug-fix commit in (T, T+Δ], else 0.
    T = asof date (YYYY-MM-DD), Δ = horizon_days, in whole UTC days.

    The window starts after the end of day T, because history features include
    all of day T; a commit on day T must not be both a feature and a label.
    """
    repo_root = repo_root.resolve()
    T = _parse_day(asof)
    end = T + timedelta(days=horizon_days)

    # We’ll query bug-fix commits in the window and collect touched file paths.
    # Format: SHA|subject
    log = _run_git(
        repo_root,
        [
            "log",
            f"--after={asof} 23:59:59 +0000",
            f"--before={end.strftime('%Y-%m-%d')} 23:59:59 +0000",
            "--format=%H|%s",
        ],
    ).strip()

    bugfix_shas: list[str] = []
    if log:
        for line in log.splitlines():
            parts = line.split("|", 1)
            if len(parts) != 2:
                continue
            sha, subject = parts
            if bugfix_regex.search(subject or ""):
                bugfix_shas.append(sha)

    touched: set[str] = set()
    # For each bugfix commit, list touched files
    for sha in bugfix_shas:
        try:
            out = _run_git(
                repo_root, ["show", "--name-only", "--relative", "--pretty=format:", sha]
            ).strip()
        except Exception:
            continue
        for p in out.splitlines():
            p = p.strip()
            if not p:
                continue
            touched.add(p)

    rows = []
    for f in files:
        rows.append({"file": f, "y_bugfix_next": 1 if f in touched else 0})

    df = pd.DataFrame(rows)

    # Useful metadata for debugging
    df.attrs["bugfix_commit_count"] = len(bugfix_shas)
    df.attrs["horizon_days"] = horizon_days
    df.attrs["asof"] = asof
    df.attrs["effective_horizon_days"] = effective_horizon_days(
        asof, horizon_days, latest_commit_time(repo_root)
    )

    return df
