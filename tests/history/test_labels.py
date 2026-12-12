from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from tensile.history import labels
from tensile.history.gitlog import Change, Commit, RepoLog, end_of_day


def _log(*commits: tuple[str, str, list[str]]) -> RepoLog:
    """(day, subject, paths) -> a RepoLog with each commit at 12:00 UTC that day."""
    out = []
    for i, (day, subject, paths) in enumerate(commits):
        ts = int(end_of_day(day).timestamp()) - 12 * 3600
        out.append(Commit(str(i), ts, ts, "a", subject, [Change(p, p, 1, 0) for p in paths]))
    return RepoLog(out)


def test_build_bugfix_labels_no_bugfix_commits(tmp_path: Path) -> None:
    log = _log(("2025-01-05", "refactor: rename thing", ["a.c"]), ("2025-01-06", "docs", ["b.c"]))
    df = labels.build_bugfix_labels(tmp_path, ["a.c", "b.c"], "2025-01-01", 30, repo_log=log)
    assert isinstance(df, pd.DataFrame)
    assert df["y_bugfix_next"].tolist() == [0, 0]
    assert df.attrs["bugfix_commit_count"] == 0


def test_build_bugfix_labels_marks_touched_files(tmp_path: Path) -> None:
    log = _log(
        ("2025-01-05", "Fix crash in parser", ["a.c", "sub/dir/b.c"]),
        ("2025-01-06", "chore: fmt", ["b.c"]),
    )
    df = labels.build_bugfix_labels(
        tmp_path, ["a.c", "b.c", "sub/dir/b.c"], "2025-01-01", 30, repo_log=log
    )
    got = dict(zip(df["file"], df["y_bugfix_next"], strict=False))
    assert got == {"a.c": 1, "b.c": 0, "sub/dir/b.c": 1}
    assert df.attrs["bugfix_commit_count"] == 1


def test_label_window_is_after_asof_day_through_horizon(tmp_path: Path) -> None:
    log = _log(
        ("2025-01-01", "fix on the as-of day", ["a.c"]),
        ("2025-01-31", "fix on the last day", ["b.c"]),
        ("2025-02-01", "fix one day late", ["c.c"]),
    )
    df = labels.build_bugfix_labels(tmp_path, ["a.c", "b.c", "c.c"], "2025-01-01", 30, repo_log=log)
    assert df["y_bugfix_next"].tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    ("latest", "expected"),
    [
        (None, None),
        (datetime(2025, 7, 1, tzinfo=timezone.utc), 30.0),  # well past the window
        (datetime(2025, 1, 19, 12, tzinfo=timezone.utc), 17.5),  # truncated
        (datetime(2024, 12, 1, tzinfo=timezone.utc), 0.0),  # history ends before T
    ],
)
def test_effective_horizon_days(latest: datetime | None, expected: float | None) -> None:
    got = labels.effective_horizon_days("2025-01-01", 30, latest)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_labels_record_any_change_separately(tmp_path: Path) -> None:
    log = _log(
        ("2025-01-05", "fix crash", ["a.c"]),
        ("2025-01-06", "add feature", ["b.c"]),
    )
    df = labels.build_bugfix_labels(tmp_path, ["a.c", "b.c", "c.c"], "2025-01-01", 30, repo_log=log)
    assert df["y_bugfix_next"].tolist() == [1, 0, 0]
    assert df["y_changed_next"].tolist() == [1, 1, 0]
