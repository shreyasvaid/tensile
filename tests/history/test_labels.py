from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from tensile.history import labels


def test_build_bugfix_labels_no_bugfix_commits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_out = "sha1|refactor: rename thing\nsha2|docs: update\n"

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        if args and args[0] == "log":
            return log_out
        raise AssertionError(f"unexpected git command: {args}")

    monkeypatch.setattr(labels, "_run_git", fake_run_git)

    df = labels.build_bugfix_labels(tmp_path, ["a.c", "b.c"], asof="2025-01-01", horizon_days=30)
    assert isinstance(df, pd.DataFrame)
    assert df["y_bugfix_next"].tolist() == [0, 0]
    assert df.attrs["bugfix_commit_count"] == 0


def test_build_bugfix_labels_marks_touched_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_out = "sha_fix|Fix crash in parser\nsha_other|chore: fmt\n"

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        if args and args[0] == "log":
            return log_out
        if args and args[0] == "show":
            sha = args[-1]
            if sha == "sha_fix":
                return "a.c\nsub/dir/b.c\n"
            return ""
        return ""

    monkeypatch.setattr(labels, "_run_git", fake_run_git)

    df = labels.build_bugfix_labels(
        tmp_path, ["a.c", "b.c", "sub/dir/b.c"], asof="2025-01-01", horizon_days=30
    )
    got = dict(zip(df["file"], df["y_bugfix_next"], strict=False))

    assert got["a.c"] == 1
    assert got["sub/dir/b.c"] == 1
    assert got["b.c"] == 0
    assert df.attrs["bugfix_commit_count"] == 1


def test_label_window_starts_after_asof_day(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[list[str]] = []

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        seen.append(args)
        return ""

    monkeypatch.setattr(labels, "_run_git", fake_run_git)
    labels.build_bugfix_labels(tmp_path, ["a.c"], asof="2025-01-01", horizon_days=30)
    log_args = seen[0]
    assert "--after=2025-01-01 23:59:59 +0000" in log_args
    assert "--before=2025-01-31 23:59:59 +0000" in log_args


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
