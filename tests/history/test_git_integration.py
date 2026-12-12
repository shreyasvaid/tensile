"""Run history and labels against a real git repo with controlled commit dates."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tensile.history.git_mine import extract_file_history
from tensile.history.labels import build_bugfix_labels


@pytest.fixture
def repo(git_repo) -> Path:
    repo, commit = git_repo
    commit("a.c", "init a", "2025-01-01T12:00:00+0000")
    commit("b.c", "init b", "2025-01-01T12:00:00+0000")
    # Late on the as-of day (UTC): belongs to history, must not become a label.
    commit("a.c", "fix crash in a", "2025-01-10T23:30:00+0000")
    # Next day: inside the label window.
    commit("b.c", "fix leak in b", "2025-01-11T00:30:00+0000")
    return repo


def test_asof_day_commit_is_history_not_label(repo: Path) -> None:
    hist = extract_file_history(repo, ["a.c", "b.c"], asof="2025-01-10").set_index("file")
    assert hist.loc["a.c", "h_commit_count"] == 2
    assert hist.loc["b.c", "h_commit_count"] == 1

    lab = build_bugfix_labels(repo, ["a.c", "b.c"], asof="2025-01-10", horizon_days=30)
    got = dict(zip(lab["file"], lab["y_bugfix_next"], strict=True))
    assert got == {"a.c": 0, "b.c": 1}


def test_labels_report_truncated_horizon(repo: Path) -> None:
    lab = build_bugfix_labels(repo, ["a.c"], asof="2025-01-10", horizon_days=30)
    # Latest commit is 30 minutes into the window's first day.
    assert lab.attrs["effective_horizon_days"] == pytest.approx(1 / 48)


def test_history_and_labels_from_repo_subdirectory(git_repo) -> None:
    repo, commit = git_repo
    commit("lib/x.c", "add x", "2025-01-01T12:00:00+0000")
    commit("lib/x.c", "grow x", "2025-01-05T12:00:00+0000")
    commit("lib/x.c", "fix bug in x", "2025-01-20T12:00:00+0000")
    sub = repo / "lib"

    hist = extract_file_history(sub, ["x.c"], asof="2025-01-10").iloc[0]
    assert hist["h_commit_count"] == 2
    assert hist["h_loc_added"] == 2  # numstat paths matched despite the subdirectory

    lab = build_bugfix_labels(sub, ["x.c"], asof="2025-01-10", horizon_days=30)
    assert lab["y_bugfix_next"].tolist() == [1]


def test_history_follows_a_rename(git_repo) -> None:
    repo, commit = git_repo
    commit("old.c", "add", "2025-01-01T12:00:00+0000", content="a\nb\nc\nd\ne\n")
    env_date = "2025-01-02T12:00:00+0000"
    env = {"GIT_AUTHOR_DATE": env_date, "GIT_COMMITTER_DATE": env_date}
    subprocess.run(["git", "-C", str(repo), "mv", "old.c", "new.c"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "move"],
        check=True,
        env={**os.environ, **env},
    )
    commit("new.c", "grow", "2025-01-03T12:00:00+0000")

    hist = extract_file_history(repo, ["new.c"], asof="2025-01-10").iloc[0]
    assert hist["h_commit_count"] == 3
    assert hist["h_loc_added"] == 6  # 5 lines under the old name, 1 under the new
