"""Run history and labels against a real git repo with controlled commit dates."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tensile.history.git_mine import extract_file_history
from tensile.history.labels import build_bugfix_labels

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _commit(repo: Path, path: str, msg: str, when: str) -> None:
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a") as fh:
        fh.write(f"// {msg}\n")
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": when,
        "GIT_COMMITTER_DATE": when,
        "TZ": "America/Los_Angeles",  # make sure local time zone doesn't leak in
    }
    subprocess.run(["git", "-C", str(repo), "add", path], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "t@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(tmp_path), "config", "commit.gpgsign", "false"], check=True)
    _commit(tmp_path, "a.c", "init a", "2025-01-01T12:00:00+0000")
    _commit(tmp_path, "b.c", "init b", "2025-01-01T12:00:00+0000")
    # Late on the as-of day (UTC): belongs to history, must not become a label.
    _commit(tmp_path, "a.c", "fix crash in a", "2025-01-10T23:30:00+0000")
    # Next day: inside the label window.
    _commit(tmp_path, "b.c", "fix leak in b", "2025-01-11T00:30:00+0000")
    return tmp_path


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
