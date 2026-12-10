from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

GitCommit = Callable[..., None]


@pytest.fixture
def git_repo(tmp_path: Path) -> tuple[Path, GitCommit]:
    """
    An empty git repo plus `commit(path, msg, when, content=None)`, which appends
    a line to (or writes `content` into) `path` and commits it at `when`
    (ISO 8601 with offset), for both author and committer date.
    """
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for k, v in [
        ("user.name", "t"),
        ("user.email", "t@example.com"),
        ("commit.gpgsign", "false"),
    ]:
        subprocess.run(["git", "-C", str(repo), "config", k, v], check=True)

    def commit(path: str, msg: str, when: str, content: str | None = None) -> None:
        f = repo / path
        f.parent.mkdir(parents=True, exist_ok=True)
        if content is None:
            with f.open("a") as fh:
                fh.write(f"// {msg}\n")
        else:
            f.write_text(content)
        env = {
            **os.environ,
            "GIT_AUTHOR_DATE": when,
            "GIT_COMMITTER_DATE": when,
            "TZ": "America/Los_Angeles",  # make sure local time zone doesn't leak in
        }
        subprocess.run(["git", "-C", str(repo), "add", path], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)

    return repo, commit
