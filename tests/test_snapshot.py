from __future__ import annotations

import subprocess
from pathlib import Path

from tensile.snapshot import commit_at, export_c_sources


def test_export_matches_tree_at_asof(git_repo, tmp_path: Path) -> None:
    repo, commit = git_repo
    commit("src/a.c", "add a", "2025-01-01T12:00:00+0000", content="int a;\n")
    commit("README", "docs", "2025-01-02T12:00:00+0000")
    commit("src/a.c", "grow a", "2025-02-01T12:00:00+0000", content="int a;\nint b;\n")
    commit("src/later.h", "add later", "2025-02-01T12:00:00+0000")

    sha = commit_at(repo, "2025-01-15")
    assert sha is not None
    out = tmp_path / "snap"
    assert export_c_sources(repo, sha, out) == 1

    assert (out / "src" / "a.c").read_text() == "int a;\n"  # old content
    assert not (out / "src" / "later.h").exists()  # added after the as-of date
    assert not (out / "README").exists()  # only C sources
    # The target repo's working tree is untouched
    assert (repo / "src" / "a.c").read_text() == "int a;\nint b;\n"


def test_commit_at_before_first_commit_is_none(git_repo) -> None:
    repo, commit = git_repo
    commit("a.c", "add a", "2025-01-01T12:00:00+0000")
    assert commit_at(repo, "2024-12-31") is None


def test_export_from_repo_subdirectory(git_repo, tmp_path: Path) -> None:
    repo, commit = git_repo
    commit("lib/x.c", "add x", "2025-01-01T12:00:00+0000")
    commit("other/y.c", "add y", "2025-01-01T12:00:00+0000")
    sub = repo / "lib"
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    out = tmp_path / "snap"
    assert export_c_sources(sub, sha, out) == 1
    assert (out / "x.c").exists()  # paths are relative to the analyzed directory
