"""
Point-in-time source snapshots.

Graph and code features must describe the code as it was at the as-of date,
not as it is in today's checkout. This module exports the C sources of the
last commit at or before a date into a temporary directory, read straight
from git objects, without touching the target repo's working tree.
"""

from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path, PurePosixPath

C_SUFFIXES = {".c", ".h"}


def _git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout


def commit_at(repo_root: Path, asof: str) -> str | None:
    """SHA of the last commit on HEAD at or before the end of `asof` (UTC), or None."""
    out = _git(repo_root, ["rev-list", "-1", f"--before={asof} 23:59:59 +0000", "HEAD"]).strip()
    return out or None


def _safe_member_path(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        return None
    return p


def export_c_sources(repo_root: Path, sha: str, dest: Path) -> int:
    """
    Write the .c/.h files of commit `sha` into `dest`, laid out relative to
    `repo_root` (which may be a subdirectory of the git repo). Returns the number
    of files written.
    """
    # Run from a subdirectory, `git archive <commit>` already limits itself to
    # that subdirectory and writes paths relative to it.
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["git", "-C", str(repo_root), "archive", "--format=tar", sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    written = 0
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                rel = _safe_member_path(member.name)
                if rel is None or rel.suffix not in C_SUFFIXES:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                out = dest.joinpath(*rel.parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(src.read())
                written += 1
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(stderr.strip() or "git archive failed")
    return written
