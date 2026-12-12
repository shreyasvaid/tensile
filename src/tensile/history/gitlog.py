"""
Read a repo's whole git history once, then answer per-date questions from memory.

Running `git log --follow` per file costs two git processes per file per
snapshot, which takes minutes on a few hundred files and does not scale to
larger repos or to many snapshots. Instead, one `git log --numstat -M` over the
whole history is parsed into commits, and renames are followed by walking that
list from newest to oldest.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_BUGFIX_RE = re.compile(
    r"(?i)\b(fix|bug|crash|segfault|overflow|leak|regression|uaf|use-after-free|null)\b"
)

_HEADER = "\x01"
_SEP = "\x02"
_FORMAT = f"--format={_HEADER}%H{_SEP}%ct{_SEP}%at{_SEP}%an{_SEP}%s"


@dataclass(frozen=True)
class Change:
    old_path: str  # equals new_path unless the commit renamed the file
    new_path: str
    added: int | None  # None for binary files
    deleted: int | None


@dataclass
class Commit:
    sha: str
    committed: int  # committer time, unix seconds; decides which side of a date it falls on
    authored: int  # author time, unix seconds; used for ages and recency
    author: str
    subject: str
    changes: list[Change] = field(default_factory=list)


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git command failed")
    return proc.stdout


def end_of_day(day: str) -> datetime:
    """The last second of `day` (YYYY-MM-DD) in UTC."""
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return d + timedelta(hours=23, minutes=59, seconds=59)


def _int_or_none(s: str) -> int | None:
    return int(s) if s.isdigit() else None


def parse_log(raw: str) -> list[Commit]:
    """
    Parse `git log -z --numstat -M` output in the `_FORMAT` layout. Each record
    is a header ending in NUL, then numstat entries, each NUL-terminated:
    `added\\tdeleted\\tpath` or, for a rename, `added\\tdeleted\\t` NUL old NUL new.
    """
    commits: list[Commit] = []
    for record in raw.split(_HEADER):
        if not record:
            continue
        header, _, body = record.partition("\0")
        parts = header.split(_SEP, 4)
        if len(parts) != 5:
            continue
        sha, ct, at, author, subject = parts
        c = Commit(sha, int(ct), int(at), author, subject)
        tokens = body.lstrip("\n").split("\0")
        i = 0
        while i < len(tokens):
            tok = tokens[i].lstrip("\n")
            i += 1
            fields = tok.split("\t", 2)
            if len(fields) != 3:
                continue
            a, d, path = fields
            if path:
                old = new = path
            else:  # rename: the two paths follow as separate tokens
                if i + 1 >= len(tokens):
                    break
                old, new = tokens[i], tokens[i + 1]
                i += 2
            c.changes.append(Change(old, new, _int_or_none(a), _int_or_none(d)))
        commits.append(c)
    return commits


class RepoLog:
    """All non-merge commits reachable from HEAD, newest first."""

    def __init__(self, commits: list[Commit]):
        self.commits = sorted(commits, key=lambda c: c.committed, reverse=True)

    @classmethod
    def load(cls, repo_root: Path, until: str | None = None) -> RepoLog:
        """
        Read history from `repo_root` (which may be a subdirectory of the repo;
        paths are then relative to it). `until` (YYYY-MM-DD) skips later commits.
        """
        args = ["log", "-z", "--no-merges", "-M", "--numstat", "--relative", _FORMAT]
        if until:
            args.append(f"--until={until} 23:59:59 +0000")
        return cls(parse_log(_run_git(repo_root.resolve(), [*args, "HEAD", "--"])))

    def up_to(self, asof: str) -> Iterator[Commit]:
        """Commits committed by the end of day `asof` (UTC), newest first."""
        cutoff = end_of_day(asof).timestamp()
        for c in self.commits:
            if c.committed <= cutoff:
                yield c

    def between(self, start: str, end: str) -> Iterator[Commit]:
        """Commits committed after the end of day `start` and by the end of day `end`."""
        lo, hi = end_of_day(start).timestamp(), end_of_day(end).timestamp()
        for c in self.commits:
            if lo < c.committed <= hi:
                yield c

    def touched_by_bugfixes(
        self, start: str, end: str, bugfix_regex: re.Pattern = DEFAULT_BUGFIX_RE
    ) -> tuple[set[str], int]:
        """Paths changed by bug-fix commits in (start, end], and how many such commits."""
        touched: set[str] = set()
        n = 0
        for c in self.between(start, end):
            if bugfix_regex.search(c.subject or ""):
                n += 1
                touched.update(ch.new_path for ch in c.changes)
        return touched, n

    def touched(self, start: str, end: str) -> set[str]:
        """Paths changed by any commit in (start, end]."""
        return {ch.new_path for c in self.between(start, end) for ch in c.changes}

    def follow(self, files: Iterable[str], asof: str) -> dict[str, list[tuple[Commit, Change]]]:
        """
        For each file as named at `asof`, its commits up to `asof`, newest first,
        following renames backwards the way `git log --follow` does.
        """
        alias: dict[str, str] = {f: f for f in files}  # path at that time -> file at asof
        out: dict[str, list[tuple[Commit, Change]]] = {f: [] for f in alias}
        for c in self.up_to(asof):
            seen: set[str] = set()
            for ch in c.changes:
                target = alias.get(ch.new_path)
                if target is None or target in seen:
                    continue
                seen.add(target)
                out[target].append((c, ch))
                if ch.old_path != ch.new_path:
                    del alias[ch.new_path]
                    alias[ch.old_path] = target
        return out
