from __future__ import annotations

from tensile.history.gitlog import Change, Commit, RepoLog, end_of_day, parse_log

H, S = "\x01", "\x02"


def _rec(sha: str, ts: int, subject: str, body: str, author: str = "alice") -> str:
    return f"{H}{sha}{S}{ts}{S}{ts}{S}{author}{S}{subject}\0\n{body}"


def test_parse_log_plain_rename_and_binary() -> None:
    raw = _rec("s2", 200, "fix: rename", "1\t0\t\0x.c\0y.c\0" "-\t-\tlogo.png\0") + _rec(
        "s1", 100, "add x", "4\t0\tx.c\0"
    )
    c2, c1 = parse_log(raw)
    assert c2.sha == "s2" and c2.subject == "fix: rename"
    assert c2.changes == [Change("x.c", "y.c", 1, 0), Change("logo.png", "logo.png", None, None)]
    assert c1.changes == [Change("x.c", "x.c", 4, 0)]


def test_parse_log_commit_without_changes() -> None:
    (c,) = parse_log(_rec("s", 1, "empty", ""))
    assert c.changes == []


def _commit(sha: str, day: str, subject: str, *changes: Change) -> Commit:
    ts = int(end_of_day(day).timestamp()) - 3600  # 23:00 UTC that day
    return Commit(sha, ts, ts, "alice", subject, list(changes))


def test_follow_credits_earlier_names() -> None:
    log = RepoLog(
        [
            _commit("a", "2025-01-01", "add", Change("old.c", "old.c", 10, 0)),
            _commit("b", "2025-01-02", "move", Change("old.c", "new.c", 1, 1)),
            _commit("c", "2025-01-03", "edit", Change("new.c", "new.c", 2, 0)),
        ]
    )
    got = log.follow(["new.c"], "2025-01-03")["new.c"]
    assert [c.sha for c, _ in got] == ["c", "b", "a"]


def test_up_to_and_between_use_end_of_day_utc() -> None:
    log = RepoLog(
        [
            _commit("d1", "2025-01-10", "x"),  # 23:00 on the as-of day: history
            _commit("d2", "2025-01-11", "y"),
        ]
    )
    assert [c.sha for c in log.up_to("2025-01-10")] == ["d1"]
    assert [c.sha for c in log.between("2025-01-10", "2025-01-11")] == ["d2"]


def test_touched_by_bugfixes_matches_subject_and_window() -> None:
    log = RepoLog(
        [
            _commit("f1", "2025-01-05", "Fix crash in parser", Change("a.c", "a.c", 1, 1)),
            _commit("f2", "2025-01-05", "docs: typo", Change("b.c", "b.c", 1, 1)),
            _commit("f3", "2025-03-01", "fix leak", Change("c.c", "c.c", 1, 1)),  # after window
        ]
    )
    touched, n = log.touched_by_bugfixes("2025-01-01", "2025-01-31")
    assert touched == {"a.c"} and n == 1
