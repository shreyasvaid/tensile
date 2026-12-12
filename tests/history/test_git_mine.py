from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tensile.history.git_mine import GitHistoryConfig, extract_file_history
from tensile.history.gitlog import Change, Commit, RepoLog

JAN1 = 1735689600  # 2025-01-01 00:00 UTC
DAY = 86400


def _c(sha: str, ts: int, author: str, *changes: Change) -> Commit:
    return Commit(sha, ts, ts, author, "msg", list(changes))


def test_file_without_history(tmp_path: Path) -> None:
    df = extract_file_history(tmp_path, ["a.c"], asof="2025-01-01", repo_log=RepoLog([]))
    assert isinstance(df, pd.DataFrame)
    row = df.iloc[0].to_dict()
    assert row["file"] == "a.c"
    assert row["h_commit_count"] == 0
    assert row["h_author_count"] == 0
    assert row["h_loc_churn"] == 0
    assert row["h_days_since_last_change"] is None
    assert row["h_file_age_days"] is None
    assert row["h_recent_churn"] == 0.0
    assert row["h_recent_commits"] == 0.0


def test_counts_churn_authors_and_ages(tmp_path: Path) -> None:
    log = RepoLog(
        [
            _c("1", JAN1, "alice", Change("a.c", "a.c", 3, 1)),
            _c("2", JAN1 + DAY, "bob", Change("a.c", "a.c", 2, 2)),
            _c("3", JAN1 + DAY, "bob", Change("b.c", "b.c", 9, 9)),  # other file
        ]
    )
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-01-10", repo_log=log).iloc[0]
    assert row["h_commit_count"] == 2
    assert row["h_author_count"] == 2
    assert row["h_loc_added"] == 5
    assert row["h_loc_deleted"] == 3
    assert row["h_loc_churn"] == 8
    assert row["h_days_since_last_change"] == 8
    assert row["h_file_age_days"] == 9


def test_churn_under_an_earlier_name_counts(tmp_path: Path) -> None:
    log = RepoLog(
        [
            _c("1", JAN1, "alice", Change("old.c", "old.c", 10, 0)),
            _c("2", JAN1 + DAY, "alice", Change("old.c", "new.c", 1, 1)),
        ]
    )
    row = extract_file_history(tmp_path, ["new.c"], asof="2025-01-10", repo_log=log).iloc[0]
    assert row["h_commit_count"] == 2
    assert row["h_loc_churn"] == 12


def test_binary_changes_count_as_commits_not_churn(tmp_path: Path) -> None:
    log = RepoLog([_c("1", JAN1, "alice", Change("a.c", "a.c", None, None))])
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-01-10", repo_log=log).iloc[0]
    assert row["h_commit_count"] == 1
    assert row["h_loc_churn"] == 0


def test_honors_half_life(tmp_path: Path) -> None:
    log = RepoLog([_c("1", JAN1, "alice", Change("a.c", "a.c", 4, 0))])

    def recent(half_life: float) -> float:
        cfg = GitHistoryConfig(half_life_days=half_life)
        df = extract_file_history(tmp_path, ["a.c"], asof="2025-01-11", cfg=cfg, repo_log=log)
        return df.iloc[0]["h_recent_commits"]

    # 10 days old: one half-life of 10 days halves the weight
    assert recent(10.0) == pytest.approx(0.5)
    assert recent(5.0) == pytest.approx(0.25)


def test_ignores_commits_after_asof(tmp_path: Path) -> None:
    log = RepoLog(
        [
            _c(
                "1", JAN1 + 9 * DAY + 23 * 3600, "alice", Change("a.c", "a.c", 1, 0)
            ),  # Jan 10 23:00
            _c("2", JAN1 + 10 * DAY + 60, "alice", Change("a.c", "a.c", 1, 0)),  # Jan 11 00:01
        ]
    )
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-01-10", repo_log=log).iloc[0]
    assert row["h_commit_count"] == 1


def _cs(sha: str, ts: int, author: str, subject: str, *paths: str) -> Commit:
    return Commit(sha, ts, ts, author, subject, [Change(p, p, 1, 0) for p in paths])


def test_bugfix_ownership_and_recent_counts(tmp_path: Path) -> None:
    asof_ts = JAN1 + 200 * DAY
    log = RepoLog(
        [
            _cs("1", JAN1, "alice", "add parser", "a.c"),
            _cs("2", JAN1 + 150 * DAY, "alice", "fix crash in parser", "a.c"),
            _cs("3", asof_ts - 10 * DAY, "bob", "fix leak", "a.c"),
            _cs("4", asof_ts - 5 * DAY, "alice", "refactor", "a.c"),
        ]
    )
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-07-20", repo_log=log).iloc[0]
    assert row["h_bugfix_commits"] == 2
    assert row["h_bugfix_ratio"] == pytest.approx(0.5)
    assert row["h_commits_recent"] == 3  # commits 2, 3 and 4 are within 90 days
    assert row["h_top_author_share"] == pytest.approx(0.75)
    assert row["h_recent_bugfixes"] > 0


def test_minor_authors_are_below_five_percent(tmp_path: Path) -> None:
    commits = [_cs(str(i), JAN1 + i * 3600, "alice", "edit", "a.c") for i in range(20)]
    commits.append(_cs("x", JAN1 + DAY, "bob", "edit", "a.c"))  # 1 of 21 commits: < 5%
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-02-01", repo_log=RepoLog(commits))
    assert row.iloc[0]["h_minor_authors"] == 1


def test_cochange_partners_skip_old_and_huge_commits(tmp_path: Path) -> None:
    huge = [f"gen{i}.c" for i in range(60)]
    log = RepoLog(
        [
            _cs("1", JAN1 - 400 * DAY, "a", "old", "a.c", "old_partner.c"),  # > 365 days
            _cs("2", JAN1, "a", "edit", "a.c", "b.c", "c.h"),
            _cs("3", JAN1 + DAY, "a", "reformat", "a.c", *huge),  # too many files
        ]
    )
    row = extract_file_history(tmp_path, ["a.c"], asof="2025-01-10", repo_log=log).iloc[0]
    assert row["h_cochange_partners"] == 2
