from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tensile.history import git_mine


def test_run_git_success(monkeypatch: pytest.MonkeyPatch) -> None:
    class P:
        returncode = 0
        stdout = "ok\n"
        stderr = ""

    monkeypatch.setattr(git_mine.subprocess, "run", lambda *a, **k: P())
    assert git_mine._run_git(Path("."), ["status"]) == "ok\n"


def test_run_git_failure_uses_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    class P:
        returncode = 1
        stdout = ""
        stderr = "fatal: nope\n"

    monkeypatch.setattr(git_mine.subprocess, "run", lambda *a, **k: P())
    with pytest.raises(RuntimeError) as e:
        git_mine._run_git(Path("."), ["status"])
    assert "fatal: nope" in str(e.value)


def test_extract_file_history_empty_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(git_mine, "_run_git", lambda *a, **k: "")
    df = git_mine.extract_file_history(tmp_path, ["a.c"], asof="2025-01-01")

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, df.shape[1])
    row = df.iloc[0].to_dict()

    assert row["file"] == "a.c"
    assert row["h_commit_count"] == 0
    assert row["h_author_count"] == 0
    assert row["h_loc_added"] == 0
    assert row["h_loc_deleted"] == 0
    assert row["h_loc_churn"] == 0
    assert row["h_days_since_last_change"] is None
    assert row["h_file_age_days"] is None
    assert row["h_recent_churn"] == 0.0
    assert row["h_recent_commits"] == 0.0


def test_extract_file_history_with_commits_and_numstat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_out = "alice|1735689600\nbob|1735776000\n"  # 2025-01-01, 2025-01-02 UTC
    numstat_out = "\n".join(
        [
            "1735689600",
            "3\t1\ta.c",
            "1735776000",
            "2\t2\ta.c",
            "",
        ]
    )

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        if args[:2] == ["log", "--follow"] and "--format=%an|%at" in args:
            return log_out
        if args[:2] == ["log", "--follow"] and "--numstat" in args:
            return numstat_out
        return ""

    monkeypatch.setattr(git_mine, "_run_git", fake_run_git)

    df = git_mine.extract_file_history(tmp_path, ["a.c"], asof="2025-01-10")
    row = df.iloc[0].to_dict()

    assert row["h_commit_count"] == 2
    assert row["h_author_count"] == 2
    assert row["h_loc_added"] == 5
    assert row["h_loc_deleted"] == 3
    assert row["h_loc_churn"] == 8
    assert row["h_days_since_last_change"] == 8
    assert row["h_file_age_days"] == 9
    assert row["h_recent_commits"] > 0.0
    assert row["h_recent_churn"] > 0.0


def test_extract_file_history_honors_half_life(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_out = "alice|1735689600\n"  # 2025-01-01 UTC
    numstat_out = "1735689600\n4\t0\ta.c\n"

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        return numstat_out if "--numstat" in args else log_out

    monkeypatch.setattr(git_mine, "_run_git", fake_run_git)

    def recent(half_life: float) -> float:
        cfg = git_mine.GitHistoryConfig(half_life_days=half_life)
        df = git_mine.extract_file_history(tmp_path, ["a.c"], asof="2025-01-11", cfg=cfg)
        return df.iloc[0]["h_recent_commits"]

    # 10 days old: one half-life of 10 days halves the weight
    assert recent(10.0) == pytest.approx(0.5)
    assert recent(5.0) == pytest.approx(0.25)


def test_extract_file_history_cutoff_is_end_of_asof_day_utc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[list[str]] = []

    def fake_run_git(repo_root: Path, args: list[str]) -> str:
        seen.append(args)
        return ""

    monkeypatch.setattr(git_mine, "_run_git", fake_run_git)
    git_mine.extract_file_history(tmp_path, ["a.c"], asof="2025-01-10")
    assert "--until=2025-01-10 23:59:59 +0000" in seen[0]
