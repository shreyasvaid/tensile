"""`tensile backtest` on a small repo with bug fixes spread over a year."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tensile.backtest import precision_at_k, window_dates
from tensile.cli import app

runner = CliRunner()


def test_window_dates_are_inclusive() -> None:
    assert window_dates("2025-01-01", "2025-03-02", 30) == [
        "2025-01-01",
        "2025-01-31",
        "2025-03-02",
    ]


def test_precision_at_k_caps_k_at_file_count() -> None:
    y = np.array([1, 0, 1])
    assert precision_at_k(y, np.array([0.9, 0.5, 0.1]), 2) == 0.5
    assert precision_at_k(y, np.array([0.9, 0.5, 0.1]), 50) == pytest.approx(2 / 3)


@pytest.fixture
def repo(git_repo) -> Path:
    repo, commit = git_repo
    hot, cold = ["a.c", "b.c", "c.c"], ["d.c", "e.c", "f.c", "g.c", "h.c"]
    for f in hot + cold:
        commit(f, f"add {f}", "2024-01-05T12:00:00+0000")
    # The same files keep getting fixed, every month, so the windows have positives.
    for month in range(1, 13):
        for f in hot:
            commit(f, f"fix crash in {f}", f"2024-{month:02d}-15T12:00:00+0000")
        commit(cold[month % len(cold)], "tidy", f"2024-{month:02d}-20T12:00:00+0000")
    for f in hot[:2]:
        commit(f, "fix bug", "2025-01-15T12:00:00+0000")
    commit("NOTES", "notes", "2025-02-01T12:00:00+0000")
    return repo


def test_backtest_writes_windows_and_comparisons(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["backtest", str(repo), "--start", "2024-07-01", "--end", "2024-12-31"]
    args += ["--step-days", "60", "--horizon-days", "60", "--n-boot", "50", "--name", "toy"]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output

    out = json.loads((tmp_path / "data/backtest/toy/backtest.json").read_text())
    assert [w["test_asof"] for w in out["windows"]] == ["2024-07-01", "2024-08-30", "2024-10-29"]
    # 2024-12-28 is skipped: its label window runs past the end of history.
    assert "Skipping 2024-12-28" in res.output
    for w in out["windows"]:
        assert w["train_asof"] < w["test_asof"]
        assert w["n_positive"] == 3
    c = out["model_vs"]["recent_churn"]["roc_auc"]
    assert c["ci95"][0] <= c["mean_diff"] <= c["ci95"][1]
    assert (tmp_path / "data/backtest/toy/backtest.md").exists()

    # A second run reuses every snapshot.
    res2 = runner.invoke(app, args)
    assert res2.exit_code == 0, res2.output
    assert "Reading git history" not in res2.output
