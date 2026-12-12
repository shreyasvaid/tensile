"""`tensile backtest` on a small repo with bug fixes spread over a year."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tensile.backtest import Spec, parse_spec, precision_at_k, train_dates, window_dates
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


def test_parse_spec() -> None:
    assert parse_spec("recent_churn") == Spec("recent_churn", None)
    s = parse_spec("hgb@3:-g_,c_")
    assert (s.learner, s.pool, s.drop_prefixes) == ("hgb", 3, ("g_", "c_"))
    assert s.baseline_of == "hgb@3:+h_recent_churn,c_loc"
    assert parse_spec("logreg:+h_recent_churn,c_loc").keep == ("h_recent_churn", "c_loc")
    assert parse_spec("logreg").columns(["g_a", "h_b"]) == ["g_a", "h_b"]
    assert parse_spec("logreg:-g_").columns(["g_a", "h_b"]) == ["h_b"]
    for bad in ["svm", "hgb@0", "hgb:g_"]:
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_pooled_training_labels_end_by_the_test_date() -> None:
    assert train_dates("2025-06-30", 180, 90, 3) == ["2025-01-01", "2024-10-03", "2024-07-05"]


def test_backtest_writes_windows_and_comparisons(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["backtest", str(repo), "--start", "2024-07-01", "--end", "2024-12-31"]
    args += ["--step-days", "60", "--horizon-days", "60", "--n-boot", "50", "--name", "toy"]
    args += ["--scorer", "logreg", "--scorer", "hgb@2", "--select-until", "2024-08-30"]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output

    out = json.loads((tmp_path / "data/backtest/toy/backtest.json").read_text())
    assert [w["test_asof"] for w in out["windows"]] == ["2024-07-01", "2024-08-30", "2024-10-29"]
    assert [w["split"] for w in out["windows"]] == ["select", "select", "confirm"]
    # 2024-12-28 is skipped: its label window runs past the end of history.
    assert "Skipping 2024-12-28" in res.output
    for w in out["windows"]:
        assert w["n_positive"] == 3
        assert w["n_changed"] >= w["n_positive"]  # every fixed file changed
        assert "auc_given_change" in w["scores"]["hgb@2"]
    # Default comparisons are added even when not listed as scorers.
    assert set(out["scorers"]) == {
        "logreg",
        "hgb@2",
        "recent_churn",
        "logreg:+h_recent_churn,c_loc",
    }
    c = out["comparisons"]["all"]["hgb@2"]["recent_churn"]["roc_auc"]
    assert c["ci95"][0] <= c["mean_diff"] <= c["ci95"][1]
    assert "hgb@2:+h_recent_churn,c_loc" not in out["comparisons"]["all"]["hgb@2"]  # not scored
    assert (tmp_path / "data/backtest/toy/backtest.md").exists()

    # A second run reuses every snapshot.
    res2 = runner.invoke(app, args)
    assert res2.exit_code == 0, res2.output
    assert "Reading git history" not in res2.output
