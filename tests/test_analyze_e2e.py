"""End-to-end `tensile analyze` on a small repo with dated commits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from tensile.cli import _resolve_train_asof, app

runner = CliRunner()

# Train snapshot 2025-01-01 (labels to 2025-03-02), test snapshot 2025-03-02.
ASOF = "2025-03-02"
HORIZON = "60"


@pytest.fixture
def project(git_repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo, commit = git_repo
    commit("util.h", "add util", "2024-12-01T12:00:00+0000")
    for f in ["a.c", "b.c", "c.c", "d.c"]:
        commit(f, f"add {f}", "2024-12-01T12:00:00+0000", content='#include "util.h"\nint x;\n')
    # Training window (2025-01-01, 2025-03-02]
    commit("a.c", "fix crash in a", "2025-01-15T12:00:00+0000")
    commit("b.c", "refactor b", "2025-01-20T12:00:00+0000")
    commit("c.c", "fix leak in c", "2025-02-10T12:00:00+0000")
    commit("late.c", "add late", "2025-02-20T12:00:00+0000")
    # Test window (2025-03-02, 2025-05-01]
    commit("a.c", "fix overflow in a", "2025-03-15T12:00:00+0000")
    commit("future.c", "add future", "2025-03-20T12:00:00+0000")
    commit("b.c", "grow b", "2025-04-01T12:00:00+0000", content="char *p = malloc(4);\n")
    commit("NOTES", "notes", "2025-05-05T12:00:00+0000")  # history covers the full window

    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return repo


def _labels(path: Path) -> dict[str, int]:
    df = pd.read_csv(path)
    return dict(zip(df["file"], df["y_bugfix_next"], strict=True))


def test_analyze_trains_on_past_and_evaluates_held_out(project: Path) -> None:
    res = runner.invoke(app, ["analyze", str(project), "--asof", ASOF, "--horizon-days", HORIZON])
    assert res.exit_code == 0, res.output
    assert "Warning" not in res.output

    cache = Path("data/cache")
    train_nodes = {n["id"] for n in json.loads((cache / "train/graph.json").read_text())["nodes"]}
    test_nodes = {n["id"] for n in json.loads((cache / "test/graph.json").read_text())["nodes"]}
    assert "late.c" not in train_nodes and "late.c" in test_nodes
    assert "future.c" not in test_nodes  # added after the test as-of date

    # Code features come from the tree at the as-of date, not today's checkout
    code = pd.read_csv(cache / "test/code_stats.csv").set_index("file")
    assert code.loc["b.c", "c_malloc_calls_per_loc"] == 0

    assert _labels(cache / "train/labels.csv") == {
        "a.c": 1,
        "b.c": 0,
        "c.c": 1,
        "d.c": 0,
        "util.h": 0,
    }
    assert _labels(cache / "test/labels.csv") == {
        "a.c": 1,
        "b.c": 0,
        "c.c": 0,
        "d.c": 0,
        "late.c": 0,
        "util.h": 0,
    }

    ev = json.loads((cache / "eval.json").read_text())
    assert ev["evaluated_on"] == "test"
    assert ev["train_snapshot"]["asof"] == "2025-01-01"
    assert ev["test_snapshot"]["asof"] == ASOF
    assert ev["n_files"] == len(test_nodes)
    assert "held out" in (cache / "report.md").read_text()

    again = runner.invoke(app, ["analyze", str(project), "--asof", ASOF, "--horizon-days", HORIZON])
    assert again.exit_code == 0, again.output
    assert "Using cached train snapshot" in again.output


def test_analyze_reports_unvalidated_ranking_when_no_future(project: Path) -> None:
    res = runner.invoke(
        app, ["analyze", str(project), "--asof", "2025-05-06", "--horizon-days", "90"]
    )
    assert res.exit_code == 0, res.output
    assert "ranking only, not a validated result" in res.output


def test_resolve_train_asof_default_and_leak_guard() -> None:
    import typer

    assert _resolve_train_asof("2025-07-01", 180, "") == "2025-01-02"
    assert _resolve_train_asof("2025-07-01", 180, "2024-12-01") == "2024-12-01"
    with pytest.raises(typer.BadParameter):
        _resolve_train_asof("2025-07-01", 180, "2025-03-01")  # labels would overlap the test period
    with pytest.raises(typer.BadParameter):
        _resolve_train_asof("2025-07-01", 180, "2025-07-01")


def test_export_json_shape(project: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["analyze", str(project), "--asof", ASOF, "--horizon-days", HORIZON])
    assert res.exit_code == 0, res.output
    out = tmp_path / "site.json"
    res = runner.invoke(app, ["export-json", "--out", str(out), "--repo-name", "Demo"])
    assert res.exit_code == 0, res.output

    d = json.loads(out.read_text())
    assert d["repo"] == "Demo"
    assert d["asof"] == ASOF and d["train_asof"] == "2025-01-01" and d["horizon"] == 60
    assert {"model", "baselines", "positive_rate"} <= d["eval"].keys()
    by_id = {n["id"]: n for n in d["nodes"]}
    assert by_id["a.c"]["bug"] == 1
    assert set(by_id["a.c"]) == {"id", "risk", "bug", "loc", "commits", "why"}
    assert ["a.c", "util.h"] in d["edges"]


def test_default_model_pools_snapshots_and_skips_graph_and_code(project: Path) -> None:
    import joblib

    args = ["analyze", str(project), "--asof", ASOF, "--horizon-days", HORIZON]
    res = runner.invoke(app, [*args, "--pool-step-days", "20"])
    assert res.exit_code == 0, res.output
    cache = Path("data/cache")
    # Pooled snapshots 20 and 40 days before the first training date.
    assert json.loads((cache / "train2/snapshot.json").read_text())["asof"] == "2024-12-12"
    assert (cache / "train3").exists() is False  # 2024-11-22 predates the repo
    assert "Skipping pooled training snapshot 2024-11-22" in res.output
    bundle = joblib.load(cache / "model.joblib")
    assert bundle["name"] == "logreg_log@3:-g_,c_"
    assert bundle["feature_cols"] and all(c.startswith("h_") for c in bundle["feature_cols"])


def test_model_option_rejects_unknown_learner(project: Path) -> None:
    args = ["analyze", str(project), "--asof", ASOF, "--model", "svm"]
    res = runner.invoke(app, args)
    assert res.exit_code != 0
    assert "Unknown model" in res.output


def test_export_json_works_for_every_learner(project: Path, tmp_path: Path) -> None:
    for model in ["hgb", "logreg_log@3:-g_,c_"]:
        args = ["analyze", str(project), "--asof", ASOF, "--horizon-days", HORIZON]
        res = runner.invoke(app, [*args, "--model", model, "--pool-step-days", "20"])
        assert res.exit_code == 0, res.output
        out = tmp_path / "site.json"
        res = runner.invoke(app, ["export-json", "--out", str(out), "--repo-name", "Demo"])
        assert res.exit_code == 0, res.output
        d = json.loads(out.read_text())
        assert d["model"] == model
        assert all(isinstance(n["why"], list) for n in d["nodes"])
