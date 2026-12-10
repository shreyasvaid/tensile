from __future__ import annotations

import json
from pathlib import Path

from tensile.cli import _cache_mismatch

PARAMS = {
    "repo": "/r",
    "asof": "2025-01-01",
    "horizon_days": 180,
    "half_life_days": 30.0,
    "pipeline_version": 2,
}


def test_empty_cache_is_not_a_mismatch(tmp_path: Path) -> None:
    assert _cache_mismatch(tmp_path / "cache" / "run_meta.json", PARAMS) is None


def test_artifacts_without_run_record_are_not_reused(tmp_path: Path) -> None:
    (tmp_path / "graph.json").write_text("{}")
    assert _cache_mismatch(tmp_path / "run_meta.json", PARAMS) is not None


def test_matching_run_record_is_reused(tmp_path: Path) -> None:
    meta = tmp_path / "run_meta.json"
    meta.write_text(json.dumps(PARAMS))
    assert _cache_mismatch(meta, PARAMS) is None


def test_changed_setting_is_reported(tmp_path: Path) -> None:
    meta = tmp_path / "run_meta.json"
    meta.write_text(json.dumps({**PARAMS, "horizon_days": 90}))
    reason = _cache_mismatch(meta, PARAMS)
    assert reason is not None and "horizon_days" in reason


def test_old_run_record_without_new_keys_is_stale(tmp_path: Path) -> None:
    meta = tmp_path / "run_meta.json"
    meta.write_text(json.dumps({"repo": "/r", "asof": "2025-01-01", "horizon_days": 180}))
    assert _cache_mismatch(meta, PARAMS) is not None


def test_corrupt_run_record_is_stale(tmp_path: Path) -> None:
    meta = tmp_path / "run_meta.json"
    meta.write_text("{not json")
    assert _cache_mismatch(meta, PARAMS) is not None
