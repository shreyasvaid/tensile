from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TRAIN = "train"
TEST = "test"


@dataclass(frozen=True)
class SnapshotPaths:
    """Artifacts for one as-of date: features describe the code at that date."""

    dir: Path

    @property
    def graph_json(self) -> Path:
        return self.dir / "graph.json"

    @property
    def metrics_csv(self) -> Path:
        return self.dir / "metrics.csv"

    @property
    def history_csv(self) -> Path:
        return self.dir / "history.csv"

    @property
    def code_stats_csv(self) -> Path:
        return self.dir / "code_stats.csv"

    @property
    def dataset_csv(self) -> Path:
        return self.dir / "dataset.csv"

    @property
    def labels_csv(self) -> Path:
        return self.dir / "labels.csv"

    @property
    def dataset_labeled_csv(self) -> Path:
        return self.dir / "dataset_labeled.csv"

    @property
    def meta_json(self) -> Path:
        return self.dir / "snapshot.json"


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path

    @property
    def cache_dir(self) -> Path:
        return self.root / "data" / "cache"

    def snapshot(self, name: str) -> SnapshotPaths:
        return SnapshotPaths(self.cache_dir / name)

    @property
    def model_path(self) -> Path:
        return self.cache_dir / "model.joblib"

    @property
    def eval_json(self) -> Path:
        return self.cache_dir / "eval.json"

    @property
    def report_md(self) -> Path:
        return self.cache_dir / "report.md"

    @property
    def run_meta_json(self) -> Path:
        return self.cache_dir / "run_meta.json"


def artifact_paths(project_root: Path) -> ArtifactPaths:
    return ArtifactPaths(root=project_root.resolve())
