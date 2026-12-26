"""Path and output layout helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """The folders one run reads and writes under a project root."""

    project_root: Path
    run_id: str
    data_root: Path
    outputs_root: Path
    run_root: Path
    index_dir: Path
    birdnet_dir: Path
    queue_dir: Path
    clips_dir: Path
    spectrograms_dir: Path
    manifests_dir: Path
    review_labels_dir: Path
    review_adjudication_dir: Path

    @classmethod
    def from_project_root(cls, project_root: Path, run_id: str) -> "RunLayout":
        """Build the layout of a run without creating its folders."""
        data_root = project_root / "data"
        outputs_root = data_root / "_outputs"
        run_root = outputs_root / "runs" / run_id
        return cls(
            project_root=project_root,
            run_id=run_id,
            data_root=data_root,
            outputs_root=outputs_root,
            run_root=run_root,
            index_dir=run_root / "index",
            birdnet_dir=run_root / "birdnet",
            queue_dir=run_root / "queue",
            clips_dir=run_root / "clips",
            spectrograms_dir=run_root / "spectrograms",
            manifests_dir=run_root / "manifests",
            review_labels_dir=outputs_root / "review" / "labels",
            review_adjudication_dir=outputs_root / "review" / "adjudication",
        )

    def ensure_dirs(self) -> None:
        """Create the run's output folders and the shared review folders."""
        dirs = [
            self.index_dir,
            self.birdnet_dir,
            self.queue_dir,
            self.clips_dir,
            self.spectrograms_dir,
            self.manifests_dir,
            self.review_labels_dir,
            self.review_adjudication_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)


def models_root(project_root: Path) -> Path:
    """Root directory for model artifacts. Project-wide, not run-scoped."""
    return project_root / "data" / "_outputs" / "models"


def inference_root(project_root: Path) -> Path:
    """Root directory for inference outputs. Project-wide, not run-scoped."""
    return project_root / "data" / "_outputs" / "inference"


def model_dir(project_root: Path, model_id: str) -> Path:
    """Return the folder of one trained model."""
    return models_root(project_root) / model_id


def inference_dir(project_root: Path, inference_id: str) -> Path:
    """Return the folder of one inference run."""
    return inference_root(project_root) / inference_id


def find_aru_dirs(project_root: Path) -> list[Path]:
    """Return the sorted data/ARU_* folders, none where data/ is missing."""
    data_root = project_root / "data"
    if not data_root.exists():
        return []
    return sorted(
        [
            d
            for d in data_root.iterdir()
            if d.is_dir() and d.name.startswith("ARU_")
        ]
    )


def validate_project_layout(project_root: Path) -> list[Path]:
    """Return the data/ARU_* folders, or raise ValueError where none exist."""
    aru_dirs = find_aru_dirs(project_root)
    if not aru_dirs:
        raise ValueError(
            "Expected one or more data/ARU_* folders under project "
            f"root: {project_root}"
        )
    return aru_dirs
