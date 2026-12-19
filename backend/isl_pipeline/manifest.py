import json
from pathlib import Path
from typing import Any

from .schemas import ClinicalVocabularyManifest, DatasetManifest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = BACKEND_ROOT / "data" / "manifests" / "dataset_manifest.json"
DEFAULT_CLINICAL_VOCAB_PATH = (
    BACKEND_ROOT / "data" / "manifests" / "clinical_vocabulary_manifest.json"
)
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_dataset_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> DatasetManifest:
    """Loads and validates the local ISL dataset manifest."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return DatasetManifest.model_validate(raw)


def load_clinical_vocabulary_manifest(
    manifest_path: Path = DEFAULT_CLINICAL_VOCAB_PATH,
) -> ClinicalVocabularyManifest:
    """Loads and validates the isolated clinical evaluation vocabulary manifest."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ClinicalVocabularyManifest.model_validate(raw)


def inspect_local_dataset_availability(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Checks actual local disk directories for each manifest dataset without
    fabricating samples or modifying manifest entries when absent.
    """
    manifest = load_dataset_manifest(manifest_path)
    base_root = repo_root if repo_root is not None else BACKEND_ROOT.parent

    report: list[dict[str, Any]] = []
    for entry in manifest.datasets:
        target_dir = (base_root / entry.local_path).resolve()
        if not target_dir.exists() or not target_dir.is_dir():
            report.append(
                {
                    "dataset_id": entry.dataset_id,
                    "dataset_name": entry.dataset_name,
                    "local_path": str(target_dir),
                    "exists": False,
                    "video_file_count": 0,
                    "availability_status": "not_downloaded",
                }
            )
            continue

        video_count = sum(
            1
            for p in target_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        status = "available" if video_count > 0 else "not_downloaded"
        report.append(
            {
                "dataset_id": entry.dataset_id,
                "dataset_name": entry.dataset_name,
                "local_path": str(target_dir),
                "exists": True,
                "video_file_count": video_count,
                "availability_status": status,
            }
        )

    return report
