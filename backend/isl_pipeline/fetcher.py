import hashlib
import http.client
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import pyarrow.parquet as pq

from .manifest import BACKEND_ROOT

ZENODO_RECORD_ID = "4010759"
ZENODO_RECORD_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
HF_INCLUDE_PARQUET_BASE = (
    "https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/main/data"
)
HF_SPLIT_FILES = {
    "train": "train-00000-of-00001.parquet",
    "val": "val-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}

DEFAULT_INCLUDE50_RAW_DIR = BACKEND_ROOT / "data" / "raw" / "include_50"
DEFAULT_INCLUDE50_ARCHIVES_DIR = DEFAULT_INCLUDE50_RAW_DIR / "_archives"
DEFAULT_INCLUDE50_METADATA_DIR = BACKEND_ROOT / "data" / "manifests" / "include_50"
USER_AGENT = "MED-04-DatasetFetcher/1.0"


@dataclass
class IncludeMetadataRecord:
    split: str
    parent_label: str
    label: str
    video_path: str
    include_50: bool


@dataclass
class ZenodoFileMetadata:
    key: str
    size: int
    checksum: str | None
    download_url: str


@dataclass
class Include50ArchivePlanItem:
    key: str
    size: int
    checksum: str | None
    download_url: str
    matched_include50_count: int
    total_archive_files: int
    matched_video_paths: list[str]


@dataclass
class DownloadReceipt:
    key: str
    archive_path: str
    bytes_downloaded: int
    expected_size: int
    sha256: str
    md5: str | None
    zenodo_checksum: str | None
    verified: bool
    downloaded_at_epoch: int


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_huggingface_include_metadata(
    cache_dir: Path | None = None,
    include_50_only: bool = True,
) -> list[IncludeMetadataRecord]:
    """
    Fetches official AI4Bharat INCLUDE split Parquet files from Hugging Face,
    caches raw Parquet metadata locally if cache_dir is provided, and optionally
    filters rows using include_50 == true.
    """
    records: list[IncludeMetadataRecord] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for split_name, filename in HF_SPLIT_FILES.items():
        url = f"{HF_INCLUDE_PARQUET_BASE}/{filename}"
        raw_bytes = _http_get_bytes(url, timeout=30)

        if cache_dir is not None:
            (cache_dir / filename).write_bytes(raw_bytes)

        table = pq.read_table(io.BytesIO(raw_bytes))
        for row in table.to_pylist():
            is_50 = bool(row.get("include_50") is True)
            if include_50_only and not is_50:
                continue
            video_path = str(row.get("video_path", "")).replace("\\", "/").lstrip("./")
            label = str(row.get("label", "")).strip()
            parent_label = str(row.get("parent_label", "")).strip()
            if not video_path or not label:
                continue
            records.append(
                IncludeMetadataRecord(
                    split=split_name,
                    parent_label=parent_label,
                    label=label,
                    video_path=video_path,
                    include_50=is_50,
                )
            )

    return records


def filter_include50_records(rows: list[dict[str, Any]]) -> list[IncludeMetadataRecord]:
    """Filters raw metadata rows strictly by include_50 == True."""
    filtered: list[IncludeMetadataRecord] = []
    for row in rows:
        if row.get("include_50") is not True:
            continue
        video_path = str(row.get("video_path", "")).replace("\\", "/").lstrip("./")
        label = str(row.get("label", "")).strip()
        parent_label = str(row.get("parent_label", "")).strip()
        split_name = str(row.get("split", "")).strip()
        if not video_path or not label or not split_name:
            continue
        filtered.append(
            IncludeMetadataRecord(
                split=split_name,
                parent_label=parent_label,
                label=label,
                video_path=video_path,
                include_50=True,
            )
        )
    return filtered


def fetch_zenodo_record_metadata(
    record_api_url: str = ZENODO_RECORD_API_URL,
) -> list[ZenodoFileMetadata]:
    """Fetches file metadata and download URLs from Zenodo's public record API."""
    payload = json.loads(_http_get_bytes(record_api_url, timeout=30).decode("utf-8"))
    files = payload.get("files", [])
    result: list[ZenodoFileMetadata] = []
    for item in files:
        key = str(item.get("key", ""))
        download_url = str(item.get("links", {}).get("self", ""))
        if not key or not download_url:
            continue
        result.append(
            ZenodoFileMetadata(
                key=key,
                size=int(item.get("size", 0)),
                checksum=item.get("checksum"),
                download_url=download_url,
            )
        )
    return sorted(result, key=lambda x: x.key)


class RemoteRangeFile:
    """Seekable read-only file wrapper using HTTP 206 Range requests for ZIP TOC reading."""

    def __init__(self, url: str, size: int, timeout: int = 30) -> None:
        self.url = url
        self.size = size
        self.timeout = timeout
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            chunk = resp.read()
        self.pos += len(chunk)
        return chunk


def identify_required_include50_archives(
    include50_records: list[IncludeMetadataRecord],
    zenodo_files: list[ZenodoFileMetadata],
) -> tuple[list[Include50ArchivePlanItem], list[ZenodoFileMetadata]]:
    """
    Inspects remote Zenodo ZIP Central Directories via HTTP Range requests to
    identify only the archives containing include_50 == true video paths.
    """
    target_paths = {rec.video_path for rec in include50_records}
    required: list[Include50ArchivePlanItem] = []
    skipped: list[ZenodoFileMetadata] = []

    for zfile in zenodo_files:
        if not zfile.key.lower().endswith(".zip"):
            continue
        rf = RemoteRangeFile(zfile.download_url, zfile.size)
        with zipfile.ZipFile(rf) as zf:
            names = [
                n.replace("\\", "/").lstrip("./")
                for n in zf.namelist()
                if not n.endswith("/")
            ]
        hits = sorted(n for n in names if n in target_paths)
        if hits:
            required.append(
                Include50ArchivePlanItem(
                    key=zfile.key,
                    size=zfile.size,
                    checksum=zfile.checksum,
                    download_url=zfile.download_url,
                    matched_include50_count=len(hits),
                    total_archive_files=len(names),
                    matched_video_paths=hits,
                )
            )
        else:
            skipped.append(zfile)

    return required, skipped


def compute_file_digests(file_path: Path, chunk_size: int = 1024 * 1024) -> tuple[str, str]:
    """Computes (sha256_hex, md5_hex) for a file on disk."""
    sha256_h = hashlib.sha256()
    md5_h = hashlib.md5()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256_h.update(chunk)
            md5_h.update(chunk)
    return sha256_h.hexdigest(), md5_h.hexdigest()


def verify_file_integrity(
    file_path: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    zenodo_checksum: str | None = None,
) -> tuple[str, str]:
    """
    Verifies file size, optional SHA-256 checksum, and optional Zenodo checksum
    ('md5:...' or 'sha256:...'). Returns (sha256_hex, md5_hex).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Downloaded file not found: {file_path}")

    actual_size = file_path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise ValueError(
            f"Size mismatch for {file_path.name}: expected {expected_size} bytes, got {actual_size}."
        )

    sha256_hex, md5_hex = compute_file_digests(file_path)

    if expected_sha256 and sha256_hex.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected_sha256}, got {sha256_hex}."
        )

    if zenodo_checksum and ":" in zenodo_checksum:
        algo, expected_digest = zenodo_checksum.split(":", 1)
        algo_lower = algo.strip().lower()
        expected_clean = expected_digest.strip().lower()
        if algo_lower == "sha256" and sha256_hex.lower() != expected_clean:
            raise ValueError(
                f"Zenodo SHA-256 mismatch for {file_path.name}: expected {expected_clean}, got {sha256_hex}."
            )
        if algo_lower == "md5" and md5_hex.lower() != expected_clean:
            raise ValueError(
                f"Zenodo MD5 mismatch for {file_path.name}: expected {expected_clean}, got {md5_hex}."
            )

    return sha256_hex, md5_hex


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    zenodo_checksum: str | None = None,
    max_retries: int = 3,
    retry_delay_seconds: float = 2.0,
    chunk_size: int = 1024 * 1024,
    progress_callback: Callable[[int, int | None], None] | None = None,
    timeout: int = 60,
) -> DownloadReceipt:
    """
    Downloads a file with HTTP Range resume (.part file), exponential-backoff
    retries, progress callbacks, size validation, and SHA-256 / MD5 verification.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    # If final archive already exists and passes verification, reuse it cleanly.
    if dest_path.exists():
        try:
            sha256_hex, md5_hex = verify_file_integrity(
                dest_path,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                zenodo_checksum=zenodo_checksum,
            )
            return DownloadReceipt(
                key=dest_path.name,
                archive_path=str(dest_path),
                bytes_downloaded=dest_path.stat().st_size,
                expected_size=expected_size or dest_path.stat().st_size,
                sha256=sha256_hex,
                md5=md5_hex,
                zenodo_checksum=zenodo_checksum,
                verified=True,
                downloaded_at_epoch=int(time.time()),
            )
        except ValueError:
            dest_path.unlink(missing_ok=True)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            if expected_size is not None and existing_bytes > expected_size:
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            headers = {"User-Agent": USER_AGENT}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                if existing_bytes > 0 and status_code == 206:
                    mode = "ab"
                    downloaded = existing_bytes
                else:
                    mode = "wb"
                    downloaded = 0

                content_len = resp.headers.get("Content-Length")
                total_bytes = expected_size
                if total_bytes is None and content_len is not None:
                    total_bytes = downloaded + int(content_len)

                if progress_callback is not None:
                    progress_callback(downloaded, total_bytes)

                with part_path.open(mode) as out_f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback is not None:
                            progress_callback(downloaded, total_bytes)

            sha256_hex, md5_hex = verify_file_integrity(
                part_path,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                zenodo_checksum=zenodo_checksum,
            )
            part_path.replace(dest_path)
            return DownloadReceipt(
                key=dest_path.name,
                archive_path=str(dest_path),
                bytes_downloaded=dest_path.stat().st_size,
                expected_size=expected_size or dest_path.stat().st_size,
                sha256=sha256_hex,
                md5=md5_hex,
                zenodo_checksum=zenodo_checksum,
                verified=True,
                downloaded_at_epoch=int(time.time()),
            )
        except ValueError as integrity_err:
            part_path.unlink(missing_ok=True)
            raise integrity_err
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.IncompleteRead,
            TimeoutError,
            OSError,
        ) as net_err:
            last_error = net_err
            if attempt < max_retries:
                time.sleep(retry_delay_seconds * attempt)

    raise RuntimeError(
        f"Download failed after {max_retries} attempts for {url}: {last_error}"
    )


def safe_extract_include50_archive(
    zip_path: Path,
    dest_dir: Path,
    allowed_relative_paths: set[str] | None = None,
) -> list[Path]:
    """
    Safely extracts archive members into dest_dir while blocking zip-slip path
    traversal, absolute paths, and symlink entries. When allowed_relative_paths is
    provided, extracts only matching INCLUDE-50 video files.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            # Reject symlinks encoded in external_attr (POSIX S_IFLNK = 0o120000)
            is_symlink = ((info.external_attr >> 16) & 0o170000) == 0o120000
            if is_symlink:
                raise ValueError(f"Refusing symlink archive entry: {info.filename}")

            normalized_rel = info.filename.replace("\\", "/")
            while normalized_rel.startswith("./"):
                normalized_rel = normalized_rel[2:]

            if (
                not normalized_rel
                or normalized_rel.startswith("/")
                or ":" in normalized_rel
                or ".." in PurePosixPath(normalized_rel).parts
            ):
                raise ValueError(
                    f"Path traversal blocked for archive entry: {info.filename}"
                )

            target_path = (dest_root / normalized_rel).resolve()
            if not target_path.is_relative_to(dest_root):
                raise ValueError(
                    f"Path traversal blocked for archive entry: {info.filename}"
                )

            if allowed_relative_paths is not None and normalized_rel not in allowed_relative_paths:
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 512)
                    if not buf:
                        break
                    dst.write(buf)
            extracted.append(target_path)

    return extracted


def generate_include50_annotations(
    include50_records: list[IncludeMetadataRecord],
    raw_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """
    Generates annotations.json exclusively from verified video files present on
    disk under raw_dir, preserving original labels, video paths, and splits.
    Never fabricates missing video files or annotations.
    """
    raw_root = raw_dir.resolve()
    annotations: list[dict[str, Any]] = []
    missing_paths: list[str] = []

    for idx, rec in enumerate(include50_records, start=1):
        candidate = (raw_root / rec.video_path).resolve()
        if not candidate.is_relative_to(raw_root) or not candidate.is_file():
            missing_paths.append(rec.video_path)
            continue

        annotations.append(
            {
                "sample_id": f"include50_{rec.split}_{idx:04d}",
                "dataset_name": "include_50",
                "parent_label": rec.parent_label,
                "label": rec.label,
                "split": rec.split,
                "include_50": True,
                "relative_video_path": rec.video_path,
                "video_path": str(candidate),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")

    return {
        "annotations_path": str(output_path),
        "present_annotations": len(annotations),
        "missing_video_files": len(set(missing_paths)),
        "sample_missing_paths": sorted(set(missing_paths))[:10],
    }


def inspect_include50_download_status(
    raw_dir: Path = DEFAULT_INCLUDE50_RAW_DIR,
    archives_dir: Path = DEFAULT_INCLUDE50_ARCHIVES_DIR,
    metadata_dir: Path = DEFAULT_INCLUDE50_METADATA_DIR,
) -> dict[str, Any]:
    """
    Inspects local INCLUDE-50 metadata cache, partial/completed archives, SHA-256
    receipts, extracted videos, and annotations.json completeness.
    """
    plan_path = metadata_dir / "include50_fetch_plan.json"
    receipts_path = metadata_dir / "download_receipts.json"
    annotations_path = raw_dir / "annotations.json"

    plan_data: dict[str, Any] | None = (
        json.loads(plan_path.read_text(encoding="utf-8"))
        if plan_path.exists()
        else None
    )
    receipts_data: dict[str, Any] = (
        json.loads(receipts_path.read_text(encoding="utf-8"))
        if receipts_path.exists()
        else {}
    )

    expected_videos = set()
    split_expected: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    if plan_data:
        for item in plan_data.get("include50_records", []):
            expected_videos.add(item["video_path"])
            s = item.get("split", "")
            if s in split_expected:
                split_expected[s] += 1

    extracted_videos = set()
    if raw_dir.exists():
        for vp in expected_videos:
            if (raw_dir / vp).is_file():
                extracted_videos.add(vp)

    part_files = (
        sorted(p.name for p in archives_dir.glob("*.part"))
        if archives_dir.exists()
        else []
    )
    completed_zips = (
        sorted(p.name for p in archives_dir.glob("*.zip"))
        if archives_dir.exists()
        else []
    )

    annotations_count = 0
    if annotations_path.is_file():
        annotations_count = len(json.loads(annotations_path.read_text(encoding="utf-8")))

    required_archive_count = (
        len(plan_data.get("required_archives", [])) if plan_data else 0
    )

    if not plan_data:
        completeness_status = "metadata_not_fetched"
    elif len(expected_videos) > 0 and len(extracted_videos) == len(expected_videos):
        completeness_status = "complete"
    elif len(extracted_videos) > 0 or len(completed_zips) > 0 or len(part_files) > 0:
        completeness_status = "partial"
    else:
        completeness_status = "not_downloaded"

    return {
        "completeness_status": completeness_status,
        "raw_dir": str(raw_dir),
        "archives_dir": str(archives_dir),
        "plan_cached": plan_path.exists(),
        "required_archive_count": required_archive_count,
        "completed_archives_count": len(completed_zips),
        "partial_downloads": part_files,
        "verified_receipts_count": len(receipts_data),
        "expected_unique_include50_videos": len(expected_videos),
        "extracted_unique_include50_videos": len(extracted_videos),
        "missing_unique_include50_videos": len(expected_videos - extracted_videos),
        "expected_split_rows": split_expected,
        "annotations_json_exists": annotations_path.is_file(),
        "annotations_json_entries": annotations_count,
    }


def save_include50_fetch_plan(
    include50_records: list[IncludeMetadataRecord],
    required_archives: list[Include50ArchivePlanItem],
    skipped_archives: list[ZenodoFileMetadata],
    metadata_dir: Path = DEFAULT_INCLUDE50_METADATA_DIR,
) -> Path:
    """Saves the Hugging Face + Zenodo INCLUDE-50 plan locally for offline inspection."""
    metadata_dir.mkdir(parents=True, exist_ok=True)
    plan_path = metadata_dir / "include50_fetch_plan.json"
    required_bytes = sum(a.size for a in required_archives)
    skipped_bytes = sum(a.size for a in skipped_archives)

    payload = {
        "dataset_id": "include_50",
        "zenodo_record_id": ZENODO_RECORD_ID,
        "required_archive_count": len(required_archives),
        "required_total_bytes": required_bytes,
        "skipped_archive_count": len(skipped_archives),
        "skipped_total_bytes": skipped_bytes,
        "total_include50_split_rows": len(include50_records),
        "unique_include50_video_paths": len({r.video_path for r in include50_records}),
        "required_archives": [asdict(a) for a in required_archives],
        "skipped_archives": [asdict(s) for s in skipped_archives],
        "include50_records": [asdict(r) for r in include50_records],
    }
    plan_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return plan_path
