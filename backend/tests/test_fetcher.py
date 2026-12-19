import hashlib
import http.server
import json
import threading
import zipfile
from pathlib import Path

import pytest

from isl_pipeline.fetcher import (
    IncludeMetadataRecord,
    download_file_resumable,
    filter_include50_records,
    generate_include50_annotations,
    inspect_include50_download_status,
    safe_extract_include50_archive,
    save_include50_fetch_plan,
)


def test_filter_include50_preserves_splits_and_excludes_non_50() -> None:
    rows = [
        {
            "split": "train",
            "parent_label": "Animals",
            "label": "4. Bird",
            "video_path": "Animals/4. Bird/MVI_1.MOV",
            "include_50": True,
        },
        {
            "split": "val",
            "parent_label": "Animals",
            "label": "9. Tiger",
            "video_path": "Animals/9. Tiger/MVI_2.MOV",
            "include_50": False,
        },
        {
            "split": "test",
            "parent_label": "Greetings",
            "label": "1. Hello",
            "video_path": "./Greetings/1. Hello/MVI_3.MP4",
            "include_50": True,
        },
    ]
    filtered = filter_include50_records(rows)
    assert len(filtered) == 2
    assert filtered[0].split == "train"
    assert filtered[0].label == "4. Bird"
    assert filtered[1].split == "test"
    assert filtered[1].video_path == "Greetings/1. Hello/MVI_3.MP4"


def test_resumable_download_and_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)

    payload = b"MED04_ARCHIVE_BYTES_" * 5000
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    expected_md5 = hashlib.md5(payload).hexdigest()
    request_headers_seen: list[str | None] = []

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            range_hdr = self.headers.get("Range")
            request_headers_seen.append(range_hdr)
            if range_hdr and range_hdr.startswith("bytes="):
                start = int(range_hdr.split("=", 1)[1].split("-", 1)[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header(
                    "Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}"
                )
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        dest = tmp_path / "sample.zip"
        part = tmp_path / "sample.zip.part"
        part.write_bytes(payload[:1024])  # Pre-seed partial download to test resume

        progress_events: list[tuple[int, int | None]] = []
        receipt = download_file_resumable(
            url=f"http://127.0.0.1:{port}/sample.zip",
            dest_path=dest,
            expected_size=len(payload),
            expected_sha256=expected_sha256,
            zenodo_checksum=f"md5:{expected_md5}",
            progress_callback=lambda d, t: progress_events.append((d, t)),
        )

        assert request_headers_seen[0] == "bytes=1024-"
        assert receipt.verified is True
        assert receipt.sha256 == expected_sha256
        assert dest.read_bytes() == payload
        assert not part.exists()
        assert progress_events[-1][0] == len(payload)

        # Wrong SHA-256 must fail verification cleanly.
        bad_dest = tmp_path / "bad.zip"
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            download_file_resumable(
                url=f"http://127.0.0.1:{port}/sample.zip",
                dest_path=bad_dest,
                expected_size=len(payload),
                expected_sha256="0" * 64,
            )
        assert not bad_dest.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_safe_extract_selective_and_blocks_zip_slip(tmp_path: Path) -> None:
    archive_path = tmp_path / "include_part.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("Animals/4. Bird/MVI_1.MOV", b"video-bytes-1")
        zf.writestr("Animals/9. Tiger/MVI_2.MOV", b"non-include50-video")

    dest_dir = tmp_path / "raw_include_50"
    extracted = safe_extract_include50_archive(
        archive_path,
        dest_dir,
        allowed_relative_paths={"Animals/4. Bird/MVI_1.MOV"},
    )
    assert len(extracted) == 1
    assert (dest_dir / "Animals/4. Bird/MVI_1.MOV").is_file()
    assert not (dest_dir / "Animals/9. Tiger/MVI_2.MOV").exists()

    # Zip-slip traversal must be blocked.
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.txt", b"escape")

    with pytest.raises(ValueError, match="Path traversal blocked"):
        safe_extract_include50_archive(evil_zip, dest_dir)


def test_annotations_and_download_status_never_fabricate_missing_files(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    archives_dir = raw_dir / "_archives"
    metadata_dir = tmp_path / "meta"

    assert (
        inspect_include50_download_status(raw_dir, archives_dir, metadata_dir)[
            "completeness_status"
        ]
        == "metadata_not_fetched"
    )

    records = [
        IncludeMetadataRecord(
            split="train",
            parent_label="Animals",
            label="4. Bird",
            video_path="Animals/4. Bird/MVI_1.MOV",
            include_50=True,
        ),
        IncludeMetadataRecord(
            split="test",
            parent_label="Home",
            label="34. Pen",
            video_path="Home/34. Pen/MVI_2.MP4",
            include_50=True,
        ),
    ]
    save_include50_fetch_plan(records, [], [], metadata_dir=metadata_dir)

    # Create only 1 of the 2 videos on disk
    present_file = raw_dir / "Animals/4. Bird/MVI_1.MOV"
    present_file.parent.mkdir(parents=True, exist_ok=True)
    present_file.write_bytes(b"real-video-placeholder-for-path-check")

    summary = generate_include50_annotations(
        records, raw_dir, raw_dir / "annotations.json"
    )
    assert summary["present_annotations"] == 1
    assert summary["missing_video_files"] == 1

    written = json.loads((raw_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(written) == 1
    assert written[0]["label"] == "4. Bird"
    assert written[0]["split"] == "train"

    status = inspect_include50_download_status(raw_dir, archives_dir, metadata_dir)
    assert status["completeness_status"] == "partial"
    assert status["extracted_unique_include50_videos"] == 1
    assert status["missing_unique_include50_videos"] == 1
    assert status["annotations_json_entries"] == 1
