import argparse
import json
from pathlib import Path

from .fetcher import (
    DEFAULT_INCLUDE50_ARCHIVES_DIR,
    DEFAULT_INCLUDE50_METADATA_DIR,
    DEFAULT_INCLUDE50_RAW_DIR,
    download_file_resumable,
    fetch_huggingface_include_metadata,
    fetch_zenodo_record_metadata,
    generate_include50_annotations,
    identify_required_include50_archives,
    inspect_include50_download_status,
    safe_extract_include50_archive,
    save_include50_fetch_plan,
)
from .manifest import (
    DEFAULT_CLINICAL_VOCAB_PATH,
    DEFAULT_MANIFEST_PATH,
    inspect_local_dataset_availability,
    load_clinical_vocabulary_manifest,
)
from .schemas import ProcessedSequenceIndexEntry, VideoSequenceAnnotation
from .splits import create_signer_independent_splits
from .video_preprocessor import preprocess_annotations


def _print_progress(downloaded: int, total: int | None) -> None:
    if total and total > 0:
        pct = min(100.0, (downloaded / total) * 100.0)
        print(
            f"\r  Downloaded {downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MiB ({pct:.1f}%)",
            end="",
            flush=True,
        )
    else:
        print(
            f"\r  Downloaded {downloaded / (1024**2):.1f} MiB",
            end="",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MED-04 Phase 1 ISL Dataset & Preprocessing CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = subparsers.add_parser(
        "inspect-manifest",
        help="Inspect local dataset availability against dataset_manifest.json",
    )
    inspect_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)

    plan_cmd = subparsers.add_parser(
        "plan-include50",
        help="Fetch Hugging Face + Zenodo metadata and plan required INCLUDE-50 archives (no video downloads)",
    )
    plan_cmd.add_argument(
        "--metadata-dir", type=Path, default=DEFAULT_INCLUDE50_METADATA_DIR
    )

    fetch_cmd = subparsers.add_parser(
        "fetch-include50",
        help="Download, verify, safely extract, and index required INCLUDE-50 archives",
    )
    fetch_cmd.add_argument(
        "--confirm",
        action="store_true",
        help="Required confirmation flag before downloading multi-gigabyte Zenodo archives",
    )
    fetch_cmd.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_INCLUDE50_RAW_DIR
    )
    fetch_cmd.add_argument(
        "--archives-dir", type=Path, default=DEFAULT_INCLUDE50_ARCHIVES_DIR
    )
    fetch_cmd.add_argument(
        "--metadata-dir", type=Path, default=DEFAULT_INCLUDE50_METADATA_DIR
    )
    fetch_cmd.add_argument(
        "--max-archives",
        type=int,
        default=None,
        help="Optional limit on number of archives to fetch in this batch",
    )

    status_cmd = subparsers.add_parser(
        "inspect-downloads",
        help="Inspect INCLUDE-50 download receipts, extracted videos, and annotations.json completeness",
    )
    status_cmd.add_argument("--raw-dir", type=Path, default=DEFAULT_INCLUDE50_RAW_DIR)
    status_cmd.add_argument(
        "--archives-dir", type=Path, default=DEFAULT_INCLUDE50_ARCHIVES_DIR
    )
    status_cmd.add_argument(
        "--metadata-dir", type=Path, default=DEFAULT_INCLUDE50_METADATA_DIR
    )

    prep_cmd = subparsers.add_parser(
        "preprocess",
        help="Extract MediaPipe Holistic temporal landmarks from annotated videos",
    )
    prep_cmd.add_argument("--annotations", type=Path, required=True)
    prep_cmd.add_argument("--output-dir", type=Path, required=True)
    prep_cmd.add_argument("--target-fps", type=float, default=None)

    split_cmd = subparsers.add_parser(
        "build-splits",
        help="Generate signer-independent train/validation/test/clinical_eval splits",
    )
    split_cmd.add_argument("--index", type=Path, required=True)
    split_cmd.add_argument("--output", type=Path, required=True)
    split_cmd.add_argument(
        "--clinical-vocab", type=Path, default=DEFAULT_CLINICAL_VOCAB_PATH
    )
    split_cmd.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "inspect-manifest":
        report = inspect_local_dataset_availability(args.manifest)
        print(json.dumps(report, indent=2))
    elif args.command == "plan-include50":
        records = fetch_huggingface_include_metadata(
            cache_dir=args.metadata_dir, include_50_only=True
        )
        zfiles = fetch_zenodo_record_metadata()
        required, skipped = identify_required_include50_archives(records, zfiles)
        plan_path = save_include50_fetch_plan(
            records, required, skipped, metadata_dir=args.metadata_dir
        )
        req_gib = sum(a.size for a in required) / (1024**3)
        print(
            json.dumps(
                {
                    "plan_path": str(plan_path),
                    "required_archives_count": len(required),
                    "required_total_gib": round(req_gib, 3),
                    "skipped_archives_count": len(skipped),
                    "unique_include50_videos": len({r.video_path for r in records}),
                    "archives": [
                        {
                            "key": a.key,
                            "size_gib": round(a.size / (1024**3), 3),
                            "matched_include50_files": a.matched_include50_count,
                        }
                        for a in required
                    ],
                },
                indent=2,
            )
        )
    elif args.command == "fetch-include50":
        plan_path = args.metadata_dir / "include50_fetch_plan.json"
        if not plan_path.exists():
            records = fetch_huggingface_include_metadata(
                cache_dir=args.metadata_dir, include_50_only=True
            )
            zfiles = fetch_zenodo_record_metadata()
            required, skipped = identify_required_include50_archives(records, zfiles)
            save_include50_fetch_plan(
                records, required, skipped, metadata_dir=args.metadata_dir
            )
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        archives = plan_data["required_archives"]
        if args.max_archives is not None:
            archives = archives[: args.max_archives]
        total_gib = sum(int(a["size"]) for a in archives) / (1024**3)

        if not args.confirm:
            print(
                f"Confirmation required before downloading {len(archives)} archives "
                f"({total_gib:.3f} GiB). Re-run with --confirm to proceed."
            )
            return

        receipts_path = args.metadata_dir / "download_receipts.json"
        receipts = (
            json.loads(receipts_path.read_text(encoding="utf-8"))
            if receipts_path.exists()
            else {}
        )
        allowed_paths = {r["video_path"] for r in plan_data["include50_records"]}

        for arch in archives:
            key = arch["key"]
            print(f"Downloading {key} ({int(arch['size']) / (1024**3):.3f} GiB)...")
            receipt = download_file_resumable(
                url=arch["download_url"],
                dest_path=args.archives_dir / key,
                expected_size=int(arch["size"]),
                zenodo_checksum=arch.get("checksum"),
                progress_callback=_print_progress,
            )
            print()
            receipts[key] = {
                "sha256": receipt.sha256,
                "md5": receipt.md5,
                "bytes": receipt.bytes_downloaded,
                "verified": receipt.verified,
            }
            receipts_path.write_text(
                json.dumps(receipts, indent=2), encoding="utf-8"
            )
            safe_extract_include50_archive(
                Path(receipt.archive_path),
                args.raw_dir,
                allowed_relative_paths=allowed_paths,
            )

        from .fetcher import IncludeMetadataRecord

        rec_objs = [
            IncludeMetadataRecord(**r) for r in plan_data["include50_records"]
        ]
        summary = generate_include50_annotations(
            rec_objs, args.raw_dir, args.raw_dir / "annotations.json"
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "inspect-downloads":
        status = inspect_include50_download_status(
            raw_dir=args.raw_dir,
            archives_dir=args.archives_dir,
            metadata_dir=args.metadata_dir,
        )
        print(json.dumps(status, indent=2))
    elif args.command == "preprocess":
        raw_items = json.loads(args.annotations.read_text(encoding="utf-8"))
        annotations = [VideoSequenceAnnotation.model_validate(x) for x in raw_items]
        entries = preprocess_annotations(
            annotations, args.output_dir, target_fps=args.target_fps
        )
        print(f"Preprocessed {len(entries)} sequences into {args.output_dir}")
    elif args.command == "build-splits":
        raw_index = json.loads(args.index.read_text(encoding="utf-8"))
        samples = [ProcessedSequenceIndexEntry.model_validate(x) for x in raw_index]
        clinical_vocab = load_clinical_vocabulary_manifest(args.clinical_vocab)
        summary = create_signer_independent_splits(
            samples, clinical_vocab=clinical_vocab, seed=args.seed
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved signer-independent splits to {args.output}")


if __name__ == "__main__":
    main()
