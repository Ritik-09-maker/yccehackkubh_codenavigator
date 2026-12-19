from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from app.landmark_extractor import MediaPipeHolisticSession
from app.schemas import LandmarkCounts, LandmarkPayload, LandmarkPoint
from isl_pipeline.manifest import (
    inspect_local_dataset_availability,
    load_clinical_vocabulary_manifest,
    load_dataset_manifest,
)
from isl_pipeline.normalizer import (
    LEFT_HAND_LANDMARK_COUNT,
    POSE_FEATURE_DIM,
    POSE_LANDMARK_COUNT,
    TOTAL_FEATURE_DIM,
    normalize_landmark_sequence,
    pad_and_mask_batch,
)
from isl_pipeline.schemas import (
    ClinicalVocabularyManifest,
    ExtractedLandmarkSequence,
    ProcessedSequenceIndexEntry,
    TemporalFrameRecord,
    VideoSequenceAnnotation,
)
from isl_pipeline.splits import create_signer_independent_splits
from isl_pipeline.video_preprocessor import (
    extract_sequence_from_video,
    preprocess_annotations,
)


def _make_pose(ls_x: float = 0.6, rs_x: float = 0.4, y: float = 0.5) -> list[LandmarkPoint]:
    pts = [
        LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.9)
        for _ in range(POSE_LANDMARK_COUNT)
    ]
    pts[11] = LandmarkPoint(x=ls_x, y=y, z=0.0, visibility=0.95)
    pts[12] = LandmarkPoint(x=rs_x, y=y, z=0.0, visibility=0.95)
    return pts


def _make_hand(x: float, y: float) -> list[LandmarkPoint]:
    return [
        LandmarkPoint(x=x + i * 0.001, y=y + i * 0.001, z=-0.02)
        for i in range(LEFT_HAND_LANDMARK_COUNT)
    ]


def test_manifests_are_valid_and_honest() -> None:
    manifest = load_dataset_manifest()
    assert manifest.storage_policy.local_only is True
    assert manifest.storage_policy.upload_to_supabase is False

    ids = {d.dataset_id for d in manifest.datasets}
    assert ids == {"include", "include_50", "isl_csltr"}
    for ds in manifest.datasets:
        assert ds.availability_status == "not_downloaded"
        assert ds.license.dataset == "CC BY 4.0"
        assert ds.signer_ids == []
        assert ds.vocabulary.terms == []

    availability = inspect_local_dataset_availability()
    assert len(availability) == 3
    assert all(item["availability_status"] == "not_downloaded" for item in availability)

    clinical = load_clinical_vocabulary_manifest()
    assert clinical.clinical_eval_isolation is True
    assert clinical.allow_in_training_split is False


def test_annotation_validation_rejects_invalid_labels_signers_and_bounds() -> None:
    with pytest.raises(ValidationError):
        VideoSequenceAnnotation(
            sample_id="s1",
            dataset_name="include_50",
            video_path="clip.mp4",
            signer_id="signer_01",
            label="   ",
        )

    with pytest.raises(ValidationError):
        VideoSequenceAnnotation(
            sample_id="s1",
            dataset_name="include_50",
            video_path="clip.mp4",
            signer_id="",
            label="HELLO",
        )

    with pytest.raises(ValidationError):
        VideoSequenceAnnotation(
            sample_id="s1",
            dataset_name="isl_csltr",
            video_path="clip.mp4",
            signer_id="signer_01",
            label="DOCTOR",
            start_ms=500,
            end_ms=200,
        )


def test_normalization_handles_missing_landmarks_and_preserves_motion() -> None:
    # Frame 0: pose + left_hand only (right_hand and face missing)
    # Frame 1: left_hand moves +0.10 in x (with shoulder width 0.20 -> +0.50 normalized shift)
    # Frame 2: all landmarks missing
    seq = ExtractedLandmarkSequence(
        sample_id="seq_norm_1",
        dataset_name="include_50",
        signer_id="signer_01",
        label="WATER",
        fps=25.0,
        total_frames=3,
        valid_frames=3,
        timestamps_ms=[0, 40, 80],
        frames=[
            TemporalFrameRecord(
                frame_index=0,
                timestamp_ms=0,
                processing_status="landmarks_detected",
                landmarks=LandmarkPayload(
                    pose=_make_pose(ls_x=0.6, rs_x=0.4, y=0.5),
                    face=[],
                    left_hand=_make_hand(0.7, 0.5),
                    right_hand=[],
                    counts=LandmarkCounts(pose=33, left_hand=21),
                ),
            ),
            TemporalFrameRecord(
                frame_index=1,
                timestamp_ms=40,
                processing_status="landmarks_detected",
                landmarks=LandmarkPayload(
                    pose=_make_pose(ls_x=0.6, rs_x=0.4, y=0.5),
                    face=[],
                    left_hand=_make_hand(0.8, 0.5),
                    right_hand=[],
                    counts=LandmarkCounts(pose=33, left_hand=21),
                ),
            ),
            TemporalFrameRecord(
                frame_index=2,
                timestamp_ms=80,
                processing_status="no_landmarks_detected",
                landmarks=LandmarkPayload(),
            ),
        ],
    )

    norm = normalize_landmark_sequence(seq)
    assert norm.features.shape == (3, TOTAL_FEATURE_DIM)
    assert norm.features.dtype == np.float32
    assert not np.isnan(norm.features).any()
    assert not np.isinf(norm.features).any()

    # Check anatomy mask accuracy: [pose, left_hand, right_hand, face]
    assert norm.anatomy_mask.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [False, False, False, False],
    ]
    assert np.isclose(norm.reference_scale, 0.20, atol=1e-4)

    # Left hand wrist x moved +0.10 in image space -> +0.50 in shoulder-scaled space
    lh_wrist_x_idx = POSE_FEATURE_DIM
    dx = norm.features[1, lh_wrist_x_idx] - norm.features[0, lh_wrist_x_idx]
    assert np.isclose(dx, 0.50, atol=1e-4)

    # Frame 2 (missing all landmarks) must remain zeroed with False anatomy mask
    assert np.all(norm.features[2] == 0.0)


def test_variable_length_padding_and_masking() -> None:
    s1 = np.ones((2, TOTAL_FEATURE_DIM), dtype=np.float32)
    s2 = np.ones((5, TOTAL_FEATURE_DIM), dtype=np.float32) * 2.0
    s3 = np.ones((9, TOTAL_FEATURE_DIM), dtype=np.float32) * 3.0

    m1 = np.ones((2, 4), dtype=np.bool_)
    m2 = np.ones((5, 4), dtype=np.bool_)
    m3 = np.ones((9, 4), dtype=np.bool_)

    batch = pad_and_mask_batch([s1, s2, s3], anatomy_masks=[m1, m2, m3])
    assert batch.features.shape == (3, 9, TOTAL_FEATURE_DIM)
    assert batch.sequence_mask.shape == (3, 9)
    assert batch.anatomy_mask is not None
    assert batch.anatomy_mask.shape == (3, 9, 4)
    assert batch.lengths.tolist() == [2, 5, 9]

    assert batch.sequence_mask[0, :2].all()
    assert not batch.sequence_mask[0, 2:].any()
    assert np.all(batch.features[0, 2:] == 0.0)
    assert batch.sequence_mask[2].all()


def test_video_preprocessor_extracts_and_handles_corrupted_files(
    tmp_path: Path,
) -> None:
    # 1. Corrupted non-video file must fail cleanly without crashing process.
    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"not-a-valid-mp4-stream")

    extractor = MediaPipeHolisticSession()
    try:
        with pytest.raises(ValueError):
            extract_sequence_from_video(
                VideoSequenceAnnotation(
                    sample_id="corrupt_1",
                    dataset_name="include_50",
                    video_path=str(corrupt_path),
                    signer_id="s1",
                    label="HELLO",
                ),
                extractor,
            )

        # 2. Valid short OpenCV video runs through MediaPipeHolisticSession cleanly.
        valid_video = tmp_path / "blank_clip.avi"
        writer = cv2.VideoWriter(
            str(valid_video),
            cv2.VideoWriter_fourcc(*"MJPG"),
            20.0,
            (320, 240),
        )
        assert writer.isOpened()
        for _ in range(4):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()

        output_dir = tmp_path / "processed"
        entries = preprocess_annotations(
            [
                VideoSequenceAnnotation(
                    sample_id="clip_001",
                    dataset_name="include_50",
                    video_path=str(valid_video),
                    signer_id="signer_a",
                    label="WATER",
                    gloss_tokens=["WATER"],
                )
            ],
            output_dir=output_dir,
            extractor=extractor,
        )

        assert len(entries) == 1
        assert entries[0].valid_frames == 4
        assert entries[0].sequence_length == 4
        assert entries[0].feature_dim == TOTAL_FEATURE_DIM
        assert Path(entries[0].npz_path).exists()
        assert (output_dir / "sequence_index.json").exists()

        saved = np.load(entries[0].npz_path)
        assert saved["features"].shape == (4, TOTAL_FEATURE_DIM)
        assert saved["anatomy_mask"].shape == (4, 4)
        assert saved["timestamps_ms"].shape == (4,)
    finally:
        extractor.close()


def test_video_preprocessor_tolerates_isolated_corrupted_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_video = tmp_path / "partial_corrupt.avi"
    writer = cv2.VideoWriter(
        str(valid_video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        20.0,
        (160, 120),
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    calls = {"n": 0}
    extractor = MediaPipeHolisticSession(enable_hands_fallback=False)
    orig_process = extractor.process_bgr_frame

    def flaky_process(bgr_frame: np.ndarray, started=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("Simulated corrupted frame")
        return orig_process(bgr_frame, started=started)

    monkeypatch.setattr(extractor, "process_bgr_frame", flaky_process)
    try:
        seq = extract_sequence_from_video(
            VideoSequenceAnnotation(
                sample_id="partial_1",
                dataset_name="isl_csltr",
                video_path=str(valid_video),
                signer_id="signer_b",
                label="HELP",
            ),
            extractor,
        )
        assert seq.valid_frames == 3
        assert seq.corrupted_frames == 1
    finally:
        extractor.close()


def test_signer_independent_splits_and_clinical_isolation() -> None:
    samples: list[ProcessedSequenceIndexEntry] = []
    for signer_idx in range(1, 6):
        for word in ["HELLO", "WATER"]:
            samples.append(
                ProcessedSequenceIndexEntry(
                    sample_id=f"gen_{signer_idx}_{word}",
                    dataset_name="include_50",
                    signer_id=f"signer_{signer_idx}",
                    label=word,
                    gloss_tokens=[word],
                    clinical_domain=False,
                    npz_path=f"t/{signer_idx}_{word}.npz",
                    sequence_length=10,
                    feature_dim=TOTAL_FEATURE_DIM,
                    valid_frames=10,
                    corrupted_frames=0,
                )
            )

    # Add clinical samples (by clinical_domain flag and reserved vocabulary match)
    samples.append(
        ProcessedSequenceIndexEntry(
            sample_id="clin_1",
            dataset_name="isl_csltr",
            signer_id="signer_6",
            label="FEVER",
            gloss_tokens=["FEVER"],
            clinical_domain=True,
            npz_path="t/clin_1.npz",
            sequence_length=12,
            feature_dim=TOTAL_FEATURE_DIM,
            valid_frames=12,
            corrupted_frames=0,
        )
    )
    samples.append(
        ProcessedSequenceIndexEntry(
            sample_id="clin_2",
            dataset_name="isl_csltr",
            signer_id="signer_2",
            label="CHEST PAIN",
            gloss_tokens=["CHEST", "PAIN"],
            clinical_domain=False,
            npz_path="t/clin_2.npz",
            sequence_length=15,
            feature_dim=TOTAL_FEATURE_DIM,
            valid_frames=15,
            corrupted_frames=0,
        )
    )

    clinical_vocab = ClinicalVocabularyManifest(
        schema_version="1.0.0",
        purpose="test",
        clinical_eval_isolation=True,
        allow_in_training_split=False,
        status="active",
        reserved_labels=["CHEST PAIN"],
        reserved_glosses=["PAIN"],
    )

    split_a = create_signer_independent_splits(samples, clinical_vocab=clinical_vocab, seed=42)
    split_b = create_signer_independent_splits(samples, clinical_vocab=clinical_vocab, seed=42)

    # Deterministic reproducibility
    assert [s.sample_id for s in split_a.train] == [s.sample_id for s in split_b.train]
    assert [s.sample_id for s in split_a.validation] == [s.sample_id for s in split_b.validation]
    assert [s.sample_id for s in split_a.test] == [s.sample_id for s in split_b.test]

    # Zero signer leakage across train, validation, test
    train_signers = set(split_a.signer_groups["train"])
    val_signers = set(split_a.signer_groups["validation"])
    test_signers = set(split_a.signer_groups["test"])
    assert train_signers and val_signers and test_signers
    assert not (train_signers & val_signers)
    assert not (train_signers & test_signers)
    assert not (val_signers & test_signers)

    # Clinical samples strictly isolated in clinical_eval and excluded from train
    clinical_ids = {s.sample_id for s in split_a.clinical_eval}
    assert clinical_ids == {"clin_1", "clin_2"}
    assert "clin_1" not in {s.sample_id for s in split_a.train}
    assert "clin_2" not in {s.sample_id for s in split_a.train}
    # Shared signer_2 is kept out of train when possible
    assert "signer_2" not in train_signers


def test_splits_reject_invalid_labels_and_missing_signers() -> None:
    bad_label = ProcessedSequenceIndexEntry(
        sample_id="bad_1",
        dataset_name="include_50",
        signer_id="signer_1",
        label="  ",
        npz_path="t/bad.npz",
        sequence_length=5,
        feature_dim=TOTAL_FEATURE_DIM,
        valid_frames=5,
        corrupted_frames=0,
    )
    with pytest.raises(ValueError, match="empty label"):
        create_signer_independent_splits([bad_label])

    missing_signer = ProcessedSequenceIndexEntry(
        sample_id="bad_2",
        dataset_name="include_50",
        signer_id="",
        label="WATER",
        npz_path="t/bad2.npz",
        sequence_length=5,
        feature_dim=TOTAL_FEATURE_DIM,
        valid_frames=5,
        corrupted_frames=0,
    )
    with pytest.raises(ValueError, match="empty signer_id"):
        create_signer_independent_splits([missing_signer])
