from dataclasses import dataclass

import numpy as np

from app.schemas import LandmarkPoint
from .schemas import ExtractedLandmarkSequence

POSE_LANDMARK_COUNT = 33
LEFT_HAND_LANDMARK_COUNT = 21
RIGHT_HAND_LANDMARK_COUNT = 21
FACE_LANDMARK_COUNT = 468

POSE_FEATURE_DIM = POSE_LANDMARK_COUNT * 4  # x, y, z, visibility
LEFT_HAND_FEATURE_DIM = LEFT_HAND_LANDMARK_COUNT * 3  # x, y, z
RIGHT_HAND_FEATURE_DIM = RIGHT_HAND_LANDMARK_COUNT * 3  # x, y, z
FACE_FEATURE_DIM = FACE_LANDMARK_COUNT * 3  # x, y, z

TOTAL_FEATURE_DIM = (
    POSE_FEATURE_DIM
    + LEFT_HAND_FEATURE_DIM
    + RIGHT_HAND_FEATURE_DIM
    + FACE_FEATURE_DIM
)

LEFT_SHOULDER_INDEX = 11
RIGHT_SHOULDER_INDEX = 12
MIN_SHOULDER_SCALE = 0.05


@dataclass
class NormalizedSequenceResult:
    """Normalized temporal landmark tensor and anatomy presence mask."""

    features: np.ndarray  # (T, 1662) float32
    anatomy_mask: np.ndarray  # (T, 4) bool: [pose, left_hand, right_hand, face]
    timestamps_ms: np.ndarray  # (T,) int64
    reference_center: tuple[float, float, float]
    reference_scale: float


@dataclass
class PaddedSequenceBatch:
    """Variable-length padded batch with boolean attention/sequence mask."""

    features: np.ndarray  # (B, T_max, F) float32
    sequence_mask: np.ndarray  # (B, T_max) bool (True = valid frame, False = pad)
    anatomy_mask: np.ndarray | None  # (B, T_max, 4) bool
    lengths: np.ndarray  # (B,) int32


def _compute_frame_shoulder_geometry(
    pose_points: list[LandmarkPoint],
) -> tuple[tuple[float, float, float] | None, float | None]:
    if len(pose_points) <= RIGHT_SHOULDER_INDEX:
        return None, None

    ls = pose_points[LEFT_SHOULDER_INDEX]
    rs = pose_points[RIGHT_SHOULDER_INDEX]
    cx = 0.5 * (ls.x + rs.x)
    cy = 0.5 * (ls.y + rs.y)
    cz = 0.5 * (ls.z + rs.z)
    width = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
    return (cx, cy, cz), width


def _fill_xyz(
    points: list[LandmarkPoint],
    expected_count: int,
    center: tuple[float, float, float],
    scale: float,
    include_visibility: bool = False,
) -> tuple[np.ndarray, bool]:
    cols = 4 if include_visibility else 3
    out = np.zeros((expected_count, cols), dtype=np.float32)
    if not points:
        return out.reshape(-1), False

    limit = min(len(points), expected_count)
    cx, cy, cz = center
    for i in range(limit):
        pt = points[i]
        out[i, 0] = (pt.x - cx) / scale
        out[i, 1] = (pt.y - cy) / scale
        out[i, 2] = (pt.z - cz) / scale
        if include_visibility:
            out[i, 3] = pt.visibility if pt.visibility is not None else 0.0

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.reshape(-1), True


def normalize_landmark_sequence(
    sequence: ExtractedLandmarkSequence,
) -> NormalizedSequenceResult:
    """
    Normalizes temporal MediaPipe coordinates into a shared shoulder-anchored
    body coordinate space, preserving relative hand-to-face/torso spatial
    relationships and temporal motion across variable-length sequences.
    """
    if len(sequence.frames) == 0:
        raise ValueError(
            f"Sequence '{sequence.sample_id}' contains 0 frames and cannot be normalized."
        )

    centers: list[tuple[float, float, float]] = []
    widths: list[float] = []
    frame_centers: list[tuple[float, float, float] | None] = []

    for frame in sequence.frames:
        c, w = _compute_frame_shoulder_geometry(frame.landmarks.pose)
        frame_centers.append(c)
        if c is not None and w is not None:
            centers.append(c)
            if w >= MIN_SHOULDER_SCALE:
                widths.append(w)

    if centers:
        median_center = (
            float(np.median([c[0] for c in centers])),
            float(np.median([c[1] for c in centers])),
            float(np.median([c[2] for c in centers])),
        )
    else:
        median_center = (0.5, 0.5, 0.0)

    reference_scale = float(np.median(widths)) if widths else 1.0
    reference_scale = max(reference_scale, MIN_SHOULDER_SCALE)

    t_len = len(sequence.frames)
    features = np.zeros((t_len, TOTAL_FEATURE_DIM), dtype=np.float32)
    anatomy_mask = np.zeros((t_len, 4), dtype=np.bool_)
    timestamps = np.zeros((t_len,), dtype=np.int64)

    for t_idx, frame in enumerate(sequence.frames):
        timestamps[t_idx] = frame.timestamp_ms
        anchor = frame_centers[t_idx] if frame_centers[t_idx] is not None else median_center

        pose_vec, has_pose = _fill_xyz(
            frame.landmarks.pose,
            POSE_LANDMARK_COUNT,
            anchor,
            reference_scale,
            include_visibility=True,
        )
        lh_vec, has_lh = _fill_xyz(
            frame.landmarks.left_hand,
            LEFT_HAND_LANDMARK_COUNT,
            anchor,
            reference_scale,
        )
        rh_vec, has_rh = _fill_xyz(
            frame.landmarks.right_hand,
            RIGHT_HAND_LANDMARK_COUNT,
            anchor,
            reference_scale,
        )
        face_vec, has_face = _fill_xyz(
            frame.landmarks.face,
            FACE_LANDMARK_COUNT,
            anchor,
            reference_scale,
        )

        offset = 0
        features[t_idx, offset : offset + POSE_FEATURE_DIM] = pose_vec
        offset += POSE_FEATURE_DIM
        features[t_idx, offset : offset + LEFT_HAND_FEATURE_DIM] = lh_vec
        offset += LEFT_HAND_FEATURE_DIM
        features[t_idx, offset : offset + RIGHT_HAND_FEATURE_DIM] = rh_vec
        offset += RIGHT_HAND_FEATURE_DIM
        features[t_idx, offset : offset + FACE_FEATURE_DIM] = face_vec

        anatomy_mask[t_idx] = [has_pose, has_lh, has_rh, has_face]

    return NormalizedSequenceResult(
        features=features,
        anatomy_mask=anatomy_mask,
        timestamps_ms=timestamps,
        reference_center=median_center,
        reference_scale=reference_scale,
    )


def pad_and_mask_batch(
    sequences: list[np.ndarray],
    anatomy_masks: list[np.ndarray] | None = None,
    max_len: int | None = None,
) -> PaddedSequenceBatch:
    """
    Pads variable-length (T_i, F) sequences to uniform length and generates a
    boolean mask (True for real frames, False for zero-padded positions).
    """
    if not sequences:
        raise ValueError("Cannot pad an empty list of sequences.")

    if anatomy_masks is not None and len(anatomy_masks) != len(sequences):
        raise ValueError("anatomy_masks length must match sequences length.")

    feature_dim = sequences[0].shape[1]
    for idx, seq in enumerate(sequences):
        if seq.ndim != 2 or seq.shape[0] == 0:
            raise ValueError(f"Sequence at index {idx} must be a non-empty 2D array.")
        if seq.shape[1] != feature_dim:
            raise ValueError(
                f"Feature dimension mismatch at index {idx}: "
                f"expected {feature_dim}, got {seq.shape[1]}."
            )

    raw_lengths = [seq.shape[0] for seq in sequences]
    target_len = max_len if max_len is not None else max(raw_lengths)
    if target_len <= 0:
        raise ValueError("max_len must be > 0.")

    batch_size = len(sequences)
    padded = np.zeros((batch_size, target_len, feature_dim), dtype=np.float32)
    seq_mask = np.zeros((batch_size, target_len), dtype=np.bool_)
    out_lengths = np.zeros((batch_size,), dtype=np.int32)

    padded_anat = (
        np.zeros((batch_size, target_len, 4), dtype=np.bool_)
        if anatomy_masks is not None
        else None
    )

    for b_idx, seq in enumerate(sequences):
        valid_len = min(seq.shape[0], target_len)
        padded[b_idx, :valid_len] = seq[:valid_len]
        seq_mask[b_idx, :valid_len] = True
        out_lengths[b_idx] = valid_len
        if padded_anat is not None and anatomy_masks is not None:
            padded_anat[b_idx, :valid_len] = anatomy_masks[b_idx][:valid_len]

    return PaddedSequenceBatch(
        features=padded,
        sequence_mask=seq_mask,
        anatomy_mask=padded_anat,
        lengths=out_lengths,
    )
