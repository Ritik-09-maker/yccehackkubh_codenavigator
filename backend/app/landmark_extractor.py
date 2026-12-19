import base64
import binascii
import math
import time
from typing import Any, Literal

import cv2
import numpy as np

from .config import settings
from .schemas import (
    ExtractionDiagnostics,
    HandDiagnostic,
    LandmarkCounts,
    LandmarkPayload,
    LandmarkPoint,
)

try:
    import mediapipe as mp
except Exception as import_exc:  # pragma: no cover - environment dependent
    mp = None
    _MEDIAPIPE_IMPORT_ERROR: str | None = str(import_exc)
else:
    _MEDIAPIPE_IMPORT_ERROR = None

LEFT_WRIST_POSE_INDEX = 15
RIGHT_WRIST_POSE_INDEX = 16


def current_timestamp_ms() -> int:
    """Returns current UTC epoch time in milliseconds."""
    return int(time.time() * 1000)


def check_mediapipe_readiness() -> tuple[bool, str | None]:
    """Verifies whether MediaPipe Holistic is available for landmark extraction."""
    if mp is None:
        return False, f"MediaPipe import failed: {_MEDIAPIPE_IMPORT_ERROR}"

    solutions = getattr(mp, "solutions", None)
    holistic_mod = getattr(solutions, "holistic", None) if solutions else None
    if holistic_mod is None or not hasattr(holistic_mod, "Holistic"):
        return (
            False,
            "Installed mediapipe package does not expose mp.solutions.holistic. "
            "Install mediapipe==0.10.21 on Python 3.10-3.12.",
        )

    return True, None


def _serialize_landmarks(
    landmark_list: Any, include_visibility: bool = False
) -> list[LandmarkPoint]:
    if landmark_list is None:
        return []
    raw_landmarks = getattr(landmark_list, "landmark", None)
    if not raw_landmarks:
        return []

    points: list[LandmarkPoint] = []
    for lm in raw_landmarks:
        x = float(lm.x)
        y = float(lm.y)
        z = float(lm.z)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue

        visibility: float | None = None
        if include_visibility and hasattr(lm, "visibility"):
            vis_val = float(lm.visibility)
            if math.isfinite(vis_val):
                visibility = round(vis_val, 4)

        points.append(
            LandmarkPoint(
                x=round(x, 5),
                y=round(y, 5),
                z=round(z, 5),
                visibility=visibility,
            )
        )
    return points


def _evaluate_wrist_state(
    pose_points: list[LandmarkPoint], wrist_index: int
) -> tuple[float | None, bool | None]:
    if len(pose_points) <= wrist_index:
        return None, None
    wrist = pose_points[wrist_index]
    in_frame = 0.02 <= wrist.x <= 0.98 and 0.02 <= wrist.y <= 0.98
    return wrist.visibility, in_frame


def _hands_overlap(
    hand_a: list[LandmarkPoint],
    hand_b: list[LandmarkPoint],
    wrist_threshold: float = 0.07,
    mean_threshold: float = 0.06,
) -> bool:
    """
    Returns True if two 21-point hand landmark sets represent the same physical hand,
    preventing a single hand from being duplicated into both left_hand and right_hand.
    """
    if not hand_a or not hand_b:
        return False

    wrist_dist = math.hypot(hand_a[0].x - hand_b[0].x, hand_a[0].y - hand_b[0].y)
    if wrist_dist > wrist_threshold * 1.5:
        return False

    pair_count = min(len(hand_a), len(hand_b))
    total_dist = sum(
        math.hypot(hand_a[i].x - hand_b[i].x, hand_a[i].y - hand_b[i].y)
        for i in range(pair_count)
    )
    mean_dist = total_dist / pair_count
    return wrist_dist <= wrist_threshold and mean_dist <= mean_threshold


def _build_hand_diagnostic(
    handedness: Literal["left", "right"],
    hand_points: list[LandmarkPoint],
    source: Literal["holistic", "hands_fallback", "none"],
    handedness_confidence: float | None,
    pose_points: list[LandmarkPoint],
    wrist_index: int,
) -> HandDiagnostic:
    wrist_vis, wrist_in_frame = _evaluate_wrist_state(pose_points, wrist_index)
    detected = len(hand_points) > 0

    if detected:
        reason: Literal[
            "detected",
            "uncertain_handedness",
            "no_person_detected",
            "wrist_out_of_frame",
            "low_wrist_visibility",
            "not_detected_in_roi",
        ] = "detected"
    elif len(pose_points) == 0:
        reason = "no_person_detected"
    elif wrist_in_frame is False:
        reason = "wrist_out_of_frame"
    elif wrist_vis is not None and wrist_vis < 0.5:
        reason = "low_wrist_visibility"
    else:
        reason = "not_detected_in_roi"

    return HandDiagnostic(
        detected=detected,
        handedness=handedness,
        source=source if detected else "none",
        detection_confidence=handedness_confidence,
        handedness_confidence=handedness_confidence,
        pose_wrist_visibility=wrist_vis,
        wrist_in_frame=wrist_in_frame,
        reason=reason,
    )


def _extract_handedness_entry(handedness_item: Any) -> tuple[str | None, float | None]:
    classifications = getattr(handedness_item, "classification", None)
    if not classifications:
        return None, None
    top = classifications[0]
    label = getattr(top, "label", None)
    score_raw = getattr(top, "score", None)
    score = (
        round(float(score_raw), 4)
        if isinstance(score_raw, (int, float)) and math.isfinite(float(score_raw))
        else None
    )
    return (str(label) if label is not None else None), score


def _classify_handedness_side(
    mp_label: str | None,
    handedness_score: float | None,
    min_handedness_confidence: float,
    assume_unmirrored_input: bool,
) -> Literal["left", "right", "unknown"]:
    """
    Determines anatomical handedness strictly from MediaPipe handedness label and
    confidence score. Returns 'unknown' when handedness is missing or uncertain.
    """
    if (
        mp_label not in ("Left", "Right")
        or handedness_score is None
        or handedness_score < min_handedness_confidence
    ):
        return "unknown"

    if assume_unmirrored_input:
        # MediaPipe Hands assumes mirrored selfie frames; raw browser video frames
        # present anatomical left as 'Right' and anatomical right as 'Left'.
        return "left" if mp_label == "Right" else "right"

    return "left" if mp_label == "Left" else "right"


def decode_base64_image(image_payload: str) -> np.ndarray:
    """Decodes a base64 or data-URL encoded image into a BGR OpenCV ndarray."""
    if not image_payload or not isinstance(image_payload, str):
        raise ValueError("Empty image payload.")

    encoded = image_payload.strip()
    if "," in encoded and encoded.startswith("data:"):
        _, encoded = encoded.split(",", 1)
        encoded = encoded.strip()

    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    if len(raw_bytes) == 0:
        raise ValueError("Decoded image payload is empty.")

    if len(raw_bytes) > settings.max_frame_bytes:
        raise ValueError(
            f"Frame exceeds maximum allowed size ({settings.max_frame_bytes} bytes)."
        )

    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr_frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("Unable to decode image bytes into a valid video frame.")

    return bgr_frame


class MediaPipeHolisticSession:
    """
    Per-connection MediaPipe Holistic extractor for pose, face, and hands, with
    optional MediaPipe Hands fallback using handedness confidence and spatial
    deduplication so a single physical hand is never duplicated into both sides.
    """

    def __init__(
        self,
        min_detection_confidence: float = settings.min_detection_confidence,
        min_tracking_confidence: float = settings.min_tracking_confidence,
        min_handedness_confidence: float = settings.min_handedness_confidence,
        assume_unmirrored_input: bool = settings.assume_unmirrored_input,
        enable_hands_fallback: bool = settings.enable_hands_fallback,
    ) -> None:
        ready, err = check_mediapipe_readiness()
        if not ready:
            raise RuntimeError(err or "MediaPipe Holistic is unavailable.")

        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._min_handedness_confidence = min_handedness_confidence
        self._assume_unmirrored_input = assume_unmirrored_input
        self._enable_hands_fallback = enable_hands_fallback

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        hands_mod = getattr(mp.solutions, "hands", None)
        if enable_hands_fallback and hands_mod is not None and hasattr(hands_mod, "Hands"):
            self._hands = hands_mod.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._hands = None

    def process_frame(
        self, image_payload: str
    ) -> tuple[LandmarkPayload, ExtractionDiagnostics, int, int, float]:
        """Extracts pose, face, and hand landmarks from a single encoded frame."""
        started = time.perf_counter()
        bgr_frame = decode_base64_image(image_payload)
        return self.process_bgr_frame(bgr_frame, started=started)

    def process_bgr_frame(
        self,
        bgr_frame: np.ndarray,
        started: float | None = None,
    ) -> tuple[LandmarkPayload, ExtractionDiagnostics, int, int, float]:
        """Extracts pose, face, and hand landmarks from an OpenCV BGR ndarray."""
        if bgr_frame is None or not isinstance(bgr_frame, np.ndarray) or bgr_frame.size == 0:
            raise ValueError("Invalid or empty BGR video frame.")
        if started is None:
            started = time.perf_counter()
        height, width = bgr_frame.shape[:2]

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._holistic.process(rgb_frame)

        pose_points = _serialize_landmarks(
            getattr(results, "pose_landmarks", None), include_visibility=True
        )
        face_points = _serialize_landmarks(getattr(results, "face_landmarks", None))
        left_hand_points = _serialize_landmarks(
            getattr(results, "left_hand_landmarks", None)
        )
        right_hand_points = _serialize_landmarks(
            getattr(results, "right_hand_landmarks", None)
        )
        unknown_hands: list[list[LandmarkPoint]] = []
        unknown_hand_diagnostics: list[HandDiagnostic] = []

        # Guard against Holistic overlapping left/right ROIs onto the same physical hand.
        if (
            left_hand_points
            and right_hand_points
            and _hands_overlap(left_hand_points, right_hand_points)
        ):
            left_vis, _ = _evaluate_wrist_state(pose_points, LEFT_WRIST_POSE_INDEX)
            right_vis, _ = _evaluate_wrist_state(pose_points, RIGHT_WRIST_POSE_INDEX)
            lv = left_vis if left_vis is not None else 0.0
            rv = right_vis if right_vis is not None else 0.0
            if lv - rv >= 0.1:
                right_hand_points = []
            elif rv - lv >= 0.1:
                left_hand_points = []
            else:
                left_hand_points = []
                right_hand_points = []

        left_source: Literal["holistic", "hands_fallback", "none"] = (
            "holistic" if left_hand_points else "none"
        )
        right_source: Literal["holistic", "hands_fallback", "none"] = (
            "holistic" if right_hand_points else "none"
        )
        left_conf: float | None = None
        right_conf: float | None = None
        hands_fallback_used = False

        # Run full-frame MediaPipe Hands fallback only when Holistic missed a hand.
        if self._hands is not None and (not left_hand_points or not right_hand_points):
            hands_fallback_used = True
            hands_results = self._hands.process(rgb_frame)
            multi_landmarks = getattr(hands_results, "multi_hand_landmarks", None) or []
            multi_handedness = getattr(hands_results, "multi_handedness", None) or []

            for idx, raw_hand in enumerate(multi_landmarks):
                pts = _serialize_landmarks(raw_hand)
                if not pts:
                    continue

                # Never duplicate a physical hand already captured on either side or unknown.
                if (
                    _hands_overlap(pts, left_hand_points)
                    or _hands_overlap(pts, right_hand_points)
                    or any(_hands_overlap(pts, u) for u in unknown_hands)
                ):
                    continue

                label, score = (
                    _extract_handedness_entry(multi_handedness[idx])
                    if idx < len(multi_handedness)
                    else (None, None)
                )
                side = _classify_handedness_side(
                    label,
                    score,
                    self._min_handedness_confidence,
                    self._assume_unmirrored_input,
                )

                if side == "left" and not left_hand_points:
                    left_hand_points = pts
                    left_source = "hands_fallback"
                    left_conf = score
                elif side == "right" and not right_hand_points:
                    right_hand_points = pts
                    right_source = "hands_fallback"
                    right_conf = score
                else:
                    # Handedness uncertain or slot already occupied by a distinct hand:
                    # return as unknown rather than guessing the opposite side.
                    unknown_hands.append(pts)
                    unknown_hand_diagnostics.append(
                        HandDiagnostic(
                            detected=True,
                            handedness="unknown",
                            source="hands_fallback",
                            detection_confidence=score,
                            handedness_confidence=score,
                            pose_wrist_visibility=None,
                            wrist_in_frame=None,
                            reason="uncertain_handedness",
                        )
                    )

        payload = LandmarkPayload(
            pose=pose_points,
            face=face_points,
            left_hand=left_hand_points,
            right_hand=right_hand_points,
            unknown_hands=unknown_hands,
            counts=LandmarkCounts(
                pose=len(pose_points),
                face=len(face_points),
                left_hand=len(left_hand_points),
                right_hand=len(right_hand_points),
                unknown_hands=len(unknown_hands),
            ),
        )

        diagnostics = ExtractionDiagnostics(
            color_space="RGB",
            hands_fallback_used=hands_fallback_used,
            min_detection_confidence=self._min_detection_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
            min_handedness_confidence=self._min_handedness_confidence,
            left_hand=_build_hand_diagnostic(
                "left",
                left_hand_points,
                left_source,
                left_conf,
                pose_points,
                LEFT_WRIST_POSE_INDEX,
            ),
            right_hand=_build_hand_diagnostic(
                "right",
                right_hand_points,
                right_source,
                right_conf,
                pose_points,
                RIGHT_WRIST_POSE_INDEX,
            ),
            unknown_hands=unknown_hand_diagnostics,
        )

        processing_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return payload, diagnostics, width, height, processing_ms

    def close(self) -> None:
        """Releases underlying MediaPipe graph resources."""
        if hasattr(self, "_holistic") and self._holistic is not None:
            self._holistic.close()
            self._holistic = None
        if hasattr(self, "_hands") and self._hands is not None:
            self._hands.close()
            self._hands = None
