import math
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.landmark_extractor import _build_hand_diagnostic, _serialize_landmarks
from app.main import app
from app.schemas import (
    ExtractionDiagnostics,
    HandDiagnostic,
    HealthResponse,
    LandmarkCounts,
    LandmarkErrorResponse,
    LandmarkFrameResponse,
    LandmarkPayload,
    LandmarkPoint,
)


def test_health_endpoint_returns_valid_schema() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    parsed = HealthResponse.model_validate(response.json())
    assert parsed.service == "med04-landmark-extractor"
    assert parsed.stage == "stage-5-mediapipe-landmarks"
    assert parsed.mediapipe_ready is True
    assert parsed.status == "ok"
    assert parsed.mediapipe_error is None
    assert parsed.timestamp_ms > 0


def test_landmark_response_schema_with_diagnostics() -> None:
    payload = LandmarkPayload(
        pose=[LandmarkPoint(x=0.5, y=0.4, z=-0.1, visibility=0.95)],
        face=[],
        left_hand=[],
        right_hand=[],
        counts=LandmarkCounts(pose=1, face=0, left_hand=0, right_hand=0),
    )
    diagnostics = ExtractionDiagnostics(
        color_space="RGB",
        hands_fallback_used=True,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
        min_handedness_confidence=0.60,
        left_hand=HandDiagnostic(
            detected=False,
            handedness="left",
            source="none",
            detection_confidence=None,
            handedness_confidence=None,
            pose_wrist_visibility=None,
            wrist_in_frame=None,
            reason="no_person_detected",
        ),
        right_hand=HandDiagnostic(
            detected=False,
            handedness="right",
            source="none",
            detection_confidence=None,
            handedness_confidence=None,
            pose_wrist_visibility=None,
            wrist_in_frame=None,
            reason="no_person_detected",
        ),
    )
    frame_resp = LandmarkFrameResponse(
        processing_status="landmarks_detected",
        frame_id="f-1",
        client_timestamp_ms=1700000000000,
        server_timestamp_ms=1700000000025,
        processing_ms=14.2,
        image_width=640,
        image_height=360,
        landmarks=payload,
        diagnostics=diagnostics,
    )
    validated = LandmarkFrameResponse.model_validate(frame_resp.model_dump())
    assert validated.type == "landmarks"
    assert validated.processing_status == "landmarks_detected"
    assert validated.diagnostics is not None
    assert validated.diagnostics.color_space == "RGB"
    assert validated.landmarks.counts.pose == 1
    assert validated.landmarks.left_hand == []

    err = LandmarkErrorResponse(
        frame_id="f-2",
        client_timestamp_ms=1700000000050,
        server_timestamp_ms=1700000000055,
        error="Invalid base64 image encoding.",
    )
    assert err.type == "error"


def test_serialize_landmarks_handles_missing_and_non_finite_values() -> None:
    assert _serialize_landmarks(None) == []
    assert _serialize_landmarks(SimpleNamespace(landmark=[])) == []
    assert _serialize_landmarks(SimpleNamespace()) == []

    mixed = SimpleNamespace(
        landmark=[
            SimpleNamespace(x=0.25, y=0.5, z=-0.02, visibility=float("nan")),
            SimpleNamespace(x=float("nan"), y=0.5, z=0.0, visibility=0.9),
            SimpleNamespace(x=0.5, y=float("inf"), z=0.0, visibility=0.9),
        ]
    )
    result = _serialize_landmarks(mixed, include_visibility=True)
    assert len(result) == 1
    assert result[0].x == 0.25
    assert result[0].y == 0.5
    assert result[0].z == -0.02
    assert result[0].visibility is None
    assert math.isfinite(result[0].x)


def test_hand_diagnostic_reasons_for_missing_hands() -> None:
    pose_out_of_frame = [
        LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.9) for _ in range(17)
    ]
    pose_out_of_frame[15] = LandmarkPoint(x=0.7, y=1.05, z=0.0, visibility=0.85)
    pose_out_of_frame[16] = LandmarkPoint(x=0.3, y=0.7, z=0.0, visibility=0.25)

    left_diag = _build_hand_diagnostic("left", [], "none", None, pose_out_of_frame, 15)
    right_diag = _build_hand_diagnostic("right", [], "none", None, pose_out_of_frame, 16)

    assert left_diag.wrist_in_frame is False
    assert left_diag.reason == "wrist_out_of_frame"

    assert right_diag.wrist_in_frame is True
    assert right_diag.pose_wrist_visibility == 0.25
    assert right_diag.reason == "low_wrist_visibility"
