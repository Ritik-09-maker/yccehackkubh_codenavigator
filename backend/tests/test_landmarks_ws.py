import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.landmark_extractor import MediaPipeHolisticSession, decode_base64_image
from app.main import app
from app.schemas import LandmarkErrorResponse, LandmarkFrameResponse


def _encode_blank_jpeg_data_url(width: int = 640, height: int = 360) -> str:
    """Encodes an empty BGR frame via OpenCV to exercise real MediaPipe handling."""
    blank_frame = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", blank_frame)
    assert ok is True
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _make_landmark_list(count: int, x: float, y: float, visibility: float = 0.92):
    return SimpleNamespace(
        landmark=[
            SimpleNamespace(x=x + i * 0.001, y=y + i * 0.001, z=-0.01, visibility=visibility)
            for i in range(count)
        ]
    )


def test_decode_base64_image_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Empty image payload"):
        decode_base64_image("")

    with pytest.raises(ValueError, match="Invalid base64"):
        decode_base64_image("data:image/jpeg;base64,not_valid_base64!!!")

    corrupt_b64 = base64.b64encode(b"not-a-jpeg").decode("ascii")
    with pytest.raises(ValueError, match="Unable to decode"):
        decode_base64_image(corrupt_b64)


def test_no_hands_visible() -> None:
    session = MediaPipeHolisticSession()
    try:
        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, width, height, processing_ms = session.process_frame(
            image_url
        )

        assert width == 640
        assert height == 360
        assert processing_ms >= 0.0
        assert payload.pose == []
        assert payload.face == []
        assert payload.left_hand == []
        assert payload.right_hand == []
        assert payload.unknown_hands == []
        assert payload.counts.left_hand == 0
        assert payload.counts.right_hand == 0
        assert payload.counts.unknown_hands == 0
        assert diagnostics.left_hand.detected is False
        assert diagnostics.right_hand.detected is False
        assert diagnostics.left_hand.reason == "no_person_detected"
        assert diagnostics.right_hand.reason == "no_person_detected"
    finally:
        session.close()


def test_only_left_hand_visible_never_duplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MediaPipeHolisticSession(enable_hands_fallback=True)
    try:
        assert session._hands is not None
        pose = _make_landmark_list(33, x=0.5, y=0.5, visibility=0.95)
        pose.landmark[15] = SimpleNamespace(x=0.72, y=0.65, z=-0.05, visibility=0.94)
        pose.landmark[16] = SimpleNamespace(x=0.28, y=0.85, z=-0.05, visibility=0.35)
        face = _make_landmark_list(468, x=0.5, y=0.3)
        only_left = _make_landmark_list(21, x=0.73, y=0.62)

        # Holistic finds only the left hand; right hand is not in frame.
        monkeypatch.setattr(
            session._holistic,
            "process",
            lambda _rgb: SimpleNamespace(
                pose_landmarks=pose,
                face_landmarks=face,
                left_hand_landmarks=only_left,
                right_hand_landmarks=None,
            ),
        )
        # Fallback Hands also sees that exact same physical hand.
        monkeypatch.setattr(
            session._hands,
            "process",
            lambda _rgb: SimpleNamespace(
                multi_hand_landmarks=[only_left],
                multi_handedness=[
                    SimpleNamespace(
                        classification=[SimpleNamespace(label="Right", score=0.96)]
                    )
                ],
            ),
        )

        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, _w, _h, _ms = session.process_frame(image_url)

        assert payload.counts.left_hand == 21
        assert payload.counts.right_hand == 0
        assert payload.counts.unknown_hands == 0
        assert payload.right_hand == []
        assert diagnostics.left_hand.detected is True
        assert diagnostics.left_hand.source == "holistic"
        assert diagnostics.right_hand.detected is False
        assert diagnostics.right_hand.source == "none"
    finally:
        session.close()


def test_only_right_hand_visible_via_fallback_never_duplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MediaPipeHolisticSession(enable_hands_fallback=True)
    try:
        assert session._hands is not None
        pose = _make_landmark_list(33, x=0.5, y=0.5, visibility=0.95)
        pose.landmark[15] = SimpleNamespace(x=0.75, y=0.90, z=-0.05, visibility=0.30)
        pose.landmark[16] = SimpleNamespace(x=0.25, y=0.65, z=-0.05, visibility=0.92)
        face = _make_landmark_list(468, x=0.5, y=0.3)

        monkeypatch.setattr(
            session._holistic,
            "process",
            lambda _rgb: SimpleNamespace(
                pose_landmarks=pose,
                face_landmarks=face,
                left_hand_landmarks=None,
                right_hand_landmarks=None,
            ),
        )

        only_right = _make_landmark_list(21, x=0.26, y=0.63)
        # Unmirrored camera: anatomical right hand is classified as 'Left' by MediaPipe Hands.
        monkeypatch.setattr(
            session._hands,
            "process",
            lambda _rgb: SimpleNamespace(
                multi_hand_landmarks=[only_right],
                multi_handedness=[
                    SimpleNamespace(
                        classification=[SimpleNamespace(label="Left", score=0.95)]
                    )
                ],
            ),
        )

        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, _w, _h, _ms = session.process_frame(image_url)

        assert payload.counts.left_hand == 0
        assert payload.counts.right_hand == 21
        assert payload.counts.unknown_hands == 0
        assert payload.left_hand == []
        assert diagnostics.left_hand.detected is False
        assert diagnostics.right_hand.detected is True
        assert diagnostics.right_hand.source == "hands_fallback"
        assert diagnostics.right_hand.handedness_confidence == 0.95
    finally:
        session.close()


def test_both_hands_visible_simultaneously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MediaPipeHolisticSession(enable_hands_fallback=True)
    try:
        assert session._hands is not None
        pose = _make_landmark_list(33, x=0.5, y=0.5, visibility=0.95)
        pose.landmark[15] = SimpleNamespace(x=0.72, y=0.65, z=-0.05, visibility=0.94)
        pose.landmark[16] = SimpleNamespace(x=0.28, y=0.65, z=-0.05, visibility=0.91)
        face = _make_landmark_list(468, x=0.5, y=0.3)
        left_hand = _make_landmark_list(21, x=0.73, y=0.62)
        right_hand = _make_landmark_list(21, x=0.27, y=0.62)

        monkeypatch.setattr(
            session._holistic,
            "process",
            lambda _rgb: SimpleNamespace(
                pose_landmarks=pose,
                face_landmarks=face,
                left_hand_landmarks=left_hand,
                right_hand_landmarks=right_hand,
            ),
        )

        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, _w, _h, _ms = session.process_frame(image_url)

        assert payload.counts.pose == 33
        assert payload.counts.face == 468
        assert payload.counts.left_hand == 21
        assert payload.counts.right_hand == 21
        assert payload.counts.unknown_hands == 0
        assert diagnostics.hands_fallback_used is False
        assert diagnostics.left_hand.detected is True
        assert diagnostics.right_hand.detected is True
        assert diagnostics.left_hand.source == "holistic"
        assert diagnostics.right_hand.source == "holistic"
    finally:
        session.close()


def test_low_confidence_handedness_returns_unknown_instead_of_guessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MediaPipeHolisticSession(
        min_handedness_confidence=0.60, enable_hands_fallback=True
    )
    try:
        assert session._hands is not None
        pose = _make_landmark_list(33, x=0.5, y=0.5, visibility=0.9)
        face = _make_landmark_list(468, x=0.5, y=0.3)

        monkeypatch.setattr(
            session._holistic,
            "process",
            lambda _rgb: SimpleNamespace(
                pose_landmarks=pose,
                face_landmarks=face,
                left_hand_landmarks=None,
                right_hand_landmarks=None,
            ),
        )

        ambiguous_hand = _make_landmark_list(21, x=0.51, y=0.55)
        monkeypatch.setattr(
            session._hands,
            "process",
            lambda _rgb: SimpleNamespace(
                multi_hand_landmarks=[ambiguous_hand],
                multi_handedness=[
                    SimpleNamespace(
                        classification=[SimpleNamespace(label="Left", score=0.42)]
                    )
                ],
            ),
        )

        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, _w, _h, _ms = session.process_frame(image_url)

        assert payload.counts.left_hand == 0
        assert payload.counts.right_hand == 0
        assert payload.counts.unknown_hands == 1
        assert len(payload.unknown_hands) == 1
        assert len(payload.unknown_hands[0]) == 21
        assert diagnostics.left_hand.detected is False
        assert diagnostics.right_hand.detected is False
        assert len(diagnostics.unknown_hands) == 1
        assert diagnostics.unknown_hands[0].detected is True
        assert diagnostics.unknown_hands[0].handedness == "unknown"
        assert diagnostics.unknown_hands[0].handedness_confidence == 0.42
        assert diagnostics.unknown_hands[0].reason == "uncertain_handedness"
    finally:
        session.close()


def test_holistic_overlapping_duplicate_hand_is_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MediaPipeHolisticSession(enable_hands_fallback=False)
    try:
        pose = _make_landmark_list(33, x=0.5, y=0.5, visibility=0.9)
        pose.landmark[15] = SimpleNamespace(x=0.7, y=0.6, z=-0.05, visibility=0.92)
        pose.landmark[16] = SimpleNamespace(x=0.3, y=0.6, z=-0.05, visibility=0.40)
        dup_hand = _make_landmark_list(21, x=0.7, y=0.6)

        monkeypatch.setattr(
            session._holistic,
            "process",
            lambda _rgb: SimpleNamespace(
                pose_landmarks=pose,
                face_landmarks=None,
                left_hand_landmarks=dup_hand,
                right_hand_landmarks=dup_hand,
            ),
        )

        image_url = _encode_blank_jpeg_data_url(640, 360)
        payload, diagnostics, _w, _h, _ms = session.process_frame(image_url)

        assert payload.counts.left_hand == 21
        assert payload.counts.right_hand == 0
        assert diagnostics.left_hand.detected is True
        assert diagnostics.right_hand.detected is False
    finally:
        session.close()


def test_websocket_landmarks_flow_and_error_recovery() -> None:
    client = TestClient(app)
    image_url = _encode_blank_jpeg_data_url(640, 360)

    with client.websocket_connect("/ws/landmarks") as ws:
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"
        assert ready_msg["mediapipe_ready"] is True
        assert isinstance(ready_msg["server_timestamp_ms"], int)

        ws.send_json({"type": "ping", "client_timestamp_ms": 1700000000100})
        pong_msg = ws.receive_json()
        assert pong_msg["type"] == "pong"
        assert pong_msg["client_timestamp_ms"] == 1700000000100
        assert isinstance(pong_msg["server_timestamp_ms"], int)

        ws.send_text("{bad-json")
        err_json = LandmarkErrorResponse.model_validate(ws.receive_json())
        assert err_json.type == "error"
        assert "Malformed JSON" in err_json.error

        ws.send_json({"type": "unknown", "frame_id": "bad-1"})
        err_type = LandmarkErrorResponse.model_validate(ws.receive_json())
        assert err_type.frame_id == "bad-1"
        assert "Unsupported message type" in err_type.error

        ws.send_json(
            {
                "type": "frame",
                "frame_id": "bad-img",
                "client_timestamp_ms": 1700000000200,
                "image": "data:image/jpeg;base64,@@@",
            }
        )
        err_img = LandmarkErrorResponse.model_validate(ws.receive_json())
        assert err_img.frame_id == "bad-img"
        assert "Invalid base64" in err_img.error

        ws.send_json(
            {
                "type": "frame",
                "frame_id": "frame-empty-1",
                "client_timestamp_ms": 1700000000300,
                "image": image_url,
            }
        )
        frame_msg = LandmarkFrameResponse.model_validate(ws.receive_json())
        assert frame_msg.frame_id == "frame-empty-1"
        assert frame_msg.client_timestamp_ms == 1700000000300
        assert frame_msg.processing_status == "no_landmarks_detected"
        assert frame_msg.processing_ms >= 0.0
        assert frame_msg.image_width == 640
        assert frame_msg.image_height == 360
        assert frame_msg.landmarks.pose == []
        assert frame_msg.landmarks.face == []
        assert frame_msg.landmarks.left_hand == []
        assert frame_msg.landmarks.right_hand == []
        assert frame_msg.landmarks.unknown_hands == []
        assert frame_msg.diagnostics is not None
        assert frame_msg.diagnostics.left_hand.detected is False
        assert frame_msg.diagnostics.right_hand.detected is False
