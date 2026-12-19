from typing import Literal
from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    """Normalized 3D MediaPipe landmark coordinate."""

    x: float
    y: float
    z: float
    visibility: float | None = None


class LandmarkCounts(BaseModel):
    """Count of extracted landmarks per anatomical group."""

    pose: int = 0
    face: int = 0
    left_hand: int = 0
    right_hand: int = 0
    unknown_hands: int = 0


class HandDiagnostic(BaseModel):
    """Real MediaPipe visibility and detection diagnostics for a single hand."""

    detected: bool = False
    handedness: Literal["left", "right", "unknown"] = "unknown"
    source: Literal["holistic", "hands_fallback", "none"] = "none"
    detection_confidence: float | None = None
    handedness_confidence: float | None = None
    pose_wrist_visibility: float | None = None
    wrist_in_frame: bool | None = None
    reason: Literal[
        "detected",
        "uncertain_handedness",
        "no_person_detected",
        "wrist_out_of_frame",
        "low_wrist_visibility",
        "not_detected_in_roi",
    ] = "no_person_detected"


class ExtractionDiagnostics(BaseModel):
    """Frame preprocessing and hand detection diagnostics."""

    color_space: Literal["RGB"] = "RGB"
    hands_fallback_used: bool = False
    min_detection_confidence: float
    min_tracking_confidence: float
    min_handedness_confidence: float
    left_hand: HandDiagnostic = Field(default_factory=HandDiagnostic)
    right_hand: HandDiagnostic = Field(default_factory=HandDiagnostic)
    unknown_hands: list[HandDiagnostic] = Field(default_factory=list)


class LandmarkPayload(BaseModel):
    """Extracted hand, pose, and facial landmark coordinates."""

    pose: list[LandmarkPoint] = Field(default_factory=list)
    face: list[LandmarkPoint] = Field(default_factory=list)
    left_hand: list[LandmarkPoint] = Field(default_factory=list)
    right_hand: list[LandmarkPoint] = Field(default_factory=list)
    unknown_hands: list[list[LandmarkPoint]] = Field(default_factory=list)
    counts: LandmarkCounts = Field(default_factory=LandmarkCounts)


class HealthResponse(BaseModel):
    """Health check payload reporting service and MediaPipe readiness."""

    status: Literal["ok", "degraded"]
    service: str
    stage: str
    mediapipe_ready: bool
    mediapipe_error: str | None = None
    timestamp_ms: int


class LandmarkFrameResponse(BaseModel):
    """Timestamped landmark extraction response returned over WebSocket."""

    type: Literal["landmarks"] = "landmarks"
    processing_status: Literal["landmarks_detected", "no_landmarks_detected"]
    frame_id: str | None = None
    client_timestamp_ms: int | None = None
    server_timestamp_ms: int
    processing_ms: float
    image_width: int
    image_height: int
    landmarks: LandmarkPayload
    diagnostics: ExtractionDiagnostics | None = None
    error: None = None


class LandmarkErrorResponse(BaseModel):
    """Structured WebSocket error response for invalid or failed frames."""

    type: Literal["error"] = "error"
    frame_id: str | None = None
    client_timestamp_ms: int | None = None
    server_timestamp_ms: int
    error: str
