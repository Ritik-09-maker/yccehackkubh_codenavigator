from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas import LandmarkPayload


class DatasetSourceInfo(BaseModel):
    organization: str | None = None
    contributors: str | None = None
    code_repository: str | None = None
    zenodo_record: str | None = None
    huggingface_mirror: str | None = None
    primary_host: str | None = None


class DatasetLicenseInfo(BaseModel):
    dataset: str
    companion_code: str | None = None


class DatasetVocabularyInfo(BaseModel):
    expected_class_count: int | None = None
    expected_category_count: int | None = None
    expected_sentence_count: int | None = None
    expected_video_count: int | None = None
    status: str
    terms: list[str] = Field(default_factory=list)


class DatasetManifestEntry(BaseModel):
    dataset_id: str
    dataset_name: str
    granularity: Literal["isolated_sign_words", "continuous_sentence_sequences"]
    source: DatasetSourceInfo
    license: DatasetLicenseInfo
    vocabulary: DatasetVocabularyInfo
    signer_ids: list[str] = Field(default_factory=list)
    signer_ids_status: str
    signer_metadata_note: str | None = None
    annotation_format: str
    availability_status: Literal["not_downloaded", "partial", "available"]
    local_path: str


class StoragePolicy(BaseModel):
    local_only: bool = True
    upload_to_supabase: bool = False
    raw_data_root: str
    processed_data_root: str
    splits_root: str


class DatasetManifest(BaseModel):
    schema_version: str
    project: str
    phase: str
    storage_policy: StoragePolicy
    datasets: list[DatasetManifestEntry]


class ClinicalVocabularyManifest(BaseModel):
    schema_version: str
    purpose: str
    clinical_eval_isolation: bool = True
    allow_in_training_split: bool = False
    status: str
    reserved_clinical_domains: list[str] = Field(default_factory=list)
    reserved_labels: list[str] = Field(default_factory=list)
    reserved_glosses: list[str] = Field(default_factory=list)


class VideoSequenceAnnotation(BaseModel):
    """Validated metadata contract for a single annotated ISL video sequence."""

    sample_id: str
    dataset_name: str
    video_path: str
    signer_id: str
    label: str
    gloss_tokens: list[str] = Field(default_factory=list)
    clinical_domain: bool = False
    start_ms: int | None = None
    end_ms: int | None = None

    @field_validator("sample_id", "dataset_name", "video_path", "signer_id", "label")
    @classmethod
    def must_be_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be a non-empty string.")
        return stripped

    @field_validator("gloss_tokens")
    @classmethod
    def clean_gloss_tokens(cls, tokens: list[str]) -> list[str]:
        cleaned = [t.strip() for t in tokens if t and t.strip()]
        return cleaned

    @model_validator(mode="after")
    def validate_time_bounds(self) -> "VideoSequenceAnnotation":
        if self.start_ms is not None and self.start_ms < 0:
            raise ValueError("start_ms must be >= 0.")
        if self.end_ms is not None and self.end_ms < 0:
            raise ValueError("end_ms must be >= 0.")
        if (
            self.start_ms is not None
            and self.end_ms is not None
            and self.end_ms <= self.start_ms
        ):
            raise ValueError("end_ms must be greater than start_ms.")
        return self


class TemporalFrameRecord(BaseModel):
    """Single timestamped frame inside an extracted temporal landmark sequence."""

    frame_index: int
    timestamp_ms: int
    processing_status: Literal["landmarks_detected", "no_landmarks_detected"]
    landmarks: LandmarkPayload


class ExtractedLandmarkSequence(BaseModel):
    """Variable-length temporal landmark sequence extracted from a dataset video."""

    sample_id: str
    dataset_name: str
    signer_id: str
    label: str
    gloss_tokens: list[str] = Field(default_factory=list)
    clinical_domain: bool = False
    fps: float
    total_frames: int
    valid_frames: int
    corrupted_frames: int = 0
    timestamps_ms: list[int] = Field(default_factory=list)
    frames: list[TemporalFrameRecord] = Field(default_factory=list)


class ProcessedSequenceIndexEntry(BaseModel):
    """Lightweight index entry pointing to a locally saved .npz landmark tensor."""

    sample_id: str
    dataset_name: str
    signer_id: str
    label: str
    gloss_tokens: list[str] = Field(default_factory=list)
    clinical_domain: bool = False
    npz_path: str
    sequence_length: int
    feature_dim: int
    valid_frames: int
    corrupted_frames: int


class SplitSummary(BaseModel):
    """Reproducible signer-independent dataset split output."""

    seed: int
    clinical_eval_isolation: bool
    train: list[ProcessedSequenceIndexEntry] = Field(default_factory=list)
    validation: list[ProcessedSequenceIndexEntry] = Field(default_factory=list)
    test: list[ProcessedSequenceIndexEntry] = Field(default_factory=list)
    clinical_eval: list[ProcessedSequenceIndexEntry] = Field(default_factory=list)
    signer_groups: dict[str, list[str]] = Field(default_factory=dict)
