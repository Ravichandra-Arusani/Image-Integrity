from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


Verdict = Literal["Likely Real", "Likely AI-Generated/Manipulated", "Uncertain"]


class HealthResponse(BaseModel):
    status: str
    app: str
    timestamp: datetime


class VersionResponse(BaseModel):
    name: str
    version: str
    model_version: str


class ImageMetadata(BaseModel):
    filename: str
    content_type: str
    width: int
    height: int
    file_size: int


class AnalysisArtifacts(BaseModel):
    face_preview_url: str | None = None
    frequency_visualization_url: str | None = None
    grad_cam_url: str | None = None


class AnalysisResponse(BaseModel):
    analysis_id: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    model_probability_fake: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_band: tuple[float, float]
    metadata: ImageMetadata
    artifacts: AnalysisArtifacts
    model_version: str
    model_loaded: bool
    used_trained_model: bool
    detector_name: str | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    frequency_stats: dict[str, float] = Field(default_factory=dict)
    limitation_notice: str
    explanation_notice: str
    analysis_timestamp: datetime


class AnalysisHistoryItem(BaseModel):
    analysis_id: str
    filename: str
    verdict: Verdict
    confidence: float
    model_version: str
    analysis_timestamp: datetime
    face_detected: bool


class FeedbackRequest(BaseModel):
    analysis_id: str
    label: Literal["correct", "incorrect", "uncertain"]
    notes: str | None = None
    consent_to_retrain: bool = False
    provenance: str | None = None


class FeedbackResponse(BaseModel):
    feedback_id: str
    analysis_id: str
    stored_at: datetime


class ModelInfoResponse(BaseModel):
    model_version: str
    model_path: str
    model_loaded: bool
    grad_cam_supported: bool
    supported_extensions: tuple[str, ...]
    max_upload_size_bytes: int

