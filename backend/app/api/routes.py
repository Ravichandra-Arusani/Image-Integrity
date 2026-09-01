from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status

from backend.app.core.errors import InvalidUploadError, NoFaceDetectedError
from backend.app.schemas import (
    AnalysisHistoryItem,
    AnalysisResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfoResponse,
    VersionResponse,
)
from backend.app.services.upload_validation import validate_upload

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=request.app.state.settings.app_name,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/version", response_model=VersionResponse)
async def version(request: Request) -> VersionResponse:
    settings = request.app.state.settings
    analyzer = request.app.state.analyzer
    return VersionResponse(
        name=settings.app_name,
        version=settings.app_version,
        model_version=analyzer.model_version,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info(request: Request) -> ModelInfoResponse:
    settings = request.app.state.settings
    analyzer = request.app.state.analyzer
    return ModelInfoResponse(
        model_version=analyzer.model_version,
        model_path=str(settings.model_path),
        model_loaded=analyzer.model_loaded,
        grad_cam_supported=False,
        supported_extensions=settings.allowed_extensions,
        max_upload_size_bytes=settings.max_upload_size_bytes,
    )


@router.get("/history", response_model=list[AnalysisHistoryItem])
async def history(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
) -> list[AnalysisHistoryItem]:
    rows = request.app.state.repository.list_analyses(limit)
    return [AnalysisHistoryItem(**row) for row in rows]


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def feedback(request: Request, payload: FeedbackRequest) -> FeedbackResponse:
    feedback_id, stored_at = request.app.state.repository.insert_feedback(payload)
    return FeedbackResponse(
        feedback_id=feedback_id,
        analysis_id=payload.analysis_id,
        stored_at=stored_at,
    )


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(request: Request, file: UploadFile = File(...)) -> AnalysisResponse:
    settings = request.app.state.settings
    analyzer = request.app.state.analyzer
    try:
        validated = await validate_upload(file, settings)
        response = analyzer.analyze(str(uuid.uuid4()), validated)
        request.app.state.repository.insert_analysis(response.model_dump(mode="json"))
        return response
    except InvalidUploadError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except NoFaceDetectedError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected analysis failure. Check backend logs before retrying.",
        ) from exc

