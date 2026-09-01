from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.db.repository import AnalysisRepository
from backend.app.services.analyzer import ImageAnalyzer


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app.state.settings
    settings.generated_dir.mkdir(parents=True, exist_ok=True)
    repository = AnalysisRepository(settings.database_path)
    repository.initialize()
    app.state.repository = repository
    app.state.analyzer = ImageAnalyzer(settings)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="ImageIntegrity API for offline face-photo analysis.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.mount("/static", StaticFiles(directory=settings.backend_dir / "app" / "static"), name="static")
    app.include_router(router, prefix=settings.api_prefix)

    return app


app = create_app()
