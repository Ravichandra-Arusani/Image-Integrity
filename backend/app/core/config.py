from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    api_prefix: str
    max_upload_size_bytes: int
    allowed_extensions: tuple[str, ...]
    allowed_mime_types: tuple[str, ...]
    min_dimension: int
    max_dimension: int
    max_pixels: int
    uncertain_lower: float
    uncertain_upper: float
    allowed_origins: tuple[str, ...]
    root_dir: Path
    backend_dir: Path
    database_path: Path
    generated_dir: Path
    model_path: Path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    root_dir = Path(__file__).resolve().parents[3]
    backend_dir = root_dir / "backend"
    database_path = root_dir / os.getenv(
        "IMAGE_INTEGRITY_DATABASE_PATH",
        "backend/data/image_integrity.db",
    )
    generated_dir = backend_dir / "app" / "static" / "generated"
    model_path = root_dir / os.getenv(
        "IMAGE_INTEGRITY_MODEL_PATH",
        "models/imageintegrity_v1.onnx",
    )
    origins = os.getenv(
        "IMAGE_INTEGRITY_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return Settings(
        app_name="ImageIntegrity API",
        app_version=os.getenv("IMAGE_INTEGRITY_APP_VERSION", "0.1.0"),
        api_prefix="/api",
        max_upload_size_bytes=int(
            float(os.getenv("IMAGE_INTEGRITY_MAX_UPLOAD_SIZE_MB", "10")) * 1024 * 1024
        ),
        allowed_extensions=(".jpg", ".jpeg", ".png"),
        allowed_mime_types=("image/jpeg", "image/png"),
        min_dimension=64,
        max_dimension=8192,
        max_pixels=40_000_000,
        uncertain_lower=float(os.getenv("IMAGE_INTEGRITY_UNCERTAIN_LOWER", "0.40")),
        uncertain_upper=float(os.getenv("IMAGE_INTEGRITY_UNCERTAIN_UPPER", "0.60")),
        allowed_origins=tuple(origin.strip() for origin in origins.split(",") if origin.strip()),
        root_dir=root_dir,
        backend_dir=backend_dir,
        database_path=database_path,
        generated_dir=generated_dir,
        model_path=model_path,
    )

