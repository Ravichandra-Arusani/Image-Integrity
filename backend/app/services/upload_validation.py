from __future__ import annotations

import io
import secrets
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageOps

from backend.app.core.config import Settings
from backend.app.core.errors import InvalidUploadError


MAGIC_BY_EXTENSION = {
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
}


@dataclass(slots=True)
class ValidatedImage:
    original_filename: str
    sanitized_filename: str
    content_type: str
    extension: str
    image_bytes: bytes
    image: Image.Image
    width: int
    height: int
    file_size: int


async def validate_upload(upload: UploadFile, settings: Settings) -> ValidatedImage:
    if not upload.filename:
        raise InvalidUploadError("The uploaded file is missing a filename.")

    extension = Path(upload.filename).suffix.lower()
    if extension not in settings.allowed_extensions:
        raise InvalidUploadError("Only JPG, JPEG, and PNG files are supported.")

    if upload.content_type and upload.content_type not in settings.allowed_mime_types:
        raise InvalidUploadError("The uploaded file MIME type is not allowed.")

    image_bytes = await upload.read()
    file_size = len(image_bytes)
    if file_size == 0:
        raise InvalidUploadError("The uploaded file is empty.")

    if file_size > settings.max_upload_size_bytes:
        raise InvalidUploadError("The uploaded file exceeds the configured size limit.")

    expected_magic = MAGIC_BY_EXTENSION[extension]
    if not any(image_bytes.startswith(signature) for signature in expected_magic):
        raise InvalidUploadError("The file contents do not match the provided image extension.")

    try:
        decoded = Image.open(io.BytesIO(image_bytes))
        width, height = decoded.size
        if width < settings.min_dimension or height < settings.min_dimension:
            raise InvalidUploadError("The uploaded image is too small for reliable analysis.")
        if width > settings.max_dimension or height > settings.max_dimension:
            raise InvalidUploadError("The uploaded image dimensions exceed the supported range.")
        if width * height > settings.max_pixels:
            raise InvalidUploadError("The uploaded image exceeds the 40-megapixel safety limit.")
        decoded.verify()
        decoded = Image.open(io.BytesIO(image_bytes))
        decoded = ImageOps.exif_transpose(decoded).convert("RGB")
    except InvalidUploadError:
        raise
    except Exception as exc:  # pragma: no cover - Pillow exception types vary
        raise InvalidUploadError("The uploaded file could not be decoded as a valid image.") from exc

    width, height = decoded.size
    sanitized_filename = f"{secrets.token_hex(16)}{extension}"
    return ValidatedImage(
        original_filename=upload.filename,
        sanitized_filename=sanitized_filename,
        content_type=upload.content_type or "application/octet-stream",
        extension=extension,
        image_bytes=image_bytes,
        image=decoded,
        width=width,
        height=height,
        file_size=file_size,
    )

