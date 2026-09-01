from __future__ import annotations

from io import BytesIO

from PIL import Image


def build_png_bytes() -> bytes:
    image = Image.new("RGB", (256, 256), color=(120, 90, 210))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_rejects_wrong_extension(client) -> None:
    files = {"file": ("sample.gif", build_png_bytes(), "image/png")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 400
    assert "Only JPG, JPEG, and PNG" in response.json()["detail"]


def test_rejects_magic_byte_mismatch(client) -> None:
    files = {"file": ("sample.png", b"not-a-real-image", "image/png")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 400
    assert "contents do not match" in response.json()["detail"]

