from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


class VisualizationService:
    def __init__(self, generated_dir: Path) -> None:
        self.generated_dir = generated_dir
        self.generated_dir.mkdir(parents=True, exist_ok=True)

    def save_face_preview(self, analysis_id: str, face_image: Image.Image) -> str:
        target = self.generated_dir / f"{analysis_id}_face.png"
        ImageOps.fit(face_image, (224, 224)).save(target)
        return f"/static/generated/{target.name}"

    def save_frequency_panel(
        self,
        analysis_id: str,
        face_image: Image.Image,
    ) -> tuple[str, dict[str, float]]:
        grayscale = np.asarray(face_image.convert("L"), dtype=np.float32)

        fft = np.fft.fftshift(np.fft.fft2(grayscale))
        fft_magnitude = np.log1p(np.abs(fft))
        fft_image = self._normalize_to_image(fft_magnitude)

        dct_image, dct_high_band_ratio = self._build_dct_view(grayscale)
        panel = self._compose_panel(fft_image, dct_image)

        target = self.generated_dir / f"{analysis_id}_frequency.png"
        panel.save(target)

        stats = {
            "fft_high_band_ratio": round(self._high_band_ratio(fft_magnitude), 4),
            "dct_high_band_ratio": round(dct_high_band_ratio, 4),
        }
        return f"/static/generated/{target.name}", stats

    def _build_dct_view(self, grayscale: np.ndarray) -> tuple[Image.Image, float]:
        try:
            import cv2  # type: ignore

            dct = cv2.dct(grayscale / 255.0)
            magnitude = np.log1p(np.abs(dct))
            return self._normalize_to_image(magnitude), self._high_band_ratio(magnitude)
        except Exception:
            fallback = np.flipud(np.fliplr(np.log1p(grayscale)))
            return self._normalize_to_image(fallback), self._high_band_ratio(fallback)

    def _normalize_to_image(self, values: np.ndarray) -> Image.Image:
        span = values.max() - values.min()
        normalized = np.zeros_like(values) if span == 0 else (values - values.min()) / span
        image = (normalized * 255).astype(np.uint8)
        return Image.fromarray(image).convert("RGB")

    def _compose_panel(self, left: Image.Image, right: Image.Image) -> Image.Image:
        width = left.width + right.width
        height = max(left.height, right.height) + 28
        panel = Image.new("RGB", (width, height), color=(14, 18, 25))
        panel.paste(left, (0, 28))
        panel.paste(right, (left.width, 28))

        draw = ImageDraw.Draw(panel)
        draw.text((12, 8), "FFT", fill=(245, 246, 248))
        draw.text((left.width + 12, 8), "DCT", fill=(245, 246, 248))
        return panel

    def _high_band_ratio(self, values: np.ndarray) -> float:
        rows, cols = values.shape
        center_row, center_col = rows // 2, cols // 2
        yy, xx = np.ogrid[:rows, :cols]
        radius = np.sqrt((yy - center_row) ** 2 + (xx - center_col) ** 2)
        high_band_mask = radius > min(rows, cols) * 0.25
        numerator = float(values[high_band_mask].sum())
        denominator = float(values.sum()) or 1.0
        return numerator / denominator

