from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(slots=True)
class FaceDetectionResult:
    detector_name: str
    bbox: tuple[int, int, int, int]
    face_image: Image.Image


class FaceDetector:
    def __init__(self) -> None:
        self._cascade = None
        self._detector_name = "opencv-haarcascade"
        try:
            import cv2  # type: ignore

            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                self._detector_name = "unavailable"
            else:
                self._cascade = cascade
        except Exception:
            self._detector_name = "unavailable"

    def detect_primary_face(self, image: Image.Image) -> FaceDetectionResult | None:
        if self._cascade is None:
            return None

        import cv2  # type: ignore

        frame = np.asarray(image)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        detections = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48),
        )
        if len(detections) == 0:
            return None

        x, y, w, h = max(detections, key=lambda box: int(box[2]) * int(box[3]))
        margin_x = int(w * 0.18)
        margin_y = int(h * 0.18)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(frame.shape[1], x + w + margin_x)
        y2 = min(frame.shape[0], y + h + margin_y)
        face_image = image.crop((x1, y1, x2, y2)).resize((224, 224))
        return FaceDetectionResult(
            detector_name=self._detector_name,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            face_image=face_image,
        )

