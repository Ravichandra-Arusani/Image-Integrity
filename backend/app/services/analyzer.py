from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from backend.app.core.config import Settings
from backend.app.core.errors import NoFaceDetectedError
from backend.app.schemas import AnalysisArtifacts, AnalysisResponse, ImageMetadata
from backend.app.services.face_service import FaceDetector
from backend.app.services.upload_validation import ValidatedImage
from backend.app.services.visualization_service import VisualizationService


class ImageAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.face_detector = FaceDetector()
        self.visualization_service = VisualizationService(settings.generated_dir)
        self._model_session = None
        self._model_input_name = None
        self._model_version = "dev-no-model"
        self._load_model()

    @property
    def model_loaded(self) -> bool:
        return self._model_session is not None

    @property
    def model_version(self) -> str:
        return self._model_version

    def analyze(self, analysis_id: str, validated_image: ValidatedImage) -> AnalysisResponse:
        face_result = self.face_detector.detect_primary_face(validated_image.image)
        if face_result is None:
            raise NoFaceDetectedError(
                "No face detected. Version 1 analyzes one clear primary human face per image."
            )

        face_preview_url = self.visualization_service.save_face_preview(
            analysis_id,
            face_result.face_image,
        )
        frequency_url, frequency_stats = self.visualization_service.save_frequency_panel(
            analysis_id,
            face_result.face_image,
        )

        probability_fake = self._predict_fake_probability(face_result.face_image)
        verdict, confidence = self._map_verdict(probability_fake)
        used_trained_model = self.model_loaded

        limitation_notice = (
            "This result is forensic decision support for academic demonstration only and not legal proof."
        )
        if not used_trained_model:
            limitation_notice += " No trained ONNX model is configured yet, so the verdict remains conservative."

        explanation_notice = (
            "Frequency evidence is generated now. Grad-CAM output is reserved for the final trained spatial model integration."
        )

        return AnalysisResponse(
            analysis_id=analysis_id,
            verdict=verdict,
            confidence=confidence,
            model_probability_fake=probability_fake if used_trained_model else None,
            uncertainty_band=(self.settings.uncertain_lower, self.settings.uncertain_upper),
            metadata=ImageMetadata(
                filename=validated_image.original_filename,
                content_type=validated_image.content_type,
                width=validated_image.width,
                height=validated_image.height,
                file_size=validated_image.file_size,
            ),
            artifacts=AnalysisArtifacts(
                face_preview_url=face_preview_url,
                frequency_visualization_url=frequency_url,
                grad_cam_url=None,
            ),
            model_version=self.model_version,
            model_loaded=self.model_loaded,
            used_trained_model=used_trained_model,
            detector_name=face_result.detector_name,
            face_bbox=face_result.bbox,
            frequency_stats=frequency_stats,
            limitation_notice=limitation_notice,
            explanation_notice=explanation_notice,
            analysis_timestamp=datetime.now(timezone.utc),
        )

    def _load_model(self) -> None:
        if not self.settings.model_path.exists():
            return

        try:
            import onnxruntime as ort  # type: ignore

            session = ort.InferenceSession(
                str(self.settings.model_path),
                providers=["CPUExecutionProvider"],
            )
            self._model_session = session
            self._model_input_name = session.get_inputs()[0].name
            self._model_version = self.settings.model_path.stem
        except Exception:
            self._model_session = None
            self._model_input_name = None

    def _predict_fake_probability(self, face_image) -> float:
        if self._model_session is None or self._model_input_name is None:
            return 0.5

        resized = np.asarray(face_image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        chw = np.transpose(resized, (2, 0, 1))
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        chw = ((chw - mean) / std)[None, ...]
        outputs = self._model_session.run(None, {self._model_input_name: chw})
        values = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if values.size == 1:
            probability_fake = 1.0 / (1.0 + np.exp(-float(values[0])))
        else:
            shifted = values - np.max(values)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps)
            probability_fake = float(probs[min(1, probs.size - 1)])
        return float(np.clip(probability_fake, 0.0, 1.0))

    def _map_verdict(self, probability_fake: float) -> tuple[str, float]:
        if not self.model_loaded:
            return "Uncertain", 0.5

        if self.settings.uncertain_lower <= probability_fake <= self.settings.uncertain_upper:
            return "Uncertain", max(probability_fake, 1.0 - probability_fake)
        if probability_fake > self.settings.uncertain_upper:
            return "Likely AI-Generated/Manipulated", probability_fake
        return "Likely Real", 1.0 - probability_fake

