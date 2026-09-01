from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from backend.app.schemas import FeedbackRequest


@dataclass(slots=True)
class AnalysisRecord:
    analysis_id: str
    filename: str
    verdict: str
    confidence: float
    model_version: str
    analysis_timestamp: str
    face_detected: bool
    raw_result_json: str


class AnalysisRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row

    def initialize(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    analysis_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    analysis_timestamp TEXT NOT NULL,
                    face_detected INTEGER NOT NULL,
                    raw_result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    notes TEXT,
                    consent_to_retrain INTEGER NOT NULL,
                    provenance TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES analysis_history(analysis_id)
                );
                """
            )
            self._connection.commit()

    def insert_analysis(self, response_payload: dict) -> None:
        record = AnalysisRecord(
            analysis_id=response_payload["analysis_id"],
            filename=response_payload["metadata"]["filename"],
            verdict=response_payload["verdict"],
            confidence=response_payload["confidence"],
            model_version=response_payload["model_version"],
            analysis_timestamp=response_payload["analysis_timestamp"],
            face_detected=response_payload["face_bbox"] is not None,
            raw_result_json=json.dumps(response_payload),
        )
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO analysis_history (
                    analysis_id,
                    filename,
                    verdict,
                    confidence,
                    model_version,
                    analysis_timestamp,
                    face_detected,
                    raw_result_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.analysis_id,
                    record.filename,
                    record.verdict,
                    record.confidence,
                    record.model_version,
                    record.analysis_timestamp,
                    int(record.face_detected),
                    record.raw_result_json,
                    created_at,
                ),
            )
            self._connection.commit()

    def list_analyses(self, limit: int = 25) -> list[dict]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT analysis_id, filename, verdict, confidence, model_version,
                       analysis_timestamp, face_detected
                FROM analysis_history
                ORDER BY analysis_timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def insert_feedback(self, feedback: FeedbackRequest) -> tuple[str, str]:
        feedback_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO feedback (
                    feedback_id,
                    analysis_id,
                    label,
                    notes,
                    consent_to_retrain,
                    provenance,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    feedback_id,
                    feedback.analysis_id,
                    feedback.label,
                    feedback.notes,
                    int(feedback.consent_to_retrain),
                    feedback.provenance,
                    created_at,
                ),
            )
            self._connection.commit()
        return feedback_id, created_at

