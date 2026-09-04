from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.annotations.openforensics import (
    DEFAULT_MAX_ANNOTATION_BYTES,
    MAX_ALLOWED_ANNOTATION_BYTES,
    OpenForensicsCocoInspector,
    markdown_report,
)


def test_inspector_reports_categories_and_integrity_without_labels(tmp_path: Path) -> None:
    fixture = {"images": [{"id": 1}, {"id": 1}, {"id": 2}, {"id": 3}], "categories": [{"id": 7, "name": "unknown-category"}], "annotations": [{"id": 10, "image_id": 1, "category_id": 7, "bbox": [1, 2, 10, 12]}, {"id": 10, "image_id": 1, "category_id": 7, "bbox": [0, 0, 0, 3]}, {"id": 12, "image_id": 99, "category_id": 99, "bbox": [1, 1, 2, 2]}]}
    path = tmp_path / "annotations.json"; path.write_text(json.dumps(fixture), encoding="utf-8")
    report = OpenForensicsCocoInspector().inspect(path)
    assert report["categories"] == [{"id": 7, "name": "unknown-category", "annotation_count": 2}]
    assert report["images_by_annotation_count"] == {"zero": 2, "one": 0, "multiple": 1}
    assert report["invalid_bbox_count"] == 1
    assert report["duplicate_image_ids"] == [1]
    assert report["duplicate_annotation_ids"] == [10]
    assert report["missing_image_references"] == [{"annotation_id": 12, "image_id": 99}]
    assert report["unknown_category_references"] == [{"annotation_id": 12, "category_id": 99}]
    assert report["integrity_status"] == "fail"
    assert report["label_mapping"] == "not inferred"
    markdown = markdown_report(report)
    assert "Duplicate image IDs" in markdown and "Unknown category references" in markdown


def test_clean_annotation_integrity_passes(tmp_path: Path) -> None:
    path = tmp_path / "clean.json"; path.write_text(json.dumps({"images": [{"id": 1}], "categories": [{"id": 1, "name": "category"}], "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]}]}), encoding="utf-8")
    report = OpenForensicsCocoInspector().inspect(path)
    assert report["integrity_status"] == "pass"
    assert report["annotation_file_bytes"] == path.stat().st_size
    assert report["max_annotation_bytes"] == DEFAULT_MAX_ANNOTATION_BYTES


def test_inspector_rejects_empty_annotation_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"; path.touch()
    with pytest.raises(ValueError, match="must not be empty"):
        OpenForensicsCocoInspector().inspect(path)


def test_inspector_rejects_oversized_annotation_file_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "oversized.json"; path.write_bytes(b"not-json")
    with pytest.raises(ValueError, match="exceeds the configured maximum size"):
        OpenForensicsCocoInspector(max_annotation_bytes=4).inspect(path)


@pytest.mark.parametrize("max_annotation_bytes", [0, -1, MAX_ALLOWED_ANNOTATION_BYTES + 1])
def test_inspector_rejects_invalid_annotation_size_limits(max_annotation_bytes: int) -> None:
    with pytest.raises(ValueError, match="Maximum annotation size"):
        OpenForensicsCocoInspector(max_annotation_bytes=max_annotation_bytes)


def test_inspector_rejects_invalid_coco_shape(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"; path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="images"):
        OpenForensicsCocoInspector().inspect(path)
