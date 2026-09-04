from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from training.annotations.base import AnnotationInspector

MEBIBYTE = 1024 * 1024
GIBIBYTE = 1024 * MEBIBYTE
DEFAULT_MAX_ANNOTATION_BYTES = 640 * MEBIBYTE
MAX_ALLOWED_ANNOTATION_BYTES = GIBIBYTE


class OpenForensicsCocoInspector(AnnotationInspector):
    """Inspect COCO structure without assigning authenticity labels."""

    def __init__(self, max_annotation_bytes: int = DEFAULT_MAX_ANNOTATION_BYTES) -> None:
        if isinstance(max_annotation_bytes, bool) or not isinstance(max_annotation_bytes, int):
            raise ValueError("Maximum annotation size must be a positive integer number of bytes.")
        if max_annotation_bytes <= 0:
            raise ValueError("Maximum annotation size must be greater than zero bytes.")
        if max_annotation_bytes > MAX_ALLOWED_ANNOTATION_BYTES:
            raise ValueError("Maximum annotation size cannot exceed 1 GiB.")
        self.max_annotation_bytes = max_annotation_bytes

    def inspect(self, path: Path) -> dict:
        if not path.is_file():
            raise ValueError("Annotation JSON must be an existing file.")
        annotation_file_bytes = path.stat().st_size
        if annotation_file_bytes == 0:
            raise ValueError("Annotation JSON must not be empty.")
        if annotation_file_bytes > self.max_annotation_bytes:
            raise ValueError(
                "Annotation JSON exceeds the configured maximum size "
                f"({annotation_file_bytes} bytes > {self.max_annotation_bytes} bytes)."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("images", "annotations", "categories"):
            if not isinstance(payload.get(key), list):
                raise ValueError(f"COCO JSON requires a list named {key}.")
        image_ids = [item.get("id") for item in payload["images"] if item.get("id") is not None]
        annotation_ids = [item.get("id") for item in payload["annotations"] if item.get("id") is not None]
        duplicate_image_ids = sorted({item_id for item_id, count in Counter(image_ids).items() if count > 1}, key=str)
        duplicate_annotation_ids = sorted({item_id for item_id, count in Counter(annotation_ids).items() if count > 1}, key=str)
        images = {item.get("id"): item for item in payload["images"] if item.get("id") is not None}
        categories = {item.get("id"): item.get("name") for item in payload["categories"] if item.get("id") is not None}
        per_image = Counter()
        per_category = Counter()
        invalid_bbox = 0
        missing_image_references: list[dict] = []
        unknown_category_references: list[dict] = []
        invalid_bboxes: list[dict] = []
        for annotation in payload["annotations"]:
            image_id, category_id, bbox = annotation.get("image_id"), annotation.get("category_id"), annotation.get("bbox")
            per_image[image_id] += 1
            per_category[str(category_id)] += 1
            if image_id not in images:
                missing_image_references.append({"annotation_id": annotation.get("id"), "image_id": image_id})
            if category_id not in categories:
                unknown_category_references.append({"annotation_id": annotation.get("id"), "category_id": category_id})
            if not isinstance(bbox, list) or len(bbox) != 4 or any(not isinstance(value, (int, float)) for value in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
                invalid_bboxes.append({"annotation_id": annotation.get("id"), "bbox": bbox})
        annotation_counts = {"zero": sum(1 for image_id in images if per_image[image_id] == 0), "one": sum(1 for image_id in images if per_image[image_id] == 1), "multiple": sum(1 for image_id in images if per_image[image_id] > 1)}
        integrity_status = "fail" if any((duplicate_image_ids, duplicate_annotation_ids, missing_image_references, unknown_category_references, invalid_bboxes)) else "pass"
        return {"report_version": "1.0", "adapter": "openforensics-coco", "annotation_path": path.name, "annotation_file_bytes": annotation_file_bytes, "max_annotation_bytes": self.max_annotation_bytes, "images": len(images), "annotations": len(payload["annotations"]), "categories": [{"id": key, "name": value, "annotation_count": per_category[str(key)]} for key, value in sorted(categories.items(), key=lambda item: str(item[0]))], "images_by_annotation_count": annotation_counts, "duplicate_image_ids": duplicate_image_ids, "duplicate_annotation_ids": duplicate_annotation_ids, "invalid_bbox_count": len(invalid_bboxes), "invalid_bboxes": invalid_bboxes, "missing_image_reference_count": len(missing_image_references), "missing_image_references": missing_image_references, "unknown_category_references": unknown_category_references, "integrity_status": integrity_status, "label_mapping": "not inferred"}


def markdown_report(report: dict) -> str:
    lines = ["# OpenForensics Annotation Inspection", "", f"- Annotation file: {report['annotation_path']}", f"- Annotation file size: {report['annotation_file_bytes']} bytes", f"- Configured maximum size: {report['max_annotation_bytes']} bytes", f"- Images: {report['images']}", f"- Annotations: {report['annotations']}", f"- Integrity status: **{report['integrity_status']}**", f"- Label mapping: {report['label_mapping']}", "", "## Categories", ""]
    lines.extend(f"- `{item['id']}`: {item['name']} ({item['annotation_count']} annotations)" for item in report["categories"])
    lines.extend(["", "## Integrity Findings", "", f"- Duplicate image IDs: {report['duplicate_image_ids']}", f"- Duplicate annotation IDs: {report['duplicate_annotation_ids']}", f"- Missing image references: {report['missing_image_references']}", f"- Unknown category references: {report['unknown_category_references']}", f"- Invalid bounding boxes: {report['invalid_bboxes']}"])
    return "\n".join(lines) + "\n"
