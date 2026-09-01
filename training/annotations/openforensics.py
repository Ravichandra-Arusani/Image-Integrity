from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from training.annotations.base import AnnotationInspector


class OpenForensicsCocoInspector(AnnotationInspector):
    """Inspect COCO structure without assigning authenticity labels."""

    def inspect(self, path: Path) -> dict:
        if not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("Annotation JSON must be an existing file smaller than 256 MB.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("images", "annotations", "categories"):
            if not isinstance(payload.get(key), list):
                raise ValueError(f"COCO JSON requires a list named {key}.")
        images = {item.get("id"): item for item in payload["images"] if item.get("id") is not None}
        categories = {item.get("id"): item.get("name") for item in payload["categories"] if item.get("id") is not None}
        per_image = Counter()
        per_category = Counter()
        invalid_bbox = 0
        missing_image_references = 0
        missing_category_references = 0
        for annotation in payload["annotations"]:
            image_id, category_id, bbox = annotation.get("image_id"), annotation.get("category_id"), annotation.get("bbox")
            per_image[image_id] += 1
            per_category[str(category_id)] += 1
            if image_id not in images:
                missing_image_references += 1
            if category_id not in categories:
                missing_category_references += 1
            if not isinstance(bbox, list) or len(bbox) != 4 or any(not isinstance(value, (int, float)) for value in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
                invalid_bbox += 1
        annotation_counts = {"zero": sum(1 for image_id in images if per_image[image_id] == 0), "one": sum(1 for image_id in images if per_image[image_id] == 1), "multiple": sum(1 for image_id in images if per_image[image_id] > 1)}
        return {"report_version": "1.0", "adapter": "openforensics-coco", "annotation_path": path.name, "images": len(images), "annotations": len(payload["annotations"]), "categories": [{"id": key, "name": value, "annotation_count": per_category[str(key)]} for key, value in sorted(categories.items(), key=lambda item: str(item[0]))], "images_by_annotation_count": annotation_counts, "invalid_bbox_count": invalid_bbox, "missing_image_reference_count": missing_image_references, "missing_category_reference_count": missing_category_references, "label_mapping": "not inferred"}
