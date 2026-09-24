from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from training.preprocess_openforensics_faces import PreprocessingError, _write_crop, choose_primary, padded_box, validate_annotation_graph


def annotation(annotation_id: int, bbox: list[float]) -> dict[str, object]:
    return {"id": annotation_id, "bbox": bbox}


def test_primary_face_is_largest_then_lowest_id_and_order_independent() -> None:
    candidates = [annotation(8, [0, 0, 10, 10]), annotation(3, [1, 1, 10, 10]), annotation(2, [1, 1, 9, 9])]
    assert choose_primary(candidates)["id"] == 3
    assert choose_primary(list(reversed(candidates)))["id"] == 3


def test_invalid_annotations_and_geometry_fail_closed() -> None:
    with pytest.raises(PreprocessingError) as error:
        choose_primary([annotation(1, [0, 0, 0, 2])])
    assert error.value.code == "no_valid_annotations"
    assert "valid annotation" in str(error.value)
    assert padded_box([10.2, 20.7, 10, 20], 100, 100, 0.15) == (8, 17, 22, 44)
    assert padded_box([0, 0, 10, 10], 20, 20, 0.15) == (0, 0, 12, 12)
    with pytest.raises(PreprocessingError, match="intersect"):
        padded_box([30, 30, 2, 2], 20, 20, 0.15)


def test_annotation_graph_rejects_unknown_mixed_and_duplicate_ids() -> None:
    selected = [{"parent_image_id": "1", "label": "real"}]
    payload = {"images": [{"id": 1}], "annotations": [annotation(1, [0, 0, 2, 2]) | {"image_id": 1, "category_id": 0}]}
    assert len(validate_annotation_graph(payload, selected)["1"]) == 1
    with pytest.raises(PreprocessingError, match="unknown"):
        validate_annotation_graph({"images": [{"id": 1}], "annotations": [annotation(1, [0, 0, 2, 2]) | {"image_id": 1, "category_id": 9}]}, selected)
    with pytest.raises(PreprocessingError, match="duplicate"):
        validate_annotation_graph({"images": [{"id": 1}], "annotations": [annotation(1, [0, 0, 2, 2]) | {"image_id": 1, "category_id": 0}, annotation(1, [0, 0, 2, 2]) | {"image_id": 1, "category_id": 0}]}, selected)


def test_crop_is_lossless_rgb_png_and_cleans_part_files(tmp_path: Path) -> None:
    destination = tmp_path / "crop.png"
    metadata = _write_crop(Image.new("RGBA", (20, 20), "red"), (0, 0, 20, 20), destination)
    with Image.open(destination) as crop:
        assert crop.format == "PNG" and crop.mode == "RGB" and crop.size == (224, 224) and not crop.getexif()
    assert len(metadata["sha256"]) == 64 and len(metadata["pixel_sha256"]) == 64
    assert not list(tmp_path.glob("*.part"))
