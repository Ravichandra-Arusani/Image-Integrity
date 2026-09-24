from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from training import preprocess_openforensics_faces as prep


@pytest.fixture
def pilot(tmp_path: Path) -> dict[str, Path]:
    paths = {key: tmp_path / name for key, name in {
        "selection_csv": "selection.csv", "annotations_json": "annotations.json",
        "images_root": "images", "output_root": "completed", "config_path": "config.yaml",
        "selection_report": "selection.json", "acquisition_report": "acquisition.json",
    }.items()}
    paths["images_root"].mkdir()
    paths["config_path"].write_text(yaml.safe_dump(prep.APPROVED_CONFIG), encoding="utf-8")
    images, annotations, rows, records = [], [], [], []
    for index in range(800):
        source = paths["images_root"] / f"{index}.jpg"
        Image.new("RGB", (8, 10), (index % 256, 50, 100)).save(source)
        label = "real" if index < 400 else "fake"
        images.append({"id": index})
        annotations.append({"id": index, "image_id": index, "category_id": int(label == "fake"), "bbox": [1, 1, 6, 8]})
        rows.append({"parent_image_id": str(index), "label": label, "source_group": f"image:{index}",
                     "face_record_id": f"openforensics-v1.0.0:face:{index}:{index}"})
        records.append({"parent_image_id": str(index), "sha256": prep.sha256_file(source)})
    # Selection sampled the smaller face; the primary-face policy intentionally uses the larger one.
    annotations.append({"id": 9000, "image_id": 0, "category_id": 0, "bbox": [2, 2, 1, 1]})
    rows[0]["face_record_id"] = "openforensics-v1.0.0:face:0:9000"
    paths["annotations_json"].write_text(json.dumps({"images": images, "annotations": annotations}), encoding="utf-8")
    with paths["selection_csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paths["selection_report"].write_text(json.dumps({
        "selection_csv_sha256": prep.sha256_file(paths["selection_csv"]),
        "input_annotation_checksum": {"sha256": prep.sha256_file(paths["annotations_json"])},
    }), encoding="utf-8")
    paths["acquisition_report"].write_text(json.dumps({"status": "pass", "validated": 800, "records": records}), encoding="utf-8")
    return paths


def test_complete_bundle_is_idempotent_and_records_actual_face(pilot: dict[str, Path]) -> None:
    rows, report = prep.preprocess(**pilot)
    assert (report["crops"], report["real"], report["fake"], report["failed"]) == (800, 400, 400, 0)
    assert rows[0]["sample_id"] == "openforensics-v1.0.0:face:0:0"
    assert rows[0]["selected_face_record_id"] == "openforensics-v1.0.0:face:0:9000"
    assert report["primary_face_differs_from_selection"] == 1
    before = {path: (prep.sha256_file(path), path.stat().st_mtime_ns)
              for path in pilot["output_root"].rglob("*") if path.is_file()}
    assert prep.preprocess(**pilot) == (rows, report)
    assert before == {path: (prep.sha256_file(path), path.stat().st_mtime_ns) for path in before}
    assert not list(pilot["output_root"].parent.glob(".completed-*"))
    assert not pilot["output_root"].with_suffix(".lock").exists()
    crop = pilot["output_root"] / rows[0]["crop_relative_path"]
    crop.write_bytes(b"damaged")
    with pytest.raises(prep.PreprocessingError, match="output_drift"):
        prep.preprocess(**pilot)
    assert crop.read_bytes() == b"damaged"  # Never silently repair/overwrite a frozen run.


def test_source_drift_blocks_before_creating_outputs(pilot: dict[str, Path]) -> None:
    (pilot["images_root"] / "0.jpg").write_bytes(b"changed")
    with pytest.raises(prep.PreprocessingError, match="source_drift"):
        prep.preprocess(**pilot)
    assert not pilot["output_root"].exists()


def test_rejected_image_is_reported_without_a_crop(pilot: dict[str, Path]) -> None:
    annotation_payload = json.loads(pilot["annotations_json"].read_text())
    annotation_payload["annotations"][1]["bbox"] = [100, 100, 3, 3]
    pilot["annotations_json"].write_text(json.dumps(annotation_payload))
    sealed = json.loads(pilot["selection_report"].read_text())
    sealed["input_annotation_checksum"]["sha256"] = prep.sha256_file(pilot["annotations_json"])
    pilot["selection_report"].write_text(json.dumps(sealed))
    rows, report = prep.preprocess(**pilot)
    assert report["crops"] == 799 and report["failed"] == 1 and report["real"] == 399
    assert report["rejection_codes"] == {"invalid_bbox": 1}
    assert rows[1]["status"] == "rejected" and rows[1]["crop_relative_path"] == ""
    assert not (pilot["output_root"] / "crops/1.png").exists()


def test_publication_failure_leaves_no_partial_bundle(pilot: dict[str, Path], monkeypatch) -> None:
    def fail_rename(*args):
        raise OSError("simulated directory rename failure")
    monkeypatch.setattr(prep.os, "rename", fail_rename)
    with pytest.raises(prep.PreprocessingError, match="publication_failed"):
        prep.preprocess(**pilot)
    assert not pilot["output_root"].exists()
    assert not list(pilot["output_root"].parent.glob(".completed-*"))
    assert not pilot["output_root"].with_suffix(".lock").exists()


@pytest.mark.parametrize(("key", "value"), [
    ("padding_fraction", 0.2), ("rounding_policy", "nearest"), ("max_input_pixels", -1),
    ("output_size", True), ("unknown_setting", 42), ("dataset_version", "2.0"),
])
def test_policy_drift_fails_closed(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(prep.APPROVED_CONFIG | {key: value}))
    with pytest.raises(prep.PreprocessingError, match="config_mismatch"):
        prep.load_config(path)


def test_padding_cannot_rescue_a_box_outside_the_image() -> None:
    with pytest.raises(prep.PreprocessingError, match="intersect"):
        prep.padded_box([20, 5, 10, 10], 20, 20, 0.15)


def test_crop_strips_embedded_metadata(tmp_path: Path) -> None:
    image = Image.new("RGB", (10, 10), "red")
    image.info["icc_profile"] = b"test profile"
    exif = Image.Exif()
    exif[270] = "private description"
    image.info["exif"] = exif.tobytes()
    output = tmp_path / "crop.png"
    prep._write_crop(image, (0, 0, 10, 10), output)
    with Image.open(output) as result:
        assert result.info == {}


def test_pixel_limit_checked_before_decode(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "image.png"
    Image.new("RGB", (10, 10)).save(path)
    config = prep.APPROVED_CONFIG | {"max_input_pixels": 99}
    with pytest.raises(prep.PreprocessingError, match="pixel limit"):
        prep.load_safe_image(path, config)
