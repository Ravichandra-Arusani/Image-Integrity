from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from training.acquire_openforensics_pilot import AcquisitionError, _destination, validate_jpeg, verify_sealed_inputs


def test_validate_jpeg_and_destination_are_safe(tmp_path: Path) -> None:
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (3, 2), "white").save(image_path, format="JPEG")
    metadata = validate_jpeg(image_path)
    assert metadata["format"] == "JPEG" and metadata["width"] == 3 and len(metadata["sha256"]) == 64
    assert _destination(tmp_path, {"parent_image_id": "42"}).relative_to(tmp_path).as_posix() == "pilot-images/42.jpg"
    with pytest.raises(AcquisitionError, match="parent"):
        _destination(tmp_path, {"parent_image_id": "../42"})
    (tmp_path / "bad.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(AcquisitionError, match="decoded"):
        validate_jpeg(tmp_path / "bad.jpg")


def test_sealed_inputs_require_matching_hashes_and_exact_coverage(tmp_path: Path) -> None:
    selection_csv, map_csv = tmp_path / "selection.csv", tmp_path / "map.csv"
    selection_fields = ["parent_image_id", "file_name", "label"]
    map_fields = selection_fields + ["archive_name", "archive_size_bytes", "archive_md5", "member_name", "compressed_size", "uncompressed_size", "crc32", "mapping_basis", "mapping_status"]
    selection_rows = [{"parent_image_id": str(index), "file_name": f"Images/Train/{index}.jpg", "label": "real" if index < 400 else "fake"} for index in range(800)]
    with selection_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=selection_fields); writer.writeheader(); writer.writerows(selection_rows)
    with map_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=map_fields); writer.writeheader()
        for row in selection_rows:
            writer.writerow(row | {"archive_name": "Train_part_1.zip", "archive_size_bytes": "4468028251", "archive_md5": "3fce7b51718c506135ec118d439e3522", "member_name": row["file_name"].removeprefix("Images/"), "compressed_size": "1", "uncompressed_size": "1", "crc32": "00000000", "mapping_basis": "remote-zip-central-directory", "mapping_status": "mapped"})
    selection_report, map_report = tmp_path / "selection.json", tmp_path / "map.json"
    selection_report.write_text(json.dumps({"selection_csv_sha256": hashlib.sha256(selection_csv.read_bytes()).hexdigest()}), encoding="utf-8")
    map_report.write_text(json.dumps({"map_csv_sha256": hashlib.sha256(map_csv.read_bytes()).hexdigest(), "mapping_status": "pass", "mapped_records": 800}), encoding="utf-8")
    config = Path(__file__).parents[1] / "configs" / "dataset-v1.yaml"
    assert len(verify_sealed_inputs(selection_csv, selection_report, map_csv, map_report, config)) == 800
    map_report.write_text(json.dumps({"map_csv_sha256": "wrong", "mapping_status": "pass", "mapped_records": 800}), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="checksum"):
        verify_sealed_inputs(selection_csv, selection_report, map_csv, map_report, config)
