from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from training.openforensics_selection import SelectionError, select_openforensics_faces


def write_config(path: Path, *, seed: int = 20260901, target: int = 2) -> None:
    path.write_text(yaml.safe_dump({
        "schema_version": "1.0", "dataset_id": "openforensics", "dataset_version": "1.0.0",
        "license_id": "CC-BY-NC-SA-4.0", "access_date": "2026-09-04",
        "annotation": {"file_name": "Train_poly.json", "partition": "Train", "md5": "fixture", "sha256": ""},
        "label_mapping": {"0": "real", "1": "fake"},
        "pilot": {"seed": seed, "target_per_label": target, "single_annotation_parent_only": False, "prefer_single_annotation_parents": True, "exclude_mixed_label_parents": True},
    }, sort_keys=False), encoding="utf-8")


def write_annotations(path: Path, *, real: int = 5, fake: int = 5, shuffled: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    annotations = []
    for image_id in range(real + fake):
        images.append({"id": image_id, "file_name": f"Images/Train/{image_id:03d}.jpg"})
        annotations.append({"id": 100 + image_id, "image_id": image_id, "category_id": 0 if image_id < real else 1, "bbox": [1, 2, 20, 21]})
    if shuffled:
        images.reverse(); annotations.reverse()
    path.write_text(json.dumps({"images": images, "categories": [{"id": 0, "name": "Real"}, {"id": 1, "name": "Fake"}], "annotations": annotations}), encoding="utf-8")


def prepared(tmp_path: Path, **annotation_kwargs: object) -> tuple[Path, Path, Path, Path, Path]:
    annotations = tmp_path / "Train_poly.json"; write_annotations(annotations, **annotation_kwargs)
    config = tmp_path / "config.yaml"; write_config(config)
    config_data = yaml.safe_load(config.read_text(encoding="utf-8")); config_data["annotation"]["sha256"] = hashlib.sha256(annotations.read_bytes()).hexdigest()
    config.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
    return annotations, config, tmp_path / "selection.csv", tmp_path / "report.json", tmp_path / "report.md"


def run_prepared(paths: tuple[Path, Path, Path, Path, Path]) -> dict:
    return select_openforensics_faces(*paths)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_official_mapping_balanced_rows_and_schema(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    report = run_prepared(paths)
    rows = read_csv(paths[2])
    assert len(rows) == 4
    assert {row["category_id"]: row["label"] for row in rows} == {"0": "real", "1": "fake"}
    assert report["selected_counts"] == {"fake": 2, "real": 2}
    assert len({row["parent_image_id"] for row in rows}) == 4
    assert all(float(row["bbox_width"]) > 0 and float(row["bbox_height"]) > 0 for row in rows)
    schema = json.loads((Path(__file__).parents[1] / "schemas" / "openforensics-pilot-selection-v1.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    assert not [error for row in rows for error in validator.iter_errors(row)]
    assert all(row["generation_source"] == "" for row in rows)


def test_unknown_category_parent_is_excluded(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8")); payload["annotations"][0]["category_id"] = 9
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_prepared(paths)
    assert report["unknown_category_parent_count"] == 1
    assert "0" not in {row["parent_image_id"] for row in read_csv(paths[2])}


def test_selection_is_deterministic_for_shuffled_input_and_same_rerun(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    report = run_prepared(paths)
    first = paths[2].read_bytes()
    assert run_prepared(paths) == report
    assert paths[2].read_bytes() == first
    shuffled = prepared(tmp_path / "shuffled", shuffled=True)
    shuffled_report = run_prepared(shuffled)
    assert shuffled[2].read_bytes() == first
    assert shuffled_report["selection_csv_sha256"] == report["selection_csv_sha256"]


def test_different_seed_changes_selection(tmp_path: Path) -> None:
    first = prepared(tmp_path / "first"); run_prepared(first)
    second = prepared(tmp_path / "second")
    config = yaml.safe_load(second[1].read_text(encoding="utf-8")); config["pilot"]["seed"] = 20260902
    second[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run_prepared(second)
    assert first[2].read_bytes() != second[2].read_bytes()


@pytest.mark.parametrize(("real", "fake", "message"), [(1, 5, "real=1"), (5, 1, "fake=1")])
def test_insufficient_label_quota_reports_actual_eligible_counts(tmp_path: Path, real: int, fake: int, message: str) -> None:
    paths = prepared(tmp_path, real=real, fake=fake)
    with pytest.raises(SelectionError, match=message):
        run_prepared(paths)
    assert not paths[2].exists()


def test_label_pure_multiface_parents_are_allowed_and_invalid_parents_are_excluded(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["annotations"].append({"id": 999, "image_id": 0, "category_id": 0, "bbox": [1, 2, 3, 4]})
    payload["annotations"][1]["bbox"] = [1, 2, 0, 4]
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest(); config["pilot"]["target_per_label"] = 4
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_prepared(paths)
    rows = read_csv(paths[2])
    assert report["eligible_label_pure_parent_counts"]["real"] == 4
    assert report["invalid_parent_count"] == 1
    assert "0" in {row["parent_image_id"] for row in rows}
    assert "1" not in {row["parent_image_id"] for row in rows}


def test_mixed_label_parents_are_excluded(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["annotations"].append({"id": 999, "image_id": 0, "category_id": 1, "bbox": [1, 2, 3, 4]})
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_prepared(paths)
    assert report["mixed_label_parent_count"] == 1
    assert "0" not in {row["parent_image_id"] for row in read_csv(paths[2])}


def test_face_choice_and_single_face_preference_are_deterministic(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["annotations"].append({"id": 999, "image_id": 0, "category_id": 0, "bbox": [9, 9, 3, 4]})
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest(); config["pilot"]["target_per_label"] = 4
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_prepared(paths)
    assert report["selected_parent_complexity_by_label"]["real"]["1"] == 4
    assert "0" not in {row["parent_image_id"] for row in read_csv(paths[2]) if row["label"] == "real"}
    config["pilot"]["target_per_label"] = 5; config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    alternate = (paths[0], paths[1], tmp_path / "alternate.csv", tmp_path / "alternate.json", tmp_path / "alternate.md")
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run_prepared(alternate)
    selected = next(row for row in read_csv(alternate[2]) if row["parent_image_id"] == "0")
    expected = min((100, 999), key=lambda annotation_id: hashlib.sha256(f"20260901|openforensics-v1.0.0|face-choice|0|{annotation_id}".encode()).hexdigest())
    assert selected["annotation_id"] == str(expected)


def test_fake_complexity_matches_real_and_shortages_redistribute_deterministically(tmp_path: Path) -> None:
    paths = prepared(tmp_path, real=2, fake=2)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["annotations"].extend([
        {"id": 900, "image_id": 0, "category_id": 0, "bbox": [1, 2, 3, 4]},
        {"id": 901, "image_id": 1, "category_id": 0, "bbox": [1, 2, 3, 4]},
        {"id": 902, "image_id": 2, "category_id": 1, "bbox": [1, 2, 3, 4]},
        {"id": 903, "image_id": 2, "category_id": 1, "bbox": [1, 2, 3, 4]},
        {"id": 904, "image_id": 3, "category_id": 1, "bbox": [1, 2, 3, 4]},
        {"id": 905, "image_id": 3, "category_id": 1, "bbox": [1, 2, 3, 4]},
    ])
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_prepared(paths)
    assert report["requested_complexity_distribution"] == {"1": 0, "2": 2, "3": 0, "4+": 0}
    assert report["achieved_fake_complexity_distribution"] == {"1": 0, "2": 0, "3": 2, "4+": 0}
    assert report["bucket_redistributions"] == [{"requested_bucket": "2", "selected_bucket": "3", "count": 2}]


@pytest.mark.parametrize("file_name", ["/tmp/image.jpg", "C:\\images\\image.jpg", "Images/../image.jpg"])
def test_absolute_and_path_traversal_file_names_are_rejected(tmp_path: Path, file_name: str) -> None:
    paths = prepared(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8")); payload["images"][0]["file_name"] = file_name
    paths[0].write_text(json.dumps(payload), encoding="utf-8")
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["annotation"]["sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(SelectionError, match="safe relative path"):
        run_prepared(paths)


def test_immutable_outputs_and_report_totals_agree_with_csv(tmp_path: Path) -> None:
    paths = prepared(tmp_path)
    report = run_prepared(paths)
    rows = read_csv(paths[2])
    assert hashlib.sha256(paths[2].read_bytes()).hexdigest() == report["selection_csv_sha256"]
    assert {label: sum(row["label"] == label for row in rows) for label in ("real", "fake")} == report["selected_counts"]
    config = yaml.safe_load(paths[1].read_text(encoding="utf-8")); config["pilot"]["seed"] = 20260902
    paths[1].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(SelectionError, match="immutable"):
        run_prepared(paths)
