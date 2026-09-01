from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml
from PIL import Image

from training.dataset_pipeline import DatasetError, create_splits, prepare_dataset, read_csv, verify_splits


def make_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 96), color=color).save(path, format="PNG")


def write_config(path: Path) -> None:
    path.write_text(yaml.safe_dump({"schema_version": "1.0", "dataset_id": "synthetic", "dataset_version": "v1", "sources": [{"path_prefix": "real", "label": "real", "source_id": "synthetic-real", "source_group": "{relative_path}", "group_basis": "fixture", "group_quality": "verified", "license_id": "test"}, {"path_prefix": "fake", "label": "fake", "source_id": "synthetic-fake", "source_group": "{relative_path}", "group_basis": "fixture", "group_quality": "verified", "license_id": "test"}]}, sort_keys=False), encoding="utf-8")


def prepared(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "raw"
    for label, colors in {"real": [(10, 20, 30), (40, 50, 60), (70, 80, 90)], "fake": [(100, 20, 30), (130, 50, 60), (160, 80, 90)]}.items():
        for index, color in enumerate(colors): make_image(root / label / f"{index}.png", color)
    make_image(root / "real" / "duplicate.png", (10, 20, 30))
    (root / "fake" / "broken.png").write_bytes(b"not an image")
    config = tmp_path / "config.yaml"; write_config(config)
    output = tmp_path / "manifests"; prepare_dataset(root, config, output)
    return root, output


def test_preparation_is_deterministic_and_reports_invalid_files(tmp_path: Path) -> None:
    _, output = prepared(tmp_path)
    rows = read_csv(output / "dataset.csv")
    assert len(rows) == 6
    assert all(not Path(row["relative_path"]).is_absolute() for row in rows)
    assert len({row["sha256"] for row in rows}) == len(rows)
    assert len(read_csv(output / "errors.csv")) == 1
    assert len(read_csv(output / "duplicates.csv")) == 1


def test_pixel_identical_reencodes_and_unsupported_images_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "raw"; make_image(root / "real" / "one.png", (1, 2, 3))
    image = Image.open(root / "real" / "one.png"); image.save(root / "real" / "reencoded.png", compress_level=9)
    (root / "fake").mkdir(parents=True)
    image.save(root / "fake" / "unsupported.gif", format="GIF")
    for index in range(3): make_image(root / "fake" / f"{index}.png", (20 + index, 30, 40))
    config = tmp_path / "config.yaml"; write_config(config)
    output = tmp_path / "manifests"; prepare_dataset(root, config, output)
    duplicate = read_csv(output / "duplicates.csv")[0]
    assert duplicate["duplicate_kind"] == "pixel-identical-reencode"
    assert "unsupported image format" in read_csv(output / "errors.csv")[0]["reason"]


def test_unresolved_near_duplicates_block_split_creation(tmp_path: Path) -> None:
    _, output = prepared(tmp_path)
    near = output / "near-duplicates.csv"
    with near.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id_a", "image_id_b", "phash_distance", "review_status"]); writer.writeheader()
        rows = read_csv(output / "dataset.csv"); writer.writerow({"image_id_a": rows[0]["image_id"], "image_id_b": rows[1]["image_id"], "phash_distance": "1", "review_status": "unresolved"})
    with pytest.raises(DatasetError, match="Unresolved"):
        create_splits(output / "dataset.csv", near, tmp_path / "blocked", 20260901, "block")


def test_grouped_splits_are_complete_and_isolated(tmp_path: Path) -> None:
    _, output = prepared(tmp_path)
    (output / "near-duplicates.csv").write_text("image_id_a,image_id_b,phash_distance,review_status\n", encoding="utf-8")
    create_splits(output / "dataset.csv", output / "near-duplicates.csv", output, 20260901, "group")
    result = verify_splits(output / "dataset.csv", output)
    assert result["status"] == "PASS"
    assignments = read_csv(output / "split-assignments.csv")
    assert {row["seed"] for row in assignments} == {"20260901"}
    assert len(assignments) == 6
