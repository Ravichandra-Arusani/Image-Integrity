from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from training.dataset_pipeline import (
    MANIFEST_FIELDS,
    NEAR_FIELDS,
    DatasetError,
    create_splits,
    file_sha256,
    near_duplicate_candidates,
    verify_splits,
    write_csv,
)


PILOT_FIELDS = [
    *MANIFEST_FIELDS,
    "parent_image_id",
    "parent_relative_path",
    "parent_sha256",
    "parent_pixel_sha256",
    "crop_relative_path",
]
AUDIT_FIELDS = ["image_id_a", "image_id_b", "scope", "phash_distance", "review_status"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode(path: Path) -> Image.Image:
    with Image.open(path) as source:
        source.verify()
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    return image


def _pixel_sha256(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"sample_id", "parent_image_id", "label", "source_group", "parent_relative_path", "parent_sha256", "crop_relative_path", "crop_sha256", "pixel_sha256", "status"}
    if not rows or not required.issubset(rows[0]):
        raise DatasetError("Crop manifest is missing required preprocessing fields.")
    accepted = [row for row in rows if row["status"] == "success"]
    if len(rows) != 800 or len(accepted) != 800 or Counter(row["label"] for row in accepted) != {"real": 400, "fake": 400}:
        raise DatasetError("Dataset Seal v1 requires exactly 800 successful crops with a 400/400 class balance.")
    if len({row["sample_id"] for row in accepted}) != 800 or len({row["parent_image_id"] for row in accepted}) != 800:
        raise DatasetError("Crop manifest sample or parent identifiers are not unique.")
    return accepted


def _verify_completion(bundle: Path) -> None:
    completion_path = bundle / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    expected = completion.get("artifact_sha256")
    if not isinstance(expected, dict):
        raise DatasetError("Invalid preprocessing completion inventory.")
    actual = {path.relative_to(bundle).as_posix(): _sha256(path) for path in sorted(bundle.rglob("*")) if path.is_file() and path.name != "completion.json"}
    if actual != expected:
        raise DatasetError("Preprocessing completion inventory does not match the sealed crop bundle.")


def _similarity(rows: list[dict[str, str]], field: str, threshold: int, scope: str) -> list[dict[str, str]]:
    candidates = near_duplicate_candidates(rows, threshold)
    return [{"image_id_a": row["image_id_a"], "image_id_b": row["image_id_b"], "scope": scope,
             "phash_distance": row["phash_distance"], "review_status": "conservative_group"}
            for row in candidates]


def _inspect_row(bundle: Path, raw_root: Path, crop: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    crop_path = bundle / crop["crop_relative_path"]
    parent_path = raw_root / crop["parent_relative_path"]
    if not crop_path.is_file() or not parent_path.is_file():
        raise DatasetError(f"Missing crop or parent image for parent {crop['parent_image_id']}.")
    crop_image = _decode(crop_path)
    parent_image = _decode(parent_path)
    if crop_image.size != (224, 224) or crop_image.mode != "RGB":
        raise DatasetError(f"Crop {crop['parent_image_id']} is not a 224x224 RGB image.")
    if _sha256(crop_path) != crop["crop_sha256"] or _pixel_sha256(crop_image) != crop["pixel_sha256"]:
        raise DatasetError(f"Crop checksum mismatch for parent {crop['parent_image_id']}.")
    if _sha256(parent_path) != crop["parent_sha256"]:
        raise DatasetError(f"Parent checksum mismatch for parent {crop['parent_image_id']}.")
    image_id = crop["sample_id"]
    row = {
        "manifest_version": "1.0", "dataset_id": "openforensics", "dataset_version": "pilot-v1",
        "image_id": image_id, "relative_path": crop["crop_relative_path"], "label": crop["label"],
        "source_id": "openforensics-v1.0.0", "source_group": crop["source_group"],
        "group_basis": "unique annotated parent image; near-duplicate graph", "group_quality": "parent-verified",
        "generation_source": "OpenForensics", "sha256": crop["crop_sha256"], "pixel_sha256": crop["pixel_sha256"],
        "phash": str(imagehash.phash(crop_image)), "width": "224", "height": "224", "format": "PNG",
        "file_size_bytes": str(crop_path.stat().st_size), "license_id": "OpenForensics",
        "parent_image_id": crop["parent_image_id"], "parent_relative_path": crop["parent_relative_path"],
        "parent_sha256": crop["parent_sha256"], "parent_pixel_sha256": _pixel_sha256(parent_image),
        "crop_relative_path": crop["crop_relative_path"],
    }
    return row, {"image_id": image_id, "phash": str(imagehash.phash(parent_image))}


def seal(bundle: Path, raw_root: Path, output_dir: Path, report_path: Path, seed: int, threshold: int) -> dict:
    if output_dir.exists() or report_path.exists():
        raise DatasetError("Seal outputs already exist; immutable Dataset Seal v1 artifacts are never overwritten.")
    _verify_completion(bundle)
    crops = _load_manifest(bundle / "manifest.csv")
    with ThreadPoolExecutor(max_workers=8) as executor:
        inspected = list(executor.map(lambda crop: _inspect_row(bundle, raw_root, crop),
                                      sorted(crops, key=lambda row: int(row["parent_image_id"]))))
    dataset_rows = [row for row, _ in inspected]
    parent_rows = [row for _, row in inspected]
    crop_candidates = _similarity(dataset_rows, "phash", threshold, "crop")
    parent_candidates = _similarity(parent_rows, "phash", threshold, "parent")
    audit_rows = sorted(crop_candidates + parent_candidates, key=lambda row: (row["scope"], row["image_id_a"], row["image_id_b"]))
    output_dir.mkdir(parents=True)
    dataset_path = output_dir / "dataset.csv"
    near_path = output_dir / "near-duplicates.csv"
    write_csv(dataset_path, PILOT_FIELDS, dataset_rows)
    write_csv(near_path, NEAR_FIELDS, [{key: row[key] for key in NEAR_FIELDS} for row in audit_rows])
    write_csv(output_dir / "near-duplicate-audit.csv", AUDIT_FIELDS, audit_rows)
    create_splits(dataset_path, near_path, output_dir / "splits", seed, "group")
    split_verification = verify_splits(dataset_path, output_dir / "splits")
    report = {
        "status": "pass", "dataset_seal": "v1", "seed": seed, "near_duplicate_phash_threshold": threshold,
        "preprocessing_manifest_sha256": file_sha256(bundle / "manifest.csv"), "completion_sha256": file_sha256(bundle / "completion.json"),
        "dataset_manifest_sha256": file_sha256(dataset_path), "verified_crops": len(dataset_rows),
        "labels": dict(sorted(Counter(row["label"] for row in dataset_rows).items())),
        "exact_crop_byte_duplicates": len(dataset_rows) - len({row["sha256"] for row in dataset_rows}),
        "exact_crop_pixel_duplicates": len(dataset_rows) - len({row["pixel_sha256"] for row in dataset_rows}),
        "exact_parent_byte_duplicates": len(dataset_rows) - len({row["parent_sha256"] for row in dataset_rows}),
        "exact_parent_pixel_duplicates": len(dataset_rows) - len({row["parent_pixel_sha256"] for row in dataset_rows}),
        "near_duplicate_candidates": {"crop": len(crop_candidates), "parent": len(parent_candidates), "total": len(audit_rows)},
        "near_duplicate_policy": "All candidates are recorded and conservatively grouped; no images are deleted.",
        "split_verification": split_verification,
        "limitations": ["Parent-image grouping prevents known parent overlap but does not prove identity or generator independence.", "Perceptual candidates are based on 64-bit pHash at the recorded threshold; they are conservative grouping evidence, not semantic identity proof."],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify, audit, and freeze OpenForensics pilot Dataset Seal v1.")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--phash-threshold", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(seal(args.bundle, args.raw_root, args.output_dir, args.report, args.seed, args.phash_threshold), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
