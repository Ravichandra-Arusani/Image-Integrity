from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

import imagehash
from PIL import Image, ImageOps

from training.train import REPO_ROOT, SPLITS, TrainingError, file_sha256

OPENFORENSICS_TEST_SPLIT_SHA256 = "c4ce0530dbf38a65ff116be4545f8b938e238f69704495904d9eb6573b5cf93b"
EXTERNAL_TEST_CSV_SHA256 = "6a8d79f23f80f64950852ebab60e7b43aba29972d849613cbf1bcad9f98907ff"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reference_fingerprints() -> tuple[set[str], set[str], list[int]]:
    byte_hashes: set[str] = set()
    pixel_hashes: set[str] = set()
    phashes: list[int] = []
    expected_hashes = {**{name: spec["sha256"] for name, spec in SPLITS.items()}, "test": OPENFORENSICS_TEST_SPLIT_SHA256}
    split_dir = REPO_ROOT / "data" / "manifests" / "openforensics-pilot-v1-seal" / "splits"
    for split, expected in expected_hashes.items():
        path = split_dir / f"{split}.csv"
        if file_sha256(path) != expected:
            raise TrainingError(f"OpenForensics {split} manifest checksum mismatch: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                byte_hashes.update((row["sha256"], row["parent_sha256"]))
                pixel_hashes.update((row["pixel_sha256"], row["parent_pixel_sha256"]))
                phashes.append(int(row["phash"], 16))
    return byte_hashes, pixel_hashes, phashes


def image_fingerprints(path: Path) -> tuple[str, str, int, tuple[int, int], str]:
    data = path.read_bytes()
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
        size, image_format = image.size, source.format or path.suffix.lstrip(".").upper()
        pixel_sha = sha256_bytes(image.tobytes())
        perceptual_hash = int(str(imagehash.phash(image)), 16)
    return sha256_bytes(data), pixel_sha, perceptual_hash, size, image_format


def distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def build(dataset_root: Path, labels_csv: Path, output_dir: Path, per_class: int, seed: int,
          phash_threshold: int, archive_path: Path | None) -> dict:
    if output_dir.exists():
        raise TrainingError(f"Output directory already exists; choose a fresh path: {output_dir}")
    if not 1 <= per_class <= 1000:
        raise TrainingError("per-class sample size must be between 1 and 1000.")
    if not 0 <= phash_threshold <= 64:
        raise TrainingError("pHash threshold must be between 0 and 64.")

    if file_sha256(labels_csv) != EXTERNAL_TEST_CSV_SHA256:
        raise TrainingError("External test.csv checksum mismatch; this script expects the supplied archive's test manifest.")
    candidates: dict[str, list[dict]] = {"real": [], "fake": []}
    with labels_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label_str", "label", "id"}
        if not required.issubset(reader.fieldnames or []):
            raise TrainingError(f"test.csv is missing expected fields: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            label, label_int = row["label_str"].strip().lower(), row["label"].strip()
            if label not in candidates or label_int != ("1" if label == "real" else "0"):
                raise TrainingError(f"Unexpected external label mapping: {row}")
            relative = PurePosixPath(row["path"])
            if len(relative.parts) != 3 or relative.parts[0] != "test" or relative.parts[1] != label or Path(relative.name).suffix.lower() not in IMAGE_SUFFIXES:
                raise TrainingError(f"Unexpected test path/label mapping: {row['path']} / {label}")
            source_path = dataset_root.joinpath(*relative.parts)
            if not source_path.is_file():
                raise TrainingError(f"CSV image is missing: {source_path}")
            candidates[label].append({"id": row["id"], "label": label, "path": relative.as_posix(), "source_path": source_path})
    pool_counts = {label: len(items) for label, items in candidates.items()}
    if pool_counts != {"real": 10000, "fake": 10000}:
        raise TrainingError(f"Expected 10,000 records per label in supplied test.csv; found {pool_counts}.")

    pilot_bytes, pilot_pixels, pilot_phashes = reference_fingerprints()
    selected: list[dict] = []
    selected_bytes: set[str] = set()
    selected_pixels: set[str] = set()
    selected_phashes: list[int] = []
    excluded = Counter()
    inspected = Counter()
    dimensions = Counter()
    formats = Counter()

    for label in ("real", "fake"):
        ranked = sorted(
            candidates[label],
            key=lambda item: hashlib.sha256(f"ext-eval-v1|{seed}|{label}|{item['path']}".encode("utf-8")).digest(),
        )
        label_count = 0
        for item in ranked:
            inspected[label] += 1
            byte_sha, pixel_sha, phash_value, size, image_format = image_fingerprints(item["source_path"])
            if byte_sha in pilot_bytes or byte_sha in selected_bytes:
                excluded["exact_byte_duplicate"] += 1
                continue
            if pixel_sha in pilot_pixels or pixel_sha in selected_pixels:
                excluded["exact_pixel_duplicate"] += 1
                continue
            if any(distance(phash_value, known) <= phash_threshold for known in pilot_phashes):
                excluded["phash_near_duplicate_of_openforensics"] += 1
                continue
            if any(distance(phash_value, known) <= phash_threshold for known in selected_phashes):
                excluded["phash_near_duplicate_within_external_sample"] += 1
                continue
            selected.append({
                "sample_id": f"{label}:{item['id']}", "label": label, "source_id": item["id"],
                "relative_path": item["path"], "sha256": byte_sha, "pixel_sha256": pixel_sha,
                "phash": f"{phash_value:016x}", "width": size[0], "height": size[1], "format": image_format,
            })
            selected_bytes.add(byte_sha)
            selected_pixels.add(pixel_sha)
            selected_phashes.append(phash_value)
            dimensions[f"{size[0]}x{size[1]}"] += 1
            formats[image_format] += 1
            label_count += 1
            if label_count == per_class:
                break
        if label_count != per_class:
            raise TrainingError(f"Could select only {label_count}/{per_class} unique {label} samples after duplicate screening.")

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "manifest.csv"
    fields = ("sample_id", "label", "source_id", "relative_path", "sha256", "pixel_sha256", "phash", "width", "height", "format")
    with manifest_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    archive_sha = file_sha256(archive_path) if archive_path else None
    report = {
        "dataset": "user-supplied real_vs_fake archive; external test split",
        "archive_path": str(archive_path) if archive_path else None,
        "archive_sha256": archive_sha,
        "dataset_root": str(dataset_root),
        "labels_csv": str(labels_csv),
        "labels_csv_sha256": EXTERNAL_TEST_CSV_SHA256,
        "openforensics_reference": "Dataset Seal v1; train, validation, and test manifest hashes verified",
        "selection_method": "stratified SHA-256 ranking of test.csv paths; exact byte/pixel hashes checked against OpenForensics parent and crop references; 64-bit pHash distance checked against sealed OpenForensics crop pHashes and already-selected external images",
        "seed": seed,
        "phash_threshold": phash_threshold,
        "pool_counts": pool_counts,
        "inspected_until_quota": dict(inspected),
        "selected_counts": dict(Counter(row["label"] for row in selected)),
        "selected_samples": len(selected),
        "excluded_candidates": dict(excluded),
        "selected_dimensions": dict(dimensions),
        "selected_formats": dict(formats),
        "identity_independence": "Not established; archive metadata contains no verified identity groups.",
        "manifest_file": manifest_path.name,
        "manifest_sha256": file_sha256(manifest_path),
    }
    report_path = output_dir / "selection-report.json"
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a balanced, duplicate-screened ext-eval-v1 sample from the supplied external test split.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Folder containing test/real and test/fake, normally the extracted real-vs-fake directory.")
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "manifests" / "ext-eval-v1")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--per-class", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--phash-threshold", type=int, default=6)
    args = parser.parse_args()
    try:
        result = build(args.dataset_root.resolve(), args.labels_csv.resolve(), args.output_dir.resolve(), args.per_class, args.seed, args.phash_threshold, args.archive.resolve() if args.archive else None)
    except (OSError, RuntimeError, TrainingError, ValueError) as exc:
        parser.exit(1, f"External evaluation sample build stopped: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
