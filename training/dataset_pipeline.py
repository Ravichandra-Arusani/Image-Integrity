from __future__ import annotations

import csv
import hashlib
import json
import random
import uuid
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import imagehash
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

MANIFEST_VERSION = "1.0"
SCRIPT_VERSION = "sprint3-v1"
MAX_DIMENSION = 8192
MAX_PIXELS = 40_000_000
MANIFEST_FIELDS = ["manifest_version", "dataset_id", "dataset_version", "image_id", "relative_path", "label", "source_id", "source_group", "group_basis", "group_quality", "generation_source", "sha256", "pixel_sha256", "phash", "width", "height", "format", "file_size_bytes", "license_id"]
ASSIGNMENT_FIELDS = ["image_id", "split", "effective_group_id", "seed", "manifest_sha256"]


class DatasetError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise DatasetError("Path escapes the dataset root.") from exc


def load_config(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    required = {"schema_version", "dataset_id", "dataset_version", "sources"}
    if config.get("schema_version") != MANIFEST_VERSION or not required.issubset(config):
        raise DatasetError("Source configuration must conform to source-config-v1.")
    if not isinstance(config["sources"], list) or not config["sources"]:
        raise DatasetError("Source configuration needs at least one source entry.")
    required_source = {"path_prefix", "label", "source_id", "source_group", "group_basis", "group_quality", "license_id"}
    for source in config["sources"]:
        if not required_source.issubset(source) or source["label"] not in {"real", "fake"}:
            raise DatasetError("Each source needs valid label and provenance/group fields.")
    return config


def _source_for(relative_path: str, sources: list[dict]) -> dict | None:
    for source in sources:
        prefix = source["path_prefix"].strip("/")
        if relative_path == prefix or relative_path.startswith(prefix + "/"):
            return source
    return None


def _decode(path: Path) -> tuple[Image.Image, str]:
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    try:
        with Image.open(path) as initial:
            image_format = initial.format or "UNKNOWN"
            if image_format not in {"JPEG", "PNG"}:
                raise DatasetError("unsupported image format")
            initial.verify()
        with Image.open(path) as reopened:
            normalized = ImageOps.exif_transpose(reopened).convert("RGB")
            normalized.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DatasetError(f"image decode failed: {exc}") from exc
    width, height = normalized.size
    if width < 1 or height < 1 or width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise DatasetError("image dimensions are outside the supported safety limits")
    return normalized, image_format


def _pixel_hash(image: Image.Image) -> str:
    payload = f"{image.width}x{image.height}:".encode("ascii") + image.tobytes()
    return hashlib.sha256(payload).hexdigest()


def prepare_dataset(dataset_root: Path, config_path: Path, output_dir: Path) -> dict:
    root = dataset_root.resolve()
    if not root.is_dir():
        raise DatasetError("Dataset root does not exist or is not a directory.")
    config = load_config(config_path)
    rows: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().lower()):
        if path.is_dir():
            continue
        if path.is_symlink():
            errors.append({"relative_path": path.relative_to(root).as_posix(), "reason": "symlink files are not allowed"})
            continue
        relative = _safe_relative(root, path)
        source = _source_for(relative, config["sources"])
        if source is None:
            errors.append({"relative_path": relative, "reason": "no source configuration matched"})
            continue
        try:
            image, image_format = _decode(path)
            raw_hash = sha256_file(path)
            pixel_hash = _pixel_hash(image)
            rows.append({"manifest_version": MANIFEST_VERSION, "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"], "image_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{config['dataset_id']}|{relative}")), "relative_path": relative, "label": source["label"], "source_id": source["source_id"], "source_group": source["source_group"].replace("{relative_path}", relative), "group_basis": source["group_basis"], "group_quality": source["group_quality"], "generation_source": source.get("generation_source", ""), "sha256": raw_hash, "pixel_sha256": pixel_hash, "phash": str(imagehash.phash(image)), "width": str(image.width), "height": str(image.height), "format": image_format, "file_size_bytes": str(path.stat().st_size), "license_id": source["license_id"]})
        except (DatasetError, OSError) as exc:
            errors.append({"relative_path": relative, "reason": str(exc)})

    rows.sort(key=lambda row: (row["relative_path"], row["image_id"]))
    canonical, duplicates = canonicalize(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "dataset.csv", MANIFEST_FIELDS, canonical)
    write_csv(output_dir / "errors.csv", ["relative_path", "reason"], errors)
    write_csv(output_dir / "duplicates.csv", ["canonical_image_id", "duplicate_image_id", "canonical_relative_path", "duplicate_relative_path", "duplicate_kind"], duplicates)
    near = near_duplicate_candidates(canonical)
    write_csv(output_dir / "near-duplicates.csv", ["image_id_a", "image_id_b", "phash_distance", "review_status"], near)
    summary = build_summary(config, canonical, errors, duplicates, near, output_dir / "dataset.csv")
    reports_dir = output_dir.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def canonicalize(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    seen: dict[str, dict[str, str]] = {}
    canonical: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    for row in rows:
        # Pixel identity also catches harmless re-encodes with different byte hashes.
        key = row["pixel_sha256"]
        existing = seen.get(key)
        if existing is None:
            seen[key] = row
            canonical.append(row)
        else:
            kind = "exact" if existing["sha256"] == row["sha256"] else "pixel-identical-reencode"
            duplicates.append({"canonical_image_id": existing["image_id"], "duplicate_image_id": row["image_id"], "canonical_relative_path": existing["relative_path"], "duplicate_relative_path": row["relative_path"], "duplicate_kind": kind})
    return canonical, duplicates


def near_duplicate_candidates(rows: list[dict[str, str]], threshold: int = 6) -> list[dict[str, str]]:
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        value = int(row["phash"], 16)
        for offset in range(0, 64, 16):
            buckets[f"{offset}:{(value >> offset) & 0xffff:04x}"].append(row)
    pairs: set[tuple[str, str]] = set()
    result: list[dict[str, str]] = []
    by_id = {row["image_id"]: row for row in rows}
    for members in buckets.values():
        for index, left in enumerate(members):
            for right in members[index + 1:]:
                pair = tuple(sorted((left["image_id"], right["image_id"])))
                if pair in pairs:
                    continue
                pairs.add(pair)
                distance = int(left["phash"], 16) ^ int(right["phash"], 16)
                if distance.bit_count() <= threshold:
                    result.append({"image_id_a": pair[0], "image_id_b": pair[1], "phash_distance": str(distance.bit_count()), "review_status": "unresolved"})
    return sorted(result, key=lambda row: (row["image_id_a"], row["image_id_b"]))


def build_summary(config: dict, rows: list[dict[str, str]], errors: list[dict[str, str]], duplicates: list[dict[str, str]], near: list[dict[str, str]], manifest: Path) -> dict:
    return {"report_version": "1.0", "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"], "accepted_images": len(rows), "rejected_images": len(errors), "labels": dict(sorted(Counter(row["label"] for row in rows).items())), "formats": dict(sorted(Counter(row["format"] for row in rows).items())), "resolutions": dict(sorted(Counter(f"{row['width']}x{row['height']}" for row in rows).items())), "sources": dict(sorted(Counter(row["source_id"] for row in rows).items())), "exact_duplicate_count": len(duplicates), "near_duplicate_candidate_count": len(near), "manifest_sha256": file_sha256(manifest), "script_version": SCRIPT_VERSION}


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, str]]) -> None:
    if path.exists():
        raise DatasetError(f"Refusing to overwrite immutable artifact: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def create_splits(manifest_path: Path, near_path: Path, output_dir: Path, seed: int, near_policy: str) -> None:
    rows = read_csv(manifest_path)
    near_rows = read_csv(near_path)
    unresolved = [row for row in near_rows if row["review_status"] == "unresolved"]
    if unresolved and near_policy == "block":
        raise DatasetError("Unresolved near-duplicate candidates block split creation.")
    if near_policy not in {"block", "group"}:
        raise DatasetError("near_policy must be block or group")
    parent = {row["image_id"]: row["image_id"] for row in rows}
    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root
    # First union source groups, then conservatively join near-duplicate candidates.
    representatives: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row["label"], row["source_group"])
        if key in representatives:
            union(representatives[key], row["image_id"])
        else:
            representatives[key] = row["image_id"]
    for row in near_rows:
        if near_policy == "group" or row["review_status"] == "confirmed_duplicate":
            union(row["image_id_a"], row["image_id_b"])
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["label"], find(row["image_id"]))].append(row)
    assignments: dict[str, str] = {}
    rng = random.Random(seed)
    for label in ("real", "fake"):
        label_groups = [members for (group_label, _), members in groups.items() if group_label == label]
        if len(label_groups) < 3:
            raise DatasetError(f"Label {label} needs at least three independent groups.")
        rng.shuffle(label_groups)
        totals = {"train": 0, "validation": 0, "test": 0}
        target = {"train": sum(len(group) for group in label_groups) * .70, "validation": sum(len(group) for group in label_groups) * .15, "test": sum(len(group) for group in label_groups) * .15}
        ordered_groups = sorted(label_groups, key=lambda group: -len(group))
        # Seed all three partitions before balancing the remaining groups.
        for index, group in enumerate(ordered_groups):
            split = ("train", "validation", "test")[index] if index < 3 else min(totals, key=lambda name: (totals[name] - target[name], name))
            totals[split] += len(group)
            for row in group:
                assignments[row["image_id"]] = split
    manifest_hash = file_sha256(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignment_rows = [{"image_id": row["image_id"], "split": assignments[row["image_id"]], "effective_group_id": find(row["image_id"]), "seed": str(seed), "manifest_sha256": manifest_hash} for row in rows]
    assignment_rows.sort(key=lambda row: row["image_id"])
    write_csv(output_dir / "split-assignments.csv", ASSIGNMENT_FIELDS, assignment_rows)
    for split in ("train", "validation", "test"):
        split_rows = [row for row in rows if assignments[row["image_id"]] == split]
        write_csv(output_dir / f"{split}.csv", MANIFEST_FIELDS, split_rows)


def verify_splits(manifest_path: Path, manifest_dir: Path) -> dict:
    rows = read_csv(manifest_path)
    assignments = read_csv(manifest_dir / "split-assignments.csv")
    if {row["image_id"] for row in rows} != {row["image_id"] for row in assignments}:
        raise DatasetError("Split assignments do not cover the manifest exactly once.")
    groups: dict[str, set[str]] = defaultdict(set)
    for row in assignments:
        groups[row["effective_group_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise DatasetError("An effective duplicate group crosses split boundaries.")
    labels_by_id = {row["image_id"]: row["label"] for row in rows}
    label_splits = {(labels_by_id[row["image_id"]], row["split"]) for row in assignments}
    if len(label_splits) != 6:
        raise DatasetError("Every label must occur in every split.")
    return {"status": "PASS", "manifest_sha256": file_sha256(manifest_path), "exact_split_overlap": 0, "duplicate_group_overlap": 0, "assignments": len(assignments)}
