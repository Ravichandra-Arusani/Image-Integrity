from __future__ import annotations

import csv
import hashlib
import json
import random
import uuid
import warnings
from collections import Counter, defaultdict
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
NEAR_FIELDS = ["image_id_a", "image_id_b", "phash_distance", "review_status"]
SPLIT_RATIOS = {"train": .70, "validation": .15, "test": .15}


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
            if existing["label"] != row["label"]:
                raise DatasetError("Conflicting labels for identical decoded pixels.")
            kind = "exact" if existing["sha256"] == row["sha256"] else "pixel-identical-reencode"
            duplicates.append({"canonical_image_id": existing["image_id"], "duplicate_image_id": row["image_id"], "canonical_relative_path": existing["relative_path"], "duplicate_relative_path": row["relative_path"], "duplicate_kind": kind})
    return canonical, duplicates


def near_duplicate_candidates(rows: list[dict[str, str]], threshold: int = 6) -> list[dict[str, str]]:
    # Exhaustive O(n^2) comparison is intentionally used for bounded pilot data.
    # Four equal-bit buckets are NOT complete for Hamming distance <= 6.
    if type(threshold) is not int or not 0 <= threshold <= 64:
        raise DatasetError("pHash threshold must be an integer between 0 and 64.")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise DatasetError("Duplicate image IDs in similarity inputs.")
    ordered = sorted(rows, key=lambda row: row["image_id"])
    values = [int(row["phash"], 16) for row in ordered]
    if any(len(row["phash"]) != 16 for row in ordered) or any(v < 0 or v >= 2**64 for v in values):
        raise DatasetError("Expected a 64-bit pHash.")
    result: list[dict[str, str]] = []
    for i, left in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            distance = (values[i] ^ values[j]).bit_count()
            if distance <= threshold:
                result.append({"image_id_a": left["image_id"], "image_id_b": ordered[j]["image_id"],
                               "phash_distance": str(distance), "review_status": "unresolved"})
    return result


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


def read_table(path: Path, required: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    """Reject malformed CSV structure instead of silently losing duplicate columns."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise DatasetError(f"Invalid CSV header: {path.name}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise DatasetError(f"Malformed CSV row: {path.name}")
    return fields, rows


def relationship_components(rows: list[dict[str, str]], near_rows: list[dict[str, str]],
                            near_policy: str) -> dict[str, str]:
    """Reconstruct label-independent connected components from manifest evidence."""
    if near_policy not in {"block", "group"}:
        raise DatasetError("near_policy must be block or group")
    ids = [row["image_id"] for row in rows]
    if not rows or any(not value for value in ids) or len(set(ids)) != len(ids):
        raise DatasetError("Manifest must contain nonempty, unique image IDs.")
    if any(row["label"] not in {"real", "fake"} or not row["source_group"] for row in rows):
        raise DatasetError("Manifest requires explicit real/fake labels and source groups.")
    parent = {value: value for value in ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        a, b = sorted((find(left), find(right)))
        parent[b] = a

    representatives: dict[tuple, dict[str, str]] = {}
    for row in sorted(rows, key=lambda item: item["image_id"]):
        namespace = (row["dataset_id"], row["dataset_version"])
        keys = [("source", *namespace, row["source_group"])]
        for field in ("parent_image_id", "sample_id"):
            if row.get(field):
                keys.append((field, *namespace, row[field]))
        # Crop exact identity spans source/dataset boundaries. Parent identity is
        # grouping evidence, not proof that different annotated faces share a label.
        for field in ("sha256", "pixel_sha256", "parent_sha256", "parent_pixel_sha256"):
            if row.get(field):
                keys.append((field, row[field]))
        for key in keys:
            previous = representatives.setdefault(key, row)
            if key[0] in {"sha256", "pixel_sha256", "sample_id"} and previous["label"] != row["label"]:
                raise DatasetError("Conflicting labels for identical samples or decoded pixels.")
            union(previous["image_id"], row["image_id"])
    seen_pairs: set[tuple[str, str]] = set()
    for row in near_rows:
        a, b = row["image_id_a"], row["image_id_b"]
        pair = tuple(sorted((a, b)))
        status = row["review_status"]
        if a not in parent or b not in parent or a == b or pair in seen_pairs:
            raise DatasetError("Invalid or duplicate relationship endpoints.")
        seen_pairs.add(pair)
        if status not in {"unresolved", "confirmed_duplicate", "conservative_group", "unrelated"}:
            raise DatasetError("Unknown relationship review status.")
        if status == "unresolved" and near_policy == "block":
            raise DatasetError("Unresolved near-duplicate candidates block split creation.")
        if status != "unrelated":
            union(a, b)
    return {value: find(value) for value in sorted(ids)}


def assign_components(rows: list[dict[str, str]], components: dict[str, str], seed: int) -> dict[str, str]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["image_id"]):
        groups[components[row["image_id"]]].append(row)
    for label in ("real", "fake"):
        if sum(any(row["label"] == label for row in group) for group in groups.values()) < 3:
            raise DatasetError(f"Label {label} needs at least three independent groups.")
    ordered = [groups[key] for key in sorted(groups)]
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    counts = {split: Counter() for split in SPLIT_RATIOS}
    totals = Counter(row["label"] for row in rows)
    assignments = {}
    for group in ordered:
        labels = Counter(row["label"] for row in group)
        # First provide class coverage, then minimize squared class-count error.
        # A component is assigned once, including components with both labels.
        def score(split: str) -> tuple:
            uncovered = sum(counts[split][label] == 0 for label in labels)
            improvement = sum(
                2 * n * (totals[label] * SPLIT_RATIOS[split] - counts[split][label]) - n * n
                for label, n in labels.items())
            return uncovered, improvement, SPLIT_RATIOS[split]
        chosen = max(SPLIT_RATIOS, key=score)
        counts[chosen].update(labels)
        assignments.update({row["image_id"]: chosen for row in group})
    if any(counts[split][label] == 0 for split in SPLIT_RATIOS for label in ("real", "fake")):
        raise DatasetError("Unable to provide both labels in each split without breaking components.")
    return assignments


def create_splits(manifest_path: Path, near_path: Path, output_dir: Path, seed: int, near_policy: str) -> None:
    fields, rows = read_table(manifest_path, MANIFEST_FIELDS)
    _, near_rows = read_table(near_path, NEAR_FIELDS)
    components = relationship_components(rows, near_rows, near_policy)
    assignments = assign_components(rows, components, seed)
    manifest_hash = file_sha256(manifest_path)
    rows.sort(key=lambda row: row["image_id"])
    near_rows.sort(key=lambda row: (row["image_id_a"], row["image_id_b"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["split-assignments.csv", "split-near-duplicates.csv", "split-metadata.json"]
    names += [f"{split}.csv" for split in SPLIT_RATIOS]
    if any((output_dir / name).exists() for name in names):
        raise DatasetError("Refusing to overwrite immutable split artifacts.")
    write_csv(output_dir / "split-assignments.csv", ASSIGNMENT_FIELDS, [
        {"image_id": row["image_id"], "split": assignments[row["image_id"]],
         "effective_group_id": components[row["image_id"]], "seed": str(seed), "manifest_sha256": manifest_hash}
        for row in rows])
    write_csv(output_dir / "split-near-duplicates.csv", NEAR_FIELDS, near_rows)
    for split in SPLIT_RATIOS:
        write_csv(output_dir / f"{split}.csv", fields,
                  [row for row in rows if assignments[row["image_id"]] == split])
    metadata = {"version": "label-independent-components-v1", "seed": seed, "ratios": SPLIT_RATIOS,
                "near_policy": near_policy, "manifest_sha256": manifest_hash,
                "artifact_sha256": {name: file_sha256(output_dir / name)
                                    for name in names if name != "split-metadata.json"}}
    (output_dir / "split-metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_splits(manifest_path: Path, manifest_dir: Path) -> dict:
    """Validate actual CSVs and reconstruct relationships; never trust stored group IDs."""
    fields, rows = read_table(manifest_path, MANIFEST_FIELDS)
    _, assignments = read_table(manifest_dir / "split-assignments.csv", ASSIGNMENT_FIELDS)
    _, near_rows = read_table(manifest_dir / "split-near-duplicates.csv", NEAR_FIELDS)
    metadata = json.loads((manifest_dir / "split-metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("version") != "label-independent-components-v1" or metadata.get("ratios") != SPLIT_RATIOS
            or type(metadata.get("seed")) is not int):
        raise DatasetError("Invalid split metadata.")
    components = relationship_components(rows, near_rows, metadata.get("near_policy"))
    expected = {row["image_id"]: row for row in rows}
    ids = [row["image_id"] for row in assignments]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise DatasetError("Split assignments must cover every sample exactly once; duplicate or missing assignment.")
    manifest_hash = file_sha256(manifest_path)
    if metadata.get("manifest_sha256") != manifest_hash:
        raise DatasetError("Stale manifest hash in split metadata.")
    groups: dict[str, set[str]] = defaultdict(set)
    by_id = {row["image_id"]: row for row in assignments}
    for row in assignments:
        if row["split"] not in SPLIT_RATIOS:
            raise DatasetError("Unknown split name.")
        if row["manifest_sha256"] != manifest_hash or row["seed"] != str(metadata["seed"]):
            raise DatasetError("Stale assignment hash or seed.")
        component = components[row["image_id"]]
        if row["effective_group_id"] != component:
            raise DatasetError("Stored component differs from reconstructed source/parent/duplicate component.")
        groups[component].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise DatasetError("A source/parent/duplicate component crosses split boundaries.")
    seen = set()
    counts = {}
    component_counts = {}
    for split in SPLIT_RATIOS:
        split_fields, split_rows = read_table(manifest_dir / f"{split}.csv", fields)
        if split_fields != fields:
            raise DatasetError("Split CSV columns differ from training manifest.")
        labels = Counter()
        for row in split_rows:
            image_id = row["image_id"]
            if image_id in seen or image_id not in expected:
                raise DatasetError("Duplicate or unknown sample in split CSVs.")
            seen.add(image_id)
            if row != expected[image_id] or by_id[image_id]["split"] != split:
                raise DatasetError("Split CSV contents disagree with manifest or assignments.")
            labels[row["label"]] += 1
        if set(labels) != {"real", "fake"}:
            raise DatasetError("Every label must occur in every split.")
        counts[split] = {"real": labels["real"], "fake": labels["fake"], "total": len(split_rows)}
        component_counts[split] = len({components[row["image_id"]] for row in split_rows})
    if seen != set(expected):
        raise DatasetError("Split CSVs do not cover every accepted sample exactly once.")
    hashes = metadata.get("artifact_sha256", {})
    names = {"split-assignments.csv", "split-near-duplicates.csv"} | {f"{s}.csv" for s in SPLIT_RATIOS}
    if set(hashes) != names or any(file_sha256(manifest_dir / name) != digest for name, digest in hashes.items()):
        raise DatasetError("Split artifact hash mismatch.")
    return {"status": "PASS", "manifest_sha256": manifest_hash, "exact_split_overlap": 0,
            "duplicate_group_overlap": 0, "assignments": len(assignments), "components": len(groups),
            "counts": counts, "component_counts": component_counts, "seed": metadata["seed"]}
