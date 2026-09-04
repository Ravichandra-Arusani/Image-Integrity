from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath

import yaml
from jsonschema import Draft202012Validator

SELECTION_SCHEMA_VERSION = "1.0"
SELECTION_ALGORITHM_VERSION = "openforensics-single-face-sha256-v1"
APPROVED_LABELS = {0: "real", 1: "fake"}
SELECTION_FIELDS = [
    "selection_schema_version", "dataset_id", "dataset_version", "face_record_id",
    "parent_image_id", "file_name", "annotation_id", "category_id", "category_name",
    "label", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "source_group",
    "group_id", "group_basis", "generation_source", "selection_seed", "selection_rank",
]


class SelectionError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    annotation = config.get("annotation")
    pilot = config.get("pilot")
    if not isinstance(annotation, dict) or not isinstance(pilot, dict):
        raise SelectionError("OpenForensics selection configuration requires annotation and pilot sections.")
    required = {"schema_version", "dataset_id", "dataset_version", "license_id", "access_date", "label_mapping"}
    if not required.issubset(config) or config["dataset_id"] != "openforensics" or config["dataset_version"] != "1.0.0":
        raise SelectionError("Configuration must identify OpenForensics version 1.0.0.")
    if config["label_mapping"] != {"0": "real", "1": "fake"}:
        raise SelectionError("Configuration must map category 0 to real and category 1 to fake.")
    if not isinstance(pilot.get("seed"), int) or pilot["seed"] < 0:
        raise SelectionError("Pilot selection seed must be a non-negative integer.")
    if not isinstance(pilot.get("target_per_label"), int) or pilot["target_per_label"] <= 0:
        raise SelectionError("Pilot target_per_label must be a positive integer.")
    if pilot.get("single_annotation_parent_only") is not True:
        raise SelectionError("Pilot selection requires single_annotation_parent_only: true.")
    if not isinstance(annotation.get("file_name"), str) or not isinstance(annotation.get("sha256"), str):
        raise SelectionError("Configuration requires the official annotation filename and SHA-256.")
    return config


def _safe_file_name(value: object) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SelectionError("COCO image file_name must be a non-empty relative path.")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive or ".." in posix_path.parts or ".." in windows_path.parts:
        raise SelectionError(f"COCO image file_name is not a safe relative path: {value!r}")
    return value


def _valid_bbox(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in value)
        and value[2] > 0
        and value[3] > 0
    )


def _canonical_number(value: int | float) -> str:
    return str(value)


def _load_schema() -> dict:
    schema_path = Path(__file__).parent / "schemas" / "openforensics-pilot-selection-v1.schema.json"
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_selection_rows(rows: list[dict[str, str]]) -> None:
    validator = Draft202012Validator(_load_schema())
    errors = [error.message for row in rows for error in validator.iter_errors(row)]
    if errors:
        raise SelectionError(f"Pilot selection rows do not match the versioned schema: {errors[0]}")


def _csv_bytes(rows: list[dict[str, str]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=SELECTION_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _json_bytes(report: dict) -> bytes:
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")


def markdown_report(report: dict) -> bytes:
    lines = [
        "# OpenForensics Pilot Selection",
        "",
        f"- Selection algorithm/version: `{report['selection_algorithm_version']}`",
        f"- Seed: `{report['seed']}`",
        f"- Input annotation SHA-256: `{report['input_annotation_checksum']['sha256']}`",
        f"- Eligible real annotations: {report['eligible_counts']['real']}",
        f"- Eligible fake annotations: {report['eligible_counts']['fake']}",
        f"- Excluded multi-annotation parents: {report['excluded_multi_annotation_parent_count']}",
        f"- Excluded invalid/unknown-category annotations: {report['excluded_invalid_or_unknown_category_count']}",
        f"- Requested per label: {report['requested_count_per_label']}",
        f"- Selected real annotations: {report['selected_counts']['real']}",
        f"- Selected fake annotations: {report['selected_counts']['fake']}",
        f"- Unique parent images: {report['unique_parent_image_count']}",
        f"- Duplicate parent images: {report['duplicate_parent_image_count']}",
        f"- Quotas satisfied: **{report['quotas_satisfied']}**",
        f"- Determinism status: **{report['determinism_status']}**",
        f"- Selection CSV SHA-256: `{report['selection_csv_sha256']}`",
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in report["limitations"])
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_immutable(outputs: dict[Path, bytes]) -> None:
    for path, payload in outputs.items():
        if path.exists() and path.read_bytes() != payload:
            raise SelectionError(f"Refusing to overwrite immutable selection artifact: {path}")
    for path, payload in outputs.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


def select_openforensics_faces(
    annotations_path: Path,
    config_path: Path,
    selection_csv_path: Path,
    report_json_path: Path,
    report_markdown_path: Path,
) -> dict:
    config = load_config(config_path)
    annotation_config = config["annotation"]
    if annotations_path.name != annotation_config["file_name"]:
        raise SelectionError("Annotation filename does not match the configured official filename.")
    annotation_sha256 = sha256_file(annotations_path)
    if annotation_sha256.lower() != annotation_config["sha256"].lower():
        raise SelectionError("Annotation SHA-256 does not match the configured official checksum.")
    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    if not all(isinstance(payload.get(key), list) for key in ("images", "annotations", "categories")):
        raise SelectionError("COCO JSON requires images, annotations, and categories lists.")

    categories = {item.get("id"): item.get("name") for item in payload["categories"]}
    for category_id, label in APPROVED_LABELS.items():
        if not isinstance(categories.get(category_id), str) or categories[category_id].casefold() != label:
            raise SelectionError(f"Official category {category_id} must be named {label}.")
    images = {item.get("id"): item for item in payload["images"] if item.get("id") is not None}
    if len(images) != len(payload["images"]):
        raise SelectionError("COCO images must each have a unique ID.")
    file_names = {image_id: _safe_file_name(image.get("file_name")) for image_id, image in images.items()}

    annotations_by_parent: dict[object, list[dict]] = defaultdict(list)
    annotation_ids: set[object] = set()
    for annotation in payload["annotations"]:
        annotation_id = annotation.get("id")
        if annotation_id is None or annotation_id in annotation_ids:
            raise SelectionError("COCO annotations must each have a unique ID.")
        annotation_ids.add(annotation_id)
        annotations_by_parent[annotation.get("image_id")].append(annotation)

    unknown_category_annotations = [annotation for annotation in payload["annotations"] if annotation.get("category_id") not in APPROVED_LABELS]
    if unknown_category_annotations:
        raise SelectionError(f"Unknown category references rejected: {len(unknown_category_annotations)} annotation(s).")

    excluded_invalid = 0
    eligible: dict[str, list[tuple[str, str, dict[str, str]]]] = {"real": [], "fake": []}
    excluded_multi_parents = sum(1 for image_id, items in annotations_by_parent.items() if image_id in images and len(items) > 1)
    seed = config["pilot"]["seed"]
    dataset_version = config["dataset_version"]
    for image_id, annotations in annotations_by_parent.items():
        if image_id not in images:
            excluded_invalid += len(annotations)
            continue
        if len(annotations) != 1:
            continue
        annotation = annotations[0]
        if not _valid_bbox(annotation.get("bbox")):
            excluded_invalid += 1
            continue
        category_id = annotation["category_id"]
        label = APPROVED_LABELS[category_id]
        annotation_id = annotation["id"]
        rank_hash = hashlib.sha256(f"{seed}|openforensics-v{dataset_version}|{image_id}|{annotation_id}".encode("utf-8")).hexdigest()
        bbox = annotation["bbox"]
        parent_image_id = str(image_id)
        row = {
            "selection_schema_version": SELECTION_SCHEMA_VERSION,
            "dataset_id": config["dataset_id"],
            "dataset_version": dataset_version,
            "face_record_id": f"openforensics-v{dataset_version}:face:{parent_image_id}:{annotation_id}",
            "parent_image_id": parent_image_id,
            "file_name": file_names[image_id],
            "annotation_id": str(annotation_id),
            "category_id": str(category_id),
            "category_name": categories[category_id],
            "label": label,
            "bbox_x": _canonical_number(bbox[0]),
            "bbox_y": _canonical_number(bbox[1]),
            "bbox_width": _canonical_number(bbox[2]),
            "bbox_height": _canonical_number(bbox[3]),
            "source_group": f"image:{parent_image_id}",
            "group_id": f"image:{parent_image_id}",
            "group_basis": "coco-image-id",
            "generation_source": "",
            "selection_seed": str(seed),
            "selection_rank": "",
        }
        eligible[label].append((rank_hash, parent_image_id, str(annotation_id), row))

    eligible_counts = {label: len(records) for label, records in eligible.items()}
    target = config["pilot"]["target_per_label"]
    if any(eligible_counts[label] < target for label in APPROVED_LABELS.values()):
        raise SelectionError(
            "Insufficient eligible single-annotation parents: "
            f"real={eligible_counts['real']}, fake={eligible_counts['fake']}, requested_per_label={target}."
        )
    selected: list[dict[str, str]] = []
    for label in ("real", "fake"):
        ordered = sorted(eligible[label], key=lambda item: (item[0], item[1], item[2]))
        for rank, (_, _, _, row) in enumerate(ordered[:target], start=1):
            row["selection_rank"] = str(rank)
            selected.append(row)

    validate_selection_rows(selected)
    parent_counts = Counter(row["parent_image_id"] for row in selected)
    if any(count != 1 for count in parent_counts.values()):
        raise SelectionError("Pilot selection must contain exactly one annotation per parent image.")
    csv_payload = _csv_bytes(selected)
    report = {
        "report_version": "1.0",
        "selection_schema_version": SELECTION_SCHEMA_VERSION,
        "selection_algorithm_version": SELECTION_ALGORITHM_VERSION,
        "dataset_id": config["dataset_id"],
        "dataset_version": dataset_version,
        "annotation_file": annotations_path.name,
        "input_annotation_checksum": {"sha256": annotation_sha256, "md5": annotation_config.get("md5", "")},
        "eligible_counts": eligible_counts,
        "excluded_multi_annotation_parent_count": excluded_multi_parents,
        "excluded_invalid_or_unknown_category_count": excluded_invalid,
        "requested_count_per_label": target,
        "selected_counts": dict(sorted(Counter(row["label"] for row in selected).items())),
        "unique_parent_image_count": len(parent_counts),
        "duplicate_parent_image_count": sum(count - 1 for count in parent_counts.values() if count > 1),
        "seed": seed,
        "selection_csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
        "determinism_status": "pass",
        "quotas_satisfied": True,
        "limitations": [
            "This pilot selects only parent images with exactly one COCO face annotation.",
            "The pilot does not represent multi-face parent images, which remain in scope for a later dataset version.",
            "No image files were downloaded, decoded, hashed, cropped, or used for model training.",
            "generation_source is blank because the official annotation categories do not identify a specific generator or manipulation technique.",
        ],
    }
    _write_immutable({
        selection_csv_path: csv_payload,
        report_json_path: _json_bytes(report),
        report_markdown_path: markdown_report(report),
    })
    return report
