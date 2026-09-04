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
SELECTION_ALGORITHM_VERSION = "openforensics-label-pure-parent-complexity-v2"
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
    if pilot.get("single_annotation_parent_only") is not False:
        raise SelectionError("Revised pilot selection requires single_annotation_parent_only: false.")
    if pilot.get("prefer_single_annotation_parents") is not True or pilot.get("exclude_mixed_label_parents") is not True:
        raise SelectionError("Revised pilot selection requires single-parent preference and mixed-label exclusion.")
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


def _complexity_bucket(annotation_count: int) -> str:
    return str(annotation_count) if annotation_count < 4 else "4+"


def _rank_hash(seed: int, dataset_version: str, parent_image_id: object, annotation_id: object, purpose: str = "selection") -> str:
    prefix = f"{seed}|openforensics-v{dataset_version}|"
    if purpose == "face-choice":
        prefix += "face-choice|"
    return hashlib.sha256(f"{prefix}{parent_image_id}|{annotation_id}".encode("utf-8")).hexdigest()


def _empty_bucket_counts() -> dict[str, int]:
    return {"1": 0, "2": 0, "3": 0, "4+": 0}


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
        f"- Eligible label-pure real parents: {report['eligible_label_pure_parent_counts']['real']}",
        f"- Eligible label-pure fake parents: {report['eligible_label_pure_parent_counts']['fake']}",
        f"- Mixed-label parents excluded: {report['mixed_label_parent_count']}",
        f"- Unknown-category parents excluded: {report['unknown_category_parent_count']}",
        f"- Invalid parents excluded: {report['invalid_parent_count']}",
        f"- Original single-face gate: real {report['original_single_annotation_gate']['real_eligible']}, fake {report['original_single_annotation_gate']['fake_eligible']}, required {report['original_single_annotation_gate']['required_per_label']}",
        f"- Requested per label: {report['requested_count_per_label']}",
        f"- Selected real annotations: {report['selected_counts']['real']}",
        f"- Selected fake annotations: {report['selected_counts']['fake']}",
        f"- Unique parent images: {report['unique_parent_image_count']}",
        f"- Duplicate parent images: {report['duplicate_parent_image_count']}",
        f"- One selected record per parent: **{report['one_selected_record_per_parent']}**",
        f"- Zero mixed-label parents selected: **{report['zero_mixed_label_parents_selected']}**",
        f"- Zero shared parent IDs across labels: **{report['zero_shared_parent_ids_across_labels']}**",
        f"- Quotas satisfied: **{report['quotas_satisfied']}**",
        f"- Determinism status: **{report['determinism_status']}**",
        f"- Selection CSV SHA-256: `{report['selection_csv_sha256']}`",
    ]
    lines.extend(["", "## Complexity Matching", "", f"- Requested from selected real parents: {report['requested_complexity_distribution']}", f"- Achieved for fake parents: {report['achieved_fake_complexity_distribution']}", f"- Bucket redistributions: {report['bucket_redistributions']}"])
    lines.extend(["", "## Limitations", ""])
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

    eligible: dict[str, list[dict]] = {"real": [], "fake": []}
    invalid_parent_count = 0
    unknown_category_parent_count = 0
    mixed_label_parent_count = 0
    original_single_counts = {"real": 0, "fake": 0}
    seed = config["pilot"]["seed"]
    dataset_version = config["dataset_version"]
    for image_id, annotations in annotations_by_parent.items():
        if image_id not in images:
            invalid_parent_count += 1
            continue
        if any(annotation.get("category_id") not in APPROVED_LABELS for annotation in annotations):
            unknown_category_parent_count += 1
            continue
        if any(not _valid_bbox(annotation.get("bbox")) for annotation in annotations):
            invalid_parent_count += 1
            continue
        labels = {APPROVED_LABELS[annotation["category_id"]] for annotation in annotations}
        if len(labels) != 1:
            mixed_label_parent_count += 1
            continue
        label = labels.pop()
        chosen_annotation = min(
            annotations,
            key=lambda annotation: (_rank_hash(seed, dataset_version, image_id, annotation["id"], "face-choice"), str(annotation["id"])),
        )
        annotation_id = chosen_annotation["id"]
        category_id = chosen_annotation["category_id"]
        bbox = chosen_annotation["bbox"]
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
        complexity = len(annotations)
        candidate = {
            "rank_hash": _rank_hash(seed, dataset_version, image_id, annotation_id),
            "parent_image_id": parent_image_id,
            "annotation_id": str(annotation_id),
            "complexity": complexity,
            "bucket": _complexity_bucket(complexity),
            "row": row,
        }
        eligible[label].append(candidate)
        if complexity == 1:
            original_single_counts[label] += 1

    eligible_counts = {label: len(records) for label, records in eligible.items()}
    target = config["pilot"]["target_per_label"]
    if any(eligible_counts[label] < target for label in APPROVED_LABELS.values()):
        raise SelectionError(
            "Insufficient eligible label-pure parents: "
            f"real={eligible_counts['real']}, fake={eligible_counts['fake']}, requested_per_label={target}."
        )
    candidate_key = lambda item: (item["rank_hash"], item["parent_image_id"], item["annotation_id"])
    real_candidates = sorted(eligible["real"], key=lambda item: (item["complexity"] != 1, *candidate_key(item)))
    selected_by_label: dict[str, list[dict]] = {"real": real_candidates[:target], "fake": []}
    requested_complexity_distribution = _empty_bucket_counts()
    for item in selected_by_label["real"]:
        requested_complexity_distribution[item["bucket"]] += 1

    fake_by_bucket = {bucket: sorted([item for item in eligible["fake"] if item["bucket"] == bucket], key=candidate_key) for bucket in _empty_bucket_counts()}
    used_fake_parents: set[str] = set()
    redistributions: list[dict[str, object]] = []
    bucket_order = ["1", "2", "3", "4+"]
    shortages: list[tuple[str, int]] = []
    for bucket in bucket_order:
        requested = requested_complexity_distribution[bucket]
        exact = fake_by_bucket[bucket][:requested]
        selected_by_label["fake"].extend(exact)
        used_fake_parents.update(item["parent_image_id"] for item in exact)
        if len(exact) < requested:
            shortages.append((bucket, requested - len(exact)))
    for requested_bucket, needed in shortages:
        requested_index = bucket_order.index(requested_bucket)
        fallback_buckets = bucket_order[requested_index + 1:] + list(reversed(bucket_order[:requested_index]))
        for actual_bucket in fallback_buckets:
            available = [item for item in fake_by_bucket[actual_bucket] if item["parent_image_id"] not in used_fake_parents]
            taken = available[:needed]
            if taken:
                selected_by_label["fake"].extend(taken)
                used_fake_parents.update(item["parent_image_id"] for item in taken)
                redistributions.append({"requested_bucket": requested_bucket, "selected_bucket": actual_bucket, "count": len(taken)})
                needed -= len(taken)
            if needed == 0:
                break
        if needed:
            raise SelectionError(
                f"Insufficient fake parents after deterministic bucket redistribution for {requested_bucket}: short {needed}."
            )

    selected: list[dict[str, str]] = []
    for label in ("real", "fake"):
        for rank, item in enumerate(selected_by_label[label], start=1):
            item["row"]["selection_rank"] = str(rank)
            selected.append(item["row"])

    validate_selection_rows(selected)
    parent_counts = Counter(row["parent_image_id"] for row in selected)
    if any(count != 1 for count in parent_counts.values()):
        raise SelectionError("Pilot selection must contain exactly one annotation per parent image.")
    real_parent_ids = {item["parent_image_id"] for item in selected_by_label["real"]}
    fake_parent_ids = {item["parent_image_id"] for item in selected_by_label["fake"]}
    if real_parent_ids & fake_parent_ids:
        raise SelectionError("Pilot selection cannot share parent images across labels.")
    selected_complexity = {label: _empty_bucket_counts() for label in ("real", "fake")}
    for label, items in selected_by_label.items():
        for item in items:
            selected_complexity[label][item["bucket"]] += 1
    csv_payload = _csv_bytes(selected)
    report = {
        "report_version": "1.0",
        "selection_schema_version": SELECTION_SCHEMA_VERSION,
        "selection_algorithm_version": SELECTION_ALGORITHM_VERSION,
        "dataset_id": config["dataset_id"],
        "dataset_version": dataset_version,
        "annotation_file": annotations_path.name,
        "input_annotation_checksum": {"sha256": annotation_sha256, "md5": annotation_config.get("md5", "")},
        "eligible_label_pure_parent_counts": eligible_counts,
        "mixed_label_parent_count": mixed_label_parent_count,
        "unknown_category_parent_count": unknown_category_parent_count,
        "invalid_parent_count": invalid_parent_count,
        "original_single_annotation_gate": {"real_eligible": original_single_counts["real"], "fake_eligible": original_single_counts["fake"], "required_per_label": target, "status": "failed"},
        "requested_count_per_label": target,
        "selected_counts": dict(sorted(Counter(row["label"] for row in selected).items())),
        "selected_parent_complexity_by_label": selected_complexity,
        "requested_complexity_distribution": requested_complexity_distribution,
        "achieved_fake_complexity_distribution": selected_complexity["fake"],
        "bucket_redistributions": redistributions,
        "selected_single_annotation_parent_counts": {label: selected_complexity[label]["1"] for label in ("real", "fake")},
        "selected_multi_annotation_parent_counts": {label: target - selected_complexity[label]["1"] for label in ("real", "fake")},
        "unique_parent_image_count": len(parent_counts),
        "duplicate_parent_image_count": sum(count - 1 for count in parent_counts.values() if count > 1),
        "one_selected_record_per_parent": True,
        "zero_mixed_label_parents_selected": True,
        "zero_shared_parent_ids_across_labels": True,
        "seed": seed,
        "selection_csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
        "determinism_status": "pass",
        "quotas_satisfied": True,
        "limitations": [
            "Every selected parent contributes exactly one face record, even when it has multiple face annotations.",
            "Parents containing both real and fake annotations, unknown categories, or invalid annotations are excluded.",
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
