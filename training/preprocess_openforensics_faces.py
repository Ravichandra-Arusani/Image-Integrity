from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, UnidentifiedImageError


class PreprocessingError(ValueError):
    def __init__(self, code: str, message: str | None = None):
        if message is None:
            message, code = code, "invalid_bbox"
        super().__init__(f"{code}: {message}")
        self.code = code


APPROVED_CONFIG = {
    "schema_version": "1.0", "dataset_id": "openforensics", "dataset_version": "1.0.0",
    "preprocessing_version": "openforensics-primary-face-v1", "padding_fraction": 0.15,
    "output_size": 224, "output_format": "PNG", "color_mode": "RGB",
    "resize_method": "LANCZOS", "rounding_policy": "floor-left-top-ceil-right-bottom",
    "max_input_bytes": 16777216, "max_input_pixels": 40000000,
}
CROP_FIELDS = [
    "schema_version", "sample_id", "selected_face_record_id", "parent_image_id", "annotation_id",
    "label", "source_group", "parent_relative_path", "parent_sha256", "crop_relative_path",
    "crop_sha256", "pixel_sha256", "original_bbox", "padded_bbox", "padding_fraction",
    "rounding_policy", "resize_width", "resize_height", "resize_method", "color_mode",
    "output_format", "preprocessing_config_sha256", "status", "error_code",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, object]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config != APPROVED_CONFIG
            or any(type(config[key]) is not type(value) for key, value in APPROVED_CONFIG.items())):
        raise PreprocessingError("config_mismatch", "configuration differs from the versioned primary-face policy")
    return config


def valid_bbox(bbox: object) -> bool:
    return (isinstance(bbox, list) and len(bbox) == 4
            and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) for value in bbox)
            and bbox[2] > 0 and bbox[3] > 0)


def choose_primary(annotations: list[dict[str, object]]) -> dict[str, object]:
    valid = [annotation for annotation in annotations if valid_bbox(annotation.get("bbox"))]
    if not valid:
        raise PreprocessingError("no_valid_annotations", "parent has no valid annotation bounding box")
    return min(valid, key=lambda annotation: (
        -float(annotation["bbox"][2]) * float(annotation["bbox"][3]), int(str(annotation["id"]))))


def validate_annotation_graph(payload: dict[str, object], selected: list[dict[str, str]]) -> dict[str, list[dict[str, object]]]:
    images, annotations = payload.get("images"), payload.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise PreprocessingError("annotation_graph", "Annotation payload must contain images and annotations lists.")
    image_ids = {str(image.get("id")) for image in images if isinstance(image, dict) and image.get("id") is not None}
    if len(image_ids) != len(images):
        raise PreprocessingError("annotation_graph", "Annotation payload has missing or duplicate image IDs.")
    selected_by_parent = {row["parent_image_id"]: row for row in selected}
    by_parent: dict[str, list[dict[str, object]]] = defaultdict(list)
    annotation_ids: set[str] = set()
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get("id") is None:
            raise PreprocessingError("annotation_graph", "Annotation is missing an ID.")
        annotation_id = str(annotation["id"])
        if annotation_id in annotation_ids:
            raise PreprocessingError("annotation_graph", "Annotation payload has duplicate annotation IDs.")
        annotation_ids.add(annotation_id)
        parent_id = str(annotation.get("image_id"))
        if parent_id not in image_ids:
            raise PreprocessingError("annotation_graph", "Annotation references a missing parent image.")
        if parent_id not in selected_by_parent:
            continue
        category = annotation.get("category_id")
        label = {0: "real", 1: "fake"}.get(category) if type(category) is int else None
        if label is None:
            raise PreprocessingError("annotation_graph", "Selected parent has an unknown category ID.")
        if label != selected_by_parent[parent_id]["label"]:
            raise PreprocessingError("annotation_graph", "Selected parent label and annotation label disagree.")
        if not annotation_id.isascii() or not annotation_id.isdecimal():
            raise PreprocessingError("annotation_graph", "Annotation ID must be a nonnegative integer.")
        # Do not retain the large segmentation payload after parsing the source JSON.
        by_parent[parent_id].append({key: annotation[key] for key in ("id", "image_id", "category_id", "bbox")})
    for parent_id in selected_by_parent:
        if not by_parent.get(parent_id):
            raise PreprocessingError("annotation_graph", "Selected parent has no annotations.")
    return by_parent


def padded_box(bbox: list[float], image_width: int, image_height: int, padding_fraction: float) -> tuple[int, int, int, int]:
    if (not valid_bbox(bbox) or image_width <= 0 or image_height <= 0
            or isinstance(padding_fraction, bool) or not math.isfinite(padding_fraction)
            or not 0 <= padding_fraction < 1):
        raise PreprocessingError("invalid_bbox", "invalid geometry or padding")
    x, y, width, height = (float(value) for value in bbox)
    if x >= image_width or y >= image_height or x + width <= 0 or y + height <= 0:
        raise PreprocessingError("invalid_bbox", "bounding box does not intersect the source image")
    edges = (x - width * padding_fraction, y - height * padding_fraction,
             x + width * (1 + padding_fraction), y + height * (1 + padding_fraction))
    if not all(math.isfinite(value) for value in edges):
        raise PreprocessingError("invalid_bbox", "bounding box arithmetic overflow")
    return (max(0, math.floor(edges[0])), max(0, math.floor(edges[1])),
            min(image_width, math.ceil(edges[2])), min(image_height, math.ceil(edges[3])))


def _safe_parent_id(value: str) -> str:
    if not value.isascii() or not value.isdecimal():
        raise PreprocessingError("invalid_parent_id", "unsafe parent image ID")
    return value


def _pixel_sha256(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def load_safe_image(path: Path, config: dict[str, object]) -> Image.Image:
    if not path.is_file() or path.stat().st_size == 0:
        raise PreprocessingError("empty_file", "source image is empty or unavailable")
    if path.stat().st_size > int(config["max_input_bytes"]):
        raise PreprocessingError("invalid_dimensions", "source image exceeds the configured byte limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise PreprocessingError("unsupported_format", "source format is not JPEG or PNG")
                if image.width * image.height > int(config["max_input_pixels"]):
                    raise PreprocessingError("invalid_dimensions", "source image exceeds the configured pixel limit")
                if image.getexif().get(274, 1) != 1:
                    raise PreprocessingError("unsupported_annotation_orientation", "source EXIF orientation does not match stored annotation coordinates")
                image.load()
                return image.convert("RGB")
    except PreprocessingError:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise PreprocessingError("decode_failed", "source image cannot be decoded safely") from exc


def _write_crop(image: Image.Image, box: tuple[int, int, int, int], destination: Path) -> dict[str, object]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        resized = image.convert("RGB").crop(box).resize((224, 224), Image.Resampling.LANCZOS)
        # Rebuild pixels to strip EXIF, ICC profiles, text and any inherited metadata.
        crop = Image.frombytes("RGB", resized.size, resized.tobytes())
        pixel_digest = _pixel_sha256(crop)
        crop.save(temporary, format="PNG")
        with Image.open(temporary) as verified:
            verified.load()
            if (verified.format != "PNG" or verified.mode != "RGB" or verified.size != (224, 224)
                    or verified.info or _pixel_sha256(verified) != pixel_digest):
                raise PreprocessingError("crop_verification", "Generated crop is not a metadata-free 224x224 RGB PNG.")
        digest = sha256_file(temporary)
        os.replace(temporary, destination)
        return {"sha256": digest, "pixel_sha256": pixel_digest, "width": 224, "height": 224, "format": "PNG"}
    finally:
        temporary.unlink(missing_ok=True)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _inputs(selection_csv: Path, annotations: Path, images_root: Path, config_path: Path,
            selection_report: Path, acquisition_report: Path) -> tuple[list[dict[str, str]], dict, dict[str, str]]:
    load_config(config_path)
    selected = _read_csv(selection_csv)
    if (len(selected) != 800 or len({row["parent_image_id"] for row in selected}) != 800
            or Counter(row["label"] for row in selected) != {"real": 400, "fake": 400}):
        raise PreprocessingError("selection_mismatch", "requires the sealed 800-parent, 400/400 selection")
    selection_evidence = json.loads(selection_report.read_text(encoding="utf-8"))
    hashes = {name: sha256_file(path) for name, path in {
        "selection_csv": selection_csv, "annotations": annotations, "config": config_path,
        "selection_report": selection_report, "acquisition_report": acquisition_report,
        "preprocessing_code": Path(__file__),
    }.items()}
    if (hashes["selection_csv"] != selection_evidence.get("selection_csv_sha256")
            or hashes["annotations"] != selection_evidence.get("input_annotation_checksum", {}).get("sha256")):
        raise PreprocessingError("source_drift", "selection or annotations differ from the sealed selection report")
    acquisition = json.loads(acquisition_report.read_text(encoding="utf-8"))
    records = acquisition.get("records", [])
    expected = {str(row["parent_image_id"]): row["sha256"] for row in records}
    if (acquisition.get("status") != "pass" or acquisition.get("validated") != 800
            or len(records) != 800 or len(expected) != 800
            or set(expected) != {row["parent_image_id"] for row in selected}):
        raise PreprocessingError("source_drift", "acquisition report does not cover the sealed pilot exactly")
    raw_hashes = {}
    root = images_root.resolve()
    for row in selected:
        parent_id = _safe_parent_id(row["parent_image_id"])
        source = images_root / f"{parent_id}.jpg"
        if source.resolve().parent != root or source.is_symlink() or not source.is_file():
            raise PreprocessingError("source_drift", f"missing or unsafe acquired source: {parent_id}")
        raw_hashes[parent_id] = sha256_file(source)
        if raw_hashes[parent_id] != expected[parent_id]:
            raise PreprocessingError("source_drift", f"acquired source checksum changed: {parent_id}")
    identity = {"input_sha256": hashes, "pillow_version": Image.__version__, "parent_sha256": raw_hashes}
    return sorted(selected, key=lambda row: int(row["parent_image_id"])), identity, raw_hashes


def _verify_bundle(output: Path, identity: dict) -> tuple[list[dict[str, str]], dict]:
    try:
        completion = json.loads((output / "completion.json").read_text(encoding="utf-8"))
        if completion["identity"] != identity:
            raise PreprocessingError("run_drift", "inputs, configuration or runtime changed; choose a new output directory")
        expected = completion["artifact_sha256"]
        actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        if actual != set(expected) | {"completion.json"}:
            raise PreprocessingError("output_drift", "completed bundle has missing or unexpected files")
        for relative, digest in expected.items():
            path = output / relative
            if (path.is_symlink() or not path.resolve().is_relative_to(output.resolve())
                    or sha256_file(path) != digest):
                raise PreprocessingError("output_drift", f"completed artifact changed: {relative}")
        return _read_csv(output / "manifest.csv"), json.loads((output / "report.json").read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError) as exc:
        if isinstance(exc, PreprocessingError):
            raise
        raise PreprocessingError("output_drift", "existing output is not a complete verifiable bundle") from exc


def _examples(bundle: Path, rows: list[dict[str, str]], images_root: Path, config: dict) -> None:
    choices = [next((row for row in rows if row["status"] == "success" and row["label"] == label), None)
               for label in ("real", "fake")]
    choices = [row for row in choices if row is not None]
    sheet = Image.new("RGB", (960, 310 * len(choices)), "#eef2f6")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(choices):
        y = index * 310
        draw.text((16, y + 8), f"{row['label'].upper()} | parent {row['parent_image_id']} | annotation {row['annotation_id']}", fill="#162431")
        original = load_safe_image(images_root / f"{row['parent_image_id']}.jpg", config)
        annotated = original.copy()
        ImageDraw.Draw(annotated).rectangle(json.loads(row["padded_bbox"]), outline="#00dd88", width=3)
        for col, (label, panel) in enumerate((("Original", original), ("Annotation + padding", annotated),
                                           ("RGB crop: 224 x 224", Image.open(bundle / row["crop_relative_path"])))):
            with panel:
                panel.thumbnail((290, 245), Image.Resampling.LANCZOS)
                sheet.paste(panel, (col * 320 + 16, y + 46))
            draw.text((col * 320 + 16, y + 28), label, fill="#162431")
    sheet.save(bundle / "examples.png")


def preprocess(selection_csv: Path, annotations_json: Path, images_root: Path, output_root: Path,
               config_path: Path, selection_report: Path, acquisition_report: Path) -> tuple[list[dict[str, str]], dict]:
    config = load_config(config_path)
    selected, identity, raw_hashes = _inputs(selection_csv, annotations_json, images_root, config_path,
                                           selection_report, acquisition_report)
    output_root = output_root.absolute()
    if output_root.exists():
        return _verify_bundle(output_root, identity)
    # One directory rename publishes crops, manifest, report and completion marker together.
    output_root.parent.mkdir(parents=True, exist_ok=True)
    lock = output_root.with_name(output_root.name + ".lock")
    try:
        lock_handle = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise PreprocessingError("run_locked", "another run or an interrupted run holds the output lock") from exc
    try:
        with lock_handle:
            lock_handle.write(str(os.getpid()))
        if output_root.exists():
            return _verify_bundle(output_root, identity)
        with annotations_json.open(encoding="utf-8") as handle:
            annotations_by_parent = validate_annotation_graph(json.load(handle), selected)
        with tempfile.TemporaryDirectory(prefix=f".{output_root.name}-", dir=output_root.parent) as temporary:
            stage_parent = Path(temporary).resolve()
            if stage_parent.parent != output_root.parent.resolve():
                raise PreprocessingError("publication_failed", "staging directory escaped the output parent")
            bundle = stage_parent / "bundle"
            bundle.mkdir()
            rows: list[dict[str, str]] = []
            tiny = changed_faces = 0
            for selected_row in selected:
                parent_id = selected_row["parent_image_id"]
                row = dict.fromkeys(CROP_FIELDS, "")
                row.update({"schema_version": "1.1", "parent_image_id": parent_id,
                            "selected_face_record_id": selected_row["face_record_id"],
                            "label": selected_row["label"], "source_group": selected_row["source_group"],
                            "parent_relative_path": f"pilot-images/{parent_id}.jpg", "parent_sha256": raw_hashes[parent_id],
                            "preprocessing_config_sha256": identity["input_sha256"]["config"],
                            "padding_fraction": str(config["padding_fraction"]), "rounding_policy": str(config["rounding_policy"]),
                            "status": "rejected"})
                try:
                    annotation = choose_primary(annotations_by_parent[parent_id])
                    annotation_id = str(annotation["id"])
                    row.update({"sample_id": f"openforensics-v1.0.0:face:{parent_id}:{annotation_id}",
                                "annotation_id": annotation_id, "original_bbox": json.dumps(annotation["bbox"], separators=(",", ":"))})
                    with load_safe_image(images_root / f"{parent_id}.jpg", config) as image:
                        box = padded_box(annotation["bbox"], image.width, image.height, float(config["padding_fraction"]))
                        metadata = _write_crop(image, box, bundle / "crops" / f"{parent_id}.png")
                    row.update({"crop_relative_path": f"crops/{parent_id}.png", "crop_sha256": metadata["sha256"],
                                "pixel_sha256": metadata["pixel_sha256"], "padded_bbox": json.dumps(box, separators=(",", ":")),
                                "resize_width": "224", "resize_height": "224", "resize_method": "LANCZOS",
                                "color_mode": "RGB", "output_format": "PNG", "status": "success"})
                    tiny += int(min(annotation["bbox"][2:]) < 16)
                    changed_faces += int(row["sample_id"] != row["selected_face_record_id"])
                except PreprocessingError as exc:
                    if exc.code == "crop_verification":
                        raise
                    row["error_code"] = exc.code
                rows.append(row)
            accepted = [row for row in rows if row["status"] == "success"]
            if not accepted:
                raise PreprocessingError("no_crops", "all selected parents were rejected")
            counts = Counter(row["label"] for row in accepted)
            report = {
                "status": "pass" if len(accepted) == 800 else "completed_with_rejections",
                "parents": 800, "crops": len(accepted), "real": counts["real"], "fake": counts["fake"],
                "failed": 800 - len(accepted), "rejection_codes": dict(Counter(row["error_code"] for row in rows if row["status"] != "success")),
                "duplicate_crop_paths": len(accepted) - len({row["crop_relative_path"] for row in accepted}),
                "duplicate_crop_byte_hashes": len(accepted) - len({row["crop_sha256"] for row in accepted}),
                "duplicate_crop_pixel_hashes": len(accepted) - len({row["pixel_sha256"] for row in accepted}),
                "primary_face_differs_from_selection": changed_faces, "faces_with_min_dimension_below_16px": tiny,
                "preprocessing_version": config["preprocessing_version"], "pillow_version": Image.__version__,
                "input_sha256": identity["input_sha256"], "parent_paths_relative_to": "OpenForensics raw dataset root",
                "crop_paths_relative_to": "this bundle", "primary_face_policy": "largest valid bbox area, lowest numeric annotation ID on ties",
                "limitations": ["Annotation-based crops; runtime face detection is not evaluated here.",
                                "Tiny faces are retained and upscaled; resizing does not recover missing detail.",
                                "Parent IDs do not establish identity or generator independence.",
                                "Near-duplicate grouping, train/validation/test splits and model training are not part of this run."],
            }
            with (bundle / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CROP_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            _write_json(bundle / "report.json", report)
            _examples(bundle, rows, images_root, config)
            # Detect source/config changes during generation before publishing the bundle.
            _, final_identity, _ = _inputs(selection_csv, annotations_json, images_root, config_path,
                                          selection_report, acquisition_report)
            if final_identity != identity:
                raise PreprocessingError("source_drift", "inputs changed while generating crops")
            artifacts = {path.relative_to(bundle).as_posix(): sha256_file(path)
                         for path in sorted(bundle.rglob("*")) if path.is_file()}
            _write_json(bundle / "completion.json", {"identity": identity, "artifact_sha256": artifacts})
            try:
                os.rename(bundle, output_root)
            except OSError as exc:
                raise PreprocessingError("publication_failed", "could not publish the complete bundle; existing outputs are preserved") from exc
        return rows, report
    finally:
        lock.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish a verified, immutable OpenForensics primary-face crop bundle.")
    for name in ("selection-csv", "selection-report", "acquisition-report", "annotations", "images-root", "output-root", "config"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    try:
        _, report = preprocess(args.selection_csv, args.annotations, args.images_root, args.output_root,
                               args.config, args.selection_report, args.acquisition_report)
    except (PreprocessingError, OSError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
