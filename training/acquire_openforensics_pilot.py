from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image, UnidentifiedImageError
from remotezip import RemoteZip

from training.openforensics_archive_mapping import (
    ArchiveMappingError,
    ControlledRangeSession,
    RangeBudget,
    canonical_archive_url,
    load_archive_specs,
    safe_member_index,
)
from training.openforensics_selection import sha256_file

IMAGE_RESPONSE_MAX_BYTES = 16 * 1024 * 1024
ARCHIVE_MEMBER_MAX_BYTES = 512 * 1024 * 1024
ARCHIVE_MEMBER_MAX_REQUESTS = 1000
REQUIRED_COUNT = 800


class AcquisitionError(ValueError):
    pass


def _safe_relative_name(value: str) -> str:
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if not value or "\x00" in value or posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts or ".." in windows.parts:
        raise AcquisitionError("Unsafe mapped member path.")
    return value.replace("\\", "/")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_sealed_inputs(selection_csv: Path, selection_report: Path, map_csv: Path, map_report: Path, config: Path) -> list[dict[str, str]]:
    selection = json.loads(selection_report.read_text(encoding="utf-8"))
    archive_map = json.loads(map_report.read_text(encoding="utf-8"))
    if sha256_file(selection_csv) != selection.get("selection_csv_sha256"):
        raise AcquisitionError("Selection CSV checksum does not match its sealed report.")
    if sha256_file(map_csv) != archive_map.get("map_csv_sha256"):
        raise AcquisitionError("Archive map checksum does not match its sealed report.")
    if archive_map.get("mapping_status") != "pass" or archive_map.get("mapped_records") != REQUIRED_COUNT:
        raise AcquisitionError("Archive map report is not a sealed 800-record pass.")
    selection_rows, map_rows = _read_csv(selection_csv), _read_csv(map_csv)
    if len(selection_rows) != REQUIRED_COUNT or len(map_rows) != REQUIRED_COUNT:
        raise AcquisitionError("Selection and archive map must each contain exactly 800 rows.")
    selected = {(row["parent_image_id"], row["file_name"], row["label"]) for row in selection_rows}
    mapped = {(row["parent_image_id"], row["file_name"], row["label"]) for row in map_rows}
    if selected != mapped or len({row["parent_image_id"] for row in map_rows}) != REQUIRED_COUNT:
        raise AcquisitionError("Archive map does not exactly cover the sealed selection.")
    specs = {spec.name: spec for spec in load_archive_specs(config)}
    for row in map_rows:
        _safe_relative_name(row["member_name"])
        spec = specs.get(row["archive_name"])
        if not spec or row["archive_size_bytes"] != str(spec.size_bytes) or row["archive_md5"] != spec.md5:
            raise AcquisitionError("Archive configuration differs from the sealed archive map.")
        if row["mapping_status"] != "mapped" or row["mapping_basis"] != "remote-zip-central-directory":
            raise AcquisitionError("Archive map contains a non-mapped or unapproved row.")
    return map_rows


def _destination(root: Path, row: dict[str, str]) -> Path:
    # Parent ID is the safe, stable local identity; do not replay remote paths locally.
    parent_id = row["parent_image_id"]
    if not parent_id.isdecimal():
        raise AcquisitionError("Unsafe parent image ID.")
    target = root / "pilot-images" / f"{parent_id}.jpg"
    try:
        target.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise AcquisitionError("Destination escapes the approved dataset directory.") from exc
    return target


def validate_jpeg(path: Path) -> dict[str, object]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.format != "JPEG" or image.width <= 0 or image.height <= 0:
                raise AcquisitionError("Downloaded member is not a valid JPEG image.")
            image.load()
            return {"sha256": sha256_file(path), "width": image.width, "height": image.height, "format": image.format}
    except (OSError, UnidentifiedImageError) as exc:
        raise AcquisitionError("Downloaded member cannot be decoded as JPEG.") from exc


def _write_member(archive: RemoteZip, info: object, target: Path) -> dict[str, object]:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
        with archive.open(info) as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                handle.write(chunk)
    try:
        if temporary.stat().st_size != info.file_size:
            raise AcquisitionError("Downloaded member size differs from sealed central-directory metadata.")
        metadata = validate_jpeg(temporary)
        os.replace(temporary, target)
        return metadata
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def acquire(rows: list[dict[str, str]], config: Path, dataset_root: Path) -> dict[str, object]:
    specs = {spec.name: spec for spec in load_archive_specs(config)}
    verified, failures, records = 0, [], []
    labels = Counter(row["label"] for row in rows)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["archive_name"], []).append(row)
    for archive_name in sorted(grouped):
        spec = specs[archive_name]
        budget = RangeBudget(IMAGE_RESPONSE_MAX_BYTES, ARCHIVE_MEMBER_MAX_BYTES, ARCHIVE_MEMBER_MAX_REQUESTS)
        session = ControlledRangeSession(budget)
        try:
            with RemoteZip(canonical_archive_url(spec), session=session) as archive:
                index = safe_member_index(archive.infolist())
                for row in sorted(grouped[archive_name], key=lambda item: item["member_name"]):
                    target = _destination(dataset_root, row)
                    try:
                        existing = validate_jpeg(target) if target.exists() else None
                        if existing:
                            verified += 1; records.append({"parent_image_id": row["parent_image_id"], "sha256": existing["sha256"], "status": "previously_verified"}); continue
                        info = index.get(row["member_name"])
                        if info is None or str(info.compress_size) != row["compressed_size"] or str(info.file_size) != row["uncompressed_size"] or f"{info.CRC:08x}" != row["crc32"]:
                            raise AcquisitionError("Remote member metadata differs from sealed archive map.")
                        metadata = _write_member(archive, info, target)
                        verified += 1; records.append({"parent_image_id": row["parent_image_id"], "sha256": metadata["sha256"], "status": "downloaded"})
                    except Exception as exc:
                        failures.append({"parent_image_id": row["parent_image_id"], "member_name": row["member_name"], "reason": str(exc)})
                        return _report("failed", rows, dataset_root, verified, 0, failures, labels, records)
        finally:
            session.close()
    return _report("pass", rows, dataset_root, verified, 0, [], labels, records)


def _report(status: str, rows: list[dict[str, str]], dataset_root: Path, validated: int, source_integrity_failures: int, failures: list[dict[str, str]], labels: Counter[str], records: list[dict[str, str]]) -> dict[str, object]:
    destinations = {_destination(dataset_root, row) for row in rows}
    return {
        "status": status,
        "requested": REQUIRED_COUNT,
        "downloaded_or_previously_verified": validated,
        "validated": validated,
        "missing": REQUIRED_COUNT - validated,
        "corrupt": len(failures),
        "unsafe": 0,
        "unexpected": 0,
        "source_integrity_failures": source_integrity_failures,
        "temporary_files_remaining": len(list((dataset_root / "pilot-images").glob("*.part"))),
        "labels": dict(sorted(labels.items())),
        "unique_sample_ids": len({row["parent_image_id"] for row in rows}),
        "unique_destination_paths": len(destinations),
        "map_agreement_records": len(rows),
        "sha256_populated_records": sum(1 for row in records if len(str(row.get("sha256", ""))) == 64),
        "failures": failures,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire only sealed OpenForensics pilot ZIP members.")
    parser.add_argument("--selection-csv", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--map-csv", required=True, type=Path)
    parser.add_argument("--map-report", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    args = parser.parse_args()
    rows = verify_sealed_inputs(args.selection_csv, args.selection_report, args.map_csv, args.map_report, args.config)
    result = acquire(rows, args.config, args.dataset_root)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
