from __future__ import annotations

import csv
import hashlib
import io
import json
import stat
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable
from urllib.parse import quote, urljoin, urlparse

import requests
import yaml
from jsonschema import Draft202012Validator
from remotezip import RemoteZip

RECORD_ID = "5528418"
ALLOWED_HOSTS = frozenset({"zenodo.org", "www.zenodo.org"})
PROBE_MAX_BYTES = 64 * 1024
CENTRAL_DIRECTORY_MAX_BYTES = 16 * 1024 * 1024
TOTAL_METADATA_MAX_BYTES = 64 * 1024 * 1024
MAX_RANGE_REQUESTS = 16
MAX_REDIRECTS = 3
TIMEOUT = (10, 30)
MAX_COMPRESSION_RATIO = 1000
MAP_FIELDS = ["parent_image_id", "file_name", "label", "archive_name", "archive_size_bytes", "archive_md5", "member_name", "compressed_size", "uncompressed_size", "crc32", "compression_method", "mapping_basis", "mapping_status"]


class ArchiveMappingError(ValueError):
    pass


class RedirectBlocked(ArchiveMappingError):
    def __init__(self, host: str):
        super().__init__(f"Redirect to unapproved host: {host}")
        self.host = host


@dataclass(frozen=True)
class ArchiveSpec:
    name: str
    size_bytes: int
    md5: str


@dataclass
class RangeBudget:
    response_max_bytes: int
    total_max_bytes: int = TOTAL_METADATA_MAX_BYTES
    max_requests: int = MAX_RANGE_REQUESTS
    requests: int = 0
    metadata_bytes: int = 0

    def charge(self, size: int) -> None:
        if size < 0 or size > self.response_max_bytes:
            raise ArchiveMappingError(f"Range response exceeds configured limit: {size} bytes.")
        if self.requests >= self.max_requests:
            raise ArchiveMappingError("Range request budget exceeded.")
        if self.metadata_bytes + size > self.total_max_bytes:
            raise ArchiveMappingError("Total metadata byte budget exceeded.")
        self.requests += 1
        self.metadata_bytes += size


def load_archive_specs(config_path: Path) -> list[ArchiveSpec]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    mapping = config.get("archive_mapping", {})
    if mapping.get("canonical_record_id") != RECORD_ID or set(mapping.get("allowed_hosts", [])) != set(ALLOWED_HOSTS):
        raise ArchiveMappingError("Archive mapping configuration does not use the approved Zenodo record and hosts.")
    specs = [ArchiveSpec(item["name"], int(item["size_bytes"]), item["md5"]) for item in mapping.get("train_archives", [])]
    if len(specs) != 5 or any("/" in spec.name or "\\" in spec.name for spec in specs):
        raise ArchiveMappingError("Exactly five safe Train archive filenames are required.")
    return specs


def load_annotation_member_path_transform(config_path: Path) -> Callable[[str], str]:
    """Load the one audited annotation-to-archive path transformation.

    The archive diagnostic established that all official Train members omit only
    the leading ``Images/`` used by the annotation file.  This is deliberately
    not a general path normalization or basename lookup.
    """
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    transform = config.get("archive_mapping", {}).get("annotation_member_path_transform", {})
    if transform != {"version": "strip-images-prefix-v1", "annotation_prefix": "Images/"}:
        raise ArchiveMappingError("Archive member path transformation is not the audited OpenForensics prefix rule.")

    def transform_path(annotation_path: str) -> str:
        normalized = _normalized_member_name(annotation_path)
        if not normalized.startswith("Images/"):
            raise ArchiveMappingError(f"Annotation path does not use the audited Images/ prefix: {annotation_path}")
        return _normalized_member_name(normalized.removeprefix("Images/"))

    return transform_path


def canonical_archive_url(spec: ArchiveSpec) -> str:
    if spec.name not in {f"Train_part_{index}.zip" for index in range(1, 6)}:
        raise ArchiveMappingError("Archive filename is not approved.")
    return f"https://zenodo.org/records/{RECORD_ID}/files/{quote(spec.name, safe='')}?download=1"


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS or parsed.username or parsed.password or parsed.port or parsed.fragment:
        raise ArchiveMappingError("Remote URL violates the approved HTTPS endpoint policy.")
    if parsed.hostname and parsed.hostname.replace(".", "").isdigit():
        raise ArchiveMappingError("IP-literal archive hosts are not allowed.")


def _parse_content_range(value: str) -> tuple[int, int, int]:
    try:
        unit, span = value.split(" ", 1); byte_range, total = span.split("/", 1); start, end = byte_range.split("-", 1)
        if unit != "bytes":
            raise ValueError
        start_i, end_i, total_i = int(start), int(end), int(total)
        if start_i < 0 or end_i < start_i or total_i <= end_i:
            raise ValueError
        return start_i, end_i, total_i
    except (ValueError, AttributeError) as exc:
        raise ArchiveMappingError("Malformed Content-Range response.") from exc


class BoundedRaw:
    def __init__(self, raw: object, expected: int):
        self._raw, self._remaining = raw, expected

    def read(self, size: int = -1, *args: object, **kwargs: object) -> bytes:
        if size < 0 or size > self._remaining:
            size = self._remaining
        data = self._raw.read(size, *args, **kwargs)
        if len(data) > self._remaining:
            self.close(); raise ArchiveMappingError("Range body exceeded the approved response size.")
        self._remaining -= len(data)
        return data

    def close(self) -> None:
        self._raw.close()

    def __getattr__(self, name: str) -> object:
        return getattr(self._raw, name)


class ControlledRangeSession:
    """The only HTTP surface supplied to RemoteZip; it accepts metadata ranges only."""

    def __init__(self, budget: RangeBudget):
        self.budget = budget
        self._session = requests.Session()

    def close(self) -> None:
        self._session.close()

    def head(self, url: str, **kwargs: object) -> requests.Response:
        _validate_url(url)
        response = self._session.head(url, allow_redirects=False, timeout=TIMEOUT, **kwargs)
        if response.is_redirect:
            self._raise_redirect(url, response)
        if response.status_code != 200:
            response.close(); raise ArchiveMappingError(f"Expected HTTP 200 for metadata HEAD, got {response.status_code}.")
        return response

    def get(self, url: str, *, stream: bool = True, headers: dict[str, str] | None = None, **kwargs: object) -> requests.Response:
        _validate_url(url)
        request_headers = dict(headers or {})
        range_header = request_headers.get("Range")
        if not range_header or not range_header.startswith("bytes="):
            raise ArchiveMappingError("RemoteZip request did not contain a bounded Range header.")
        response = self._session.get(url, stream=True, headers=request_headers, allow_redirects=False, timeout=TIMEOUT, **kwargs)
        if response.is_redirect:
            self._raise_redirect(url, response)
        if response.status_code != 206:
            response.close(); raise ArchiveMappingError(f"Expected HTTP 206 for range request, got {response.status_code}.")
        start, end, _ = _parse_content_range(response.headers.get("Content-Range", ""))
        expected = end - start + 1
        if range_header.startswith("bytes=-"):
            if expected != int(range_header[7:]):
                response.close(); raise ArchiveMappingError("Suffix range and returned range do not agree.")
        else:
            requested_start, requested_end = (int(value) for value in range_header[6:].split("-", 1))
            if (start, end) != (requested_start, requested_end):
                response.close(); raise ArchiveMappingError("Requested and returned byte ranges do not agree.")
        if response.headers.get("Content-Length") and int(response.headers["Content-Length"]) != expected:
            response.close(); raise ArchiveMappingError("Content-Length and Content-Range do not agree.")
        self.budget.charge(expected)
        response.raw = BoundedRaw(response.raw, expected)
        return response

    def _raise_redirect(self, url: str, response: requests.Response) -> None:
        location = response.headers.get("Location", "")
        host = urlparse(urljoin(url, location)).hostname or ""
        response.close()
        raise RedirectBlocked(host)


def probe_archive(spec: ArchiveSpec) -> dict[str, object]:
    budget = RangeBudget(response_max_bytes=PROBE_MAX_BYTES, total_max_bytes=PROBE_MAX_BYTES, max_requests=1)
    session = ControlledRangeSession(budget)
    try:
        response = session.get(canonical_archive_url(spec), headers={"Range": f"bytes=0-{PROBE_MAX_BYTES - 1}"})
        try:
            body = response.raw.read()
            if len(body) != PROBE_MAX_BYTES:
                raise ArchiveMappingError("Probe body length does not match the bounded request.")
            start, end, total = _parse_content_range(response.headers["Content-Range"])
            return {"archive_name": spec.name, "http_status": response.status_code, "content_length": total, "accept_ranges": response.headers.get("Accept-Ranges", ""), "range_supported": True, "content_range": f"bytes {start}-{end}/{total}", "requested_bytes": PROBE_MAX_BYTES, "returned_bytes": len(body), "redirect_host": ""}
        finally:
            response.close()
    finally:
        session.close()


def _normalized_member_name(name: str) -> str:
    normalized = unicodedata.normalize("NFC", name.replace("\\", "/"))
    posix, windows = PurePosixPath(normalized), PureWindowsPath(normalized)
    if not normalized or "\x00" in normalized or posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts or ".." in windows.parts:
        raise ArchiveMappingError("Unsafe ZIP member path.")
    return normalized


def safe_member_index(infos: list[object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for info in infos:
        name = _normalized_member_name(info.filename)
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR} or stat.S_ISLNK(mode) or info.flag_bits & 0x41 or info.compress_type not in {0, 8}:
            raise ArchiveMappingError("Unsafe, encrypted, or unsupported ZIP member.")
        if info.file_size < 0 or info.compress_size < 0 or (info.file_size and not info.compress_size) or (info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO):
            raise ArchiveMappingError("Suspicious ZIP member size metadata.")
        if name in result:
            raise ArchiveMappingError("Duplicate normalized ZIP member name.")
        result[name] = info
    return result


def list_remote_members(spec: ArchiveSpec) -> tuple[dict[str, object], RangeBudget]:
    budget = RangeBudget(response_max_bytes=CENTRAL_DIRECTORY_MAX_BYTES)
    session = ControlledRangeSession(budget)
    try:
        with RemoteZip(canonical_archive_url(spec), session=session, initial_buffer_size=PROBE_MAX_BYTES) as archive:
            return safe_member_index(archive.infolist()), budget
    finally:
        session.close()


def map_selected_rows(selected_rows: list[dict[str, str]], specs: list[ArchiveSpec], members: dict[str, dict[str, object]], *, annotation_to_member_path: Callable[[str], str] | None = None) -> list[dict[str, str]]:
    if len(selected_rows) != 800 or len({row["parent_image_id"] for row in selected_rows}) != 800:
        raise ArchiveMappingError("Archive mapping requires exactly 800 unique selected parents.")
    locations: dict[str, list[tuple[ArchiveSpec, object]]] = {}
    for spec in specs:
        for name, info in members[spec.name].items():
            locations.setdefault(name, []).append((spec, info))
    if any(len(found) > 1 for found in locations.values()):
        raise ArchiveMappingError("A normalized member name occurs in multiple archives.")
    rows: list[dict[str, str]] = []
    for selected in sorted(selected_rows, key=lambda row: (row["label"], row["parent_image_id"])):
        member_path = annotation_to_member_path(selected["file_name"]) if annotation_to_member_path else selected["file_name"]
        found = locations.get(member_path, [])
        if len(found) != 1:
            raise ArchiveMappingError(f"Selected file is not mapped exactly once: {selected['file_name']}")
        spec, info = found[0]
        rows.append({"parent_image_id": selected["parent_image_id"], "file_name": selected["file_name"], "label": selected["label"], "archive_name": spec.name, "archive_size_bytes": str(spec.size_bytes), "archive_md5": spec.md5, "member_name": _normalized_member_name(info.filename), "compressed_size": str(info.compress_size), "uncompressed_size": str(info.file_size), "crc32": f"{info.CRC:08x}", "compression_method": str(info.compress_type), "mapping_basis": "remote-zip-central-directory", "mapping_status": "mapped"})
    return rows


def validate_map_rows(rows: list[dict[str, str]]) -> None:
    schema = json.loads((Path(__file__).parent / "schemas" / "openforensics-archive-map-v1.schema.json").read_text(encoding="utf-8"))
    errors = [error.message for row in rows for error in Draft202012Validator(schema).iter_errors(row)]
    if errors:
        raise ArchiveMappingError(errors[0])


def immutable_write(outputs: dict[Path, bytes]) -> None:
    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise ArchiveMappingError(f"Refusing to overwrite immutable artifact: {path}")
    for path, data in outputs.items():
        if not path.exists(): path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
