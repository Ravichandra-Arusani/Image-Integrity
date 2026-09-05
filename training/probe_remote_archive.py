from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from training.openforensics_archive_mapping import ArchiveMappingError, RedirectBlocked, load_archive_specs, probe_archive


def run_probes(config_path: Path) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for spec in load_archive_specs(config_path):
        try:
            result = probe_archive(spec)
            reported_size = result["content_length"]
            if reported_size != spec.size_bytes:
                raise ArchiveMappingError(f"Configured and reported archive sizes differ for {spec.name}.")
            results.append({"archive_name": spec.name, "configured_size_bytes": spec.size_bytes, "reported_size_bytes": reported_size, "http_status": result["http_status"], "requested_range": f"bytes=0-{result['requested_bytes'] - 1}", "returned_content_range": result["content_range"], "returned_bytes": result["returned_bytes"], "range_supported": result["range_supported"], "redirect_count": 0, "redirect_hosts": [], "requests_used": 1, "metadata_bytes_received": result["returned_bytes"], "probe_status": "pass", "failure_reason": ""})
        except RedirectBlocked as error:
            raise ArchiveMappingError(f"Probe blocked by unexpected redirect host: {error.host}") from error
    return results


def _atomic_immutable_write(outputs: dict[Path, bytes]) -> None:
    for path, payload in outputs.items():
        if path.exists() and path.read_bytes() != payload:
            raise ArchiveMappingError(f"Refusing to overwrite immutable probe report: {path}")
    temporary: list[tuple[Path, Path]] = []
    try:
        for path, payload in outputs.items():
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            temporary.append((Path(temporary_name), path))
        for temporary_path, path in temporary:
            os.replace(temporary_path, path)
    finally:
        for temporary_path, _ in temporary:
            temporary_path.unlink(missing_ok=True)


def _markdown(results: list[dict[str, object]]) -> bytes:
    lines = ["# OpenForensics Bounded Range Probes", "", "| Archive | Status | HTTP | Returned bytes | Requests | Metadata bytes |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {item['archive_name']} | {item['probe_status']} | {item['http_status']} | {item['returned_bytes']} | {item['requests_used']} | {item['metadata_bytes_received']} |" for item in results)
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded HTTP range capability probes for configured OpenForensics Train archives.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--report-markdown", required=True, type=Path)
    args = parser.parse_args()
    try:
        results = run_probes(args.config)
        report = {"report_version": "1.0", "probe_status": "pass", "archives": results}
        _atomic_immutable_write({args.report_json: (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"), args.report_markdown: _markdown(results)})
    except ArchiveMappingError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
