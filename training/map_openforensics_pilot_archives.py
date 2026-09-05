from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from training.openforensics_archive_mapping import immutable_write, list_remote_members, load_annotation_member_path_transform, load_archive_specs, map_selected_rows, validate_map_rows

parser = argparse.ArgumentParser(description="Map the sealed OpenForensics pilot through remote ZIP central directories only.")
parser.add_argument("--selection-csv", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--map-csv", required=True, type=Path)
parser.add_argument("--report-json", required=True, type=Path)
parser.add_argument("--report-markdown", required=True, type=Path)
args = parser.parse_args()
with args.selection_csv.open(newline="", encoding="utf-8") as handle:
    selected = list(csv.DictReader(handle))
specs = load_archive_specs(args.config)
members = {spec.name: list_remote_members(spec)[0] for spec in specs}
transform = load_annotation_member_path_transform(args.config)
rows = map_selected_rows(selected, specs, members, annotation_to_member_path=transform)
validate_map_rows(rows)
output = __import__("io").StringIO(newline="")
writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
csv_bytes = output.getvalue().encode("utf-8")
report = {"report_version": "1.0", "processed_selected_records": len(rows), "mapped_records": len(rows), "unmapped_records": 0, "ambiguous_records": 0, "unsafe_member_records": 0, "map_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(), "mapping_status": "pass"}
markdown = f"# OpenForensics Pilot Archive Map\n\n- Processed selected records: {len(rows)}\n- Mapping status: **pass**\n- Map CSV SHA-256: `{report['map_csv_sha256']}`\n"
immutable_write({args.map_csv: csv_bytes, args.report_json: (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(), args.report_markdown: markdown.encode()})
print(json.dumps(report, indent=2, sort_keys=True))
