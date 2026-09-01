from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.annotations.openforensics import OpenForensicsCocoInspector

parser = argparse.ArgumentParser(description="Inspect OpenForensics COCO annotations without assigning labels.")
parser.add_argument("--annotations", type=Path, required=True)
parser.add_argument("--report-json", type=Path)
parser.add_argument("--report-markdown", type=Path)
args = parser.parse_args()
report = OpenForensicsCocoInspector().inspect(args.annotations)
if args.report_json:
    args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
if args.report_markdown:
    lines = ["# OpenForensics Annotation Inspection", "", f"- Images: {report['images']}", f"- Annotations: {report['annotations']}", f"- Label mapping: {report['label_mapping']}", "", "## Categories", ""]
    lines.extend(f"- `{item['id']}`: {item['name']} ({item['annotation_count']} annotations)" for item in report["categories"])
    args.report_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2, sort_keys=True))
