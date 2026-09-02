from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.annotations.openforensics import OpenForensicsCocoInspector, markdown_report

parser = argparse.ArgumentParser(description="Inspect OpenForensics COCO annotations without assigning labels.")
parser.add_argument("--annotations", type=Path, required=True)
parser.add_argument("--report-json", type=Path)
parser.add_argument("--report-markdown", type=Path)
args = parser.parse_args()
report = OpenForensicsCocoInspector().inspect(args.annotations)
if args.report_json:
    args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
if args.report_markdown:
    args.report_markdown.write_text(markdown_report(report), encoding="utf-8")
print(json.dumps(report, indent=2, sort_keys=True))
