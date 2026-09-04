from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.openforensics_selection import SelectionError, select_openforensics_faces

parser = argparse.ArgumentParser(description="Create an immutable annotation-only OpenForensics pilot selection.")
parser.add_argument("--annotations", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--selection-csv", required=True, type=Path)
parser.add_argument("--report-json", required=True, type=Path)
parser.add_argument("--report-markdown", required=True, type=Path)
args = parser.parse_args()
try:
    report = select_openforensics_faces(
        args.annotations, args.config, args.selection_csv, args.report_json, args.report_markdown
    )
except SelectionError as error:
    parser.error(str(error))
print(json.dumps(report, indent=2, sort_keys=True))
