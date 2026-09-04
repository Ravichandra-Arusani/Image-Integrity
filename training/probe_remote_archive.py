from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.openforensics_archive_mapping import RedirectBlocked, load_archive_specs, probe_archive

parser = argparse.ArgumentParser(description="Run bounded HTTP range capability probes for configured OpenForensics Train archives.")
parser.add_argument("--config", required=True, type=Path)
args = parser.parse_args()
results = []
for spec in load_archive_specs(args.config):
    try:
        results.append(probe_archive(spec))
    except RedirectBlocked as error:
        results.append({"archive_name": spec.name, "range_supported": False, "redirect_host": error.host, "error": "unapproved redirect host"})
print(json.dumps(results, indent=2, sort_keys=True))
