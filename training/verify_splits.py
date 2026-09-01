from __future__ import annotations
import argparse
from pathlib import Path
from training.dataset_pipeline import verify_splits

parser = argparse.ArgumentParser(description="Verify ImageIntegrity split isolation.")
parser.add_argument("--manifest", required=True, type=Path)
parser.add_argument("--manifest-dir", required=True, type=Path)
args = parser.parse_args()
print(verify_splits(args.manifest, args.manifest_dir))
