from __future__ import annotations
import argparse
from pathlib import Path
from training.dataset_pipeline import create_splits

parser = argparse.ArgumentParser(description="Create immutable group-aware dataset splits.")
parser.add_argument("--manifest", required=True, type=Path)
parser.add_argument("--near-duplicates", required=True, type=Path)
parser.add_argument("--output-dir", required=True, type=Path)
parser.add_argument("--seed", type=int, default=20260901)
parser.add_argument("--near-policy", choices=("block", "group"), default="block")
args = parser.parse_args()
create_splits(args.manifest, args.near_duplicates, args.output_dir, args.seed, args.near_policy)
print("Split creation: PASS")
