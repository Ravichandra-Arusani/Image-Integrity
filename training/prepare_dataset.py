from __future__ import annotations
import argparse
from pathlib import Path
from training.dataset_pipeline import prepare_dataset

parser = argparse.ArgumentParser(description="Create immutable ImageIntegrity dataset audit artifacts.")
parser.add_argument("--input", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
args = parser.parse_args()
print(prepare_dataset(args.input, args.config, args.output_dir))
