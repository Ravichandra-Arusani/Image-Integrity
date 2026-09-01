from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Placeholder entry point for ImageIntegrity training runs."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment configuration file.",
    )
    args = parser.parse_args()
    print(
        "Training entry point scaffolded successfully. "
        f"Next step: wire {args.config} into the PyTorch training pipeline."
    )


if __name__ == "__main__":
    main()

