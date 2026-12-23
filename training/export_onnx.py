from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchvision import models

from training.train import REPO_ROOT, TrainingError, file_sha256


def export(run_dir: Path, output_path: Path) -> dict:
    run_metadata_path = run_dir / "metadata.json"
    checkpoint_path = run_dir / "best.pt"
    if not run_metadata_path.is_file() or not checkpoint_path.is_file():
        raise TrainingError("A completed M01 run with metadata and best.pt is required.")
    run = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    if run.get("status") != "complete" or run.get("run_kind") != "M01_baseline":
        raise TrainingError("Only a completed M01 baseline can be exported.")
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != run.get("checkpoint", {}).get("sha256"):
        raise TrainingError("Selected checkpoint checksum does not match the training metadata.")
    if output_path.exists():
        raise TrainingError(f"Refusing to overwrite an existing ONNX model: {output_path}")

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    example = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="imageintegrity-", suffix=".onnx", dir=output_path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.onnx.export(
            model,
            example,
            str(temporary),
            input_names=["images"],
            output_names=["fake_logit"],
            dynamic_axes={"images": {0: "batch"}, "fake_logit": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        graph = onnx.load(str(temporary))
        onnx.checker.check_model(graph)

        # Verify exported logits against PyTorch on a deterministic synthetic tensor,
        # without opening or reusing any evaluation samples.
        validation_input = torch.linspace(-1.0, 1.0, 3 * 224 * 224, dtype=torch.float32).reshape(1, 3, 224, 224)
        with torch.inference_mode():
            expected = model(validation_input).cpu().numpy()
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        actual = session.run(["fake_logit"], {"images": validation_input.numpy()})[0]
        maximum_error = float(np.max(np.abs(expected - actual)))
        if not np.allclose(expected, actual, rtol=1e-4, atol=1e-5):
            raise TrainingError(f"ONNX output does not match PyTorch (max absolute error {maximum_error}).")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)

    manifest = {
        "experiment_id": "M01",
        "architecture": run["architecture"],
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "onnx_model": str(output_path),
        "onnx_sha256": file_sha256(output_path),
        "input": {"name": "images", "shape": ["batch", 3, 224, 224], "dtype": "float32", "normalization": run["preprocessing"]},
        "output": {"name": "fake_logit", "meaning": "logit for fake class; sigmoid produces probability"},
        "export_validation": {"runtime": "onnxruntime CPU", "synthetic_input_max_abs_error": maximum_error},
    }
    manifest_path = run_dir / "deployment.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a completed M01 checkpoint for the FastAPI ONNX inference path.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "models" / "imageintegrity_v1.onnx")
    args = parser.parse_args()
    try:
        result = export(args.run_dir.resolve(), args.output.resolve())
    except (OSError, RuntimeError, TrainingError, ValueError) as exc:
        parser.exit(1, f"ONNX export stopped: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
