from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from training.train import (
    CROP_DIR,
    LABELS,
    REPO_ROOT,
    SPLIT_DIR,
    FaceCrops,
    TrainingError,
    atomic_json,
    file_sha256,
    load_config,
    load_crop,
    seed_execution,
)

TEST_SHA256 = "c4ce0530dbf38a65ff116be4545f8b938e238f69704495904d9eb6573b5cf93b"


def evaluate(run_dir: Path, data_root: Path, device_name: str) -> dict:
    metadata_path = run_dir / "metadata.json"
    checkpoint_path = run_dir / "best.pt"
    if not metadata_path.is_file() or not checkpoint_path.is_file():
        raise TrainingError("Run metadata and selected best.pt checkpoint are required.")
    run = json.loads(metadata_path.read_text(encoding="utf-8"))
    if run.get("status") != "complete" or run.get("run_kind") != "M01_baseline":
        raise TrainingError("Only a completed M01 baseline can be evaluated.")
    if run.get("test_evaluation") is not None:
        raise TrainingError("This run already has a sealed test evaluation; refusing a second evaluation.")
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != run.get("checkpoint", {}).get("sha256"):
        raise TrainingError("Selected checkpoint checksum does not match the training metadata.")

    test_manifest = data_root / SPLIT_DIR / "test.csv"
    manifest_bytes = test_manifest.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != TEST_SHA256:
        raise TrainingError("Sealed test CSV checksum mismatch; refusing evaluation.")
    with test_manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if Counter(row["label"] for row in rows) != {"real": 60, "fake": 60}:
        raise TrainingError("Sealed test set must contain exactly 60 real and 60 fake images.")

    # Verify every test input before opening the checkpoint for inference.
    seen: set[str] = set()
    crop_root = data_root / CROP_DIR
    for row in rows:
        if row["image_id"] in seen:
            raise TrainingError(f"Duplicate test image ID: {row['image_id']}")
        seen.add(row["image_id"])
        with load_crop(crop_root, row):
            pass

    device = torch.device(device_name)
    seed_execution(run["seed"])
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()

    config = load_config(REPO_ROOT / "training" / "config.example.json")
    dataset = FaceCrops(crop_root, rows, training=False)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    criterion = nn.BCEWithLogitsLoss()
    targets: list[int] = []
    probabilities: list[float] = []
    total_loss = 0.0
    started = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            targets.extend(int(value) for value in labels.cpu().tolist())
            probabilities.extend(float(value) for value in torch.sigmoid(logits).cpu().tolist())
    duration = time.perf_counter() - started

    y = np.asarray(targets)
    p = np.asarray(probabilities)
    predicted = (p >= run["threshold"]).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0
    )
    metrics = {
        "status": "complete",
        "experiment_id": "M01",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "test_manifest_sha256": manifest_hash,
        "test_samples": len(rows),
        "test_labels": dict(Counter(row["label"] for row in rows)),
        "threshold": run["threshold"],
        "positive_class": "fake",
        "loss": total_loss / len(rows),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "roc_auc": float(roc_auc_score(y, p)),
        "confusion_matrix": {
            "axes": "rows=true, columns=predicted; order=[real,fake]",
            "counts": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        },
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(("real", "fake"))
        },
        "inference": {
            "device": str(device),
            "elapsed_seconds_including_crop_load": duration,
            "milliseconds_per_image_including_crop_load": duration * 1000 / len(rows),
        },
        "preprocessing": run["preprocessing"],
    }

    prediction_path = run_dir / "test-predictions.csv"
    with prediction_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image_id", "label", "probability_fake", "predicted_label", "correct"))
        writer.writeheader()
        for row, target, probability, prediction in zip(rows, targets, probabilities, predicted, strict=True):
            writer.writerow({
                "image_id": row["image_id"],
                "label": row["label"],
                "probability_fake": f"{probability:.8f}",
                "predicted_label": "fake" if prediction else "real",
                "correct": str(int(target == prediction)).lower(),
            })
    metrics_path = run_dir / "test-metrics.json"
    with metrics_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")
    run["test_evaluation"] = {
        "metrics_file": metrics_path.name,
        "predictions_file": prediction_path.name,
        "test_manifest_sha256": manifest_hash,
        "checkpoint_sha256": checkpoint_hash,
    }
    atomic_json(metadata_path, run)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one completed M01 checkpoint on the sealed test split once.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        result = evaluate(args.run_dir.resolve(), args.data_root.resolve(), args.device)
    except (OSError, RuntimeError, TrainingError, ValueError) as exc:
        parser.exit(1, f"Test evaluation stopped: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
