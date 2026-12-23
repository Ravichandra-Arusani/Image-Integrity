from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import imagehash
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from training.train import REPO_ROOT, TrainingError, file_sha256

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]


def evaluate(manifest_path: Path, dataset_root: Path, run_dir: Path, model_path: Path, deployment_path: Path,
             batch_size: int) -> dict:
    if run_dir.exists():
        raise TrainingError(f"Output directory already exists; refusing a second external evaluation: {run_dir}")
    if batch_size < 1 or batch_size > 128:
        raise TrainingError("batch size must be between 1 and 128.")
    report_path = manifest_path.parent / "selection-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_hash = file_sha256(manifest_path)
    if manifest_hash != report.get("manifest_sha256"):
        raise TrainingError("External sample manifest checksum mismatch.")
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    model_hash = file_sha256(model_path)
    if model_hash != deployment.get("onnx_sha256"):
        raise TrainingError("M01 ONNX model checksum does not match its export manifest.")

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(row["label"] for row in rows)
    if counts != Counter({"real": 250, "fake": 250}) or len(rows) != 500:
        raise TrainingError(f"ext-eval-v1 must contain exactly 250 real and 250 fake images; found {dict(counts)}.")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    images: list[np.ndarray] = []
    targets: list[int] = []
    probabilities: list[float] = []
    started = time.perf_counter()

    def infer_batch() -> None:
        if not images:
            return
        tensor = np.concatenate(images, axis=0).astype(np.float32, copy=False)
        logits = np.asarray(session.run([output_name], {input_name: tensor})[0], dtype=np.float32).reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        probabilities.extend(float(value) for value in probs)
        images.clear()

    for row in rows:
        label = row["label"]
        relative = PurePosixPath(row["relative_path"])
        if len(relative.parts) != 3 or relative.parts[0] != "test" or relative.parts[1] != label:
            raise TrainingError(f"Invalid external sample path: {row['relative_path']}")
        image_path = dataset_root.joinpath(*relative.parts)
        if not image_path.resolve().is_relative_to(dataset_root.resolve()) or not image_path.is_file():
            raise TrainingError(f"External sample is missing or escapes its dataset root: {image_path}")
        if file_sha256(image_path) != row["sha256"]:
            raise TrainingError(f"External image bytes changed after sampling: {row['relative_path']}")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
            pixels = image.tobytes()
            if hashlib.sha256(pixels).hexdigest() != row["pixel_sha256"]:
                raise TrainingError(f"External image pixels changed after sampling: {row['relative_path']}")
            if str(imagehash.phash(image)) != row["phash"]:
                raise TrainingError(f"External image pHash changed after sampling: {row['relative_path']}")
            resized = image.resize((224, 224), resample=Image.Resampling.BICUBIC)
            chw = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        images.append((chw - MEAN) / STD)
        targets.append(1 if label == "fake" else 0)
        if len(images) == batch_size:
            infer_batch()
    infer_batch()
    duration = time.perf_counter() - started

    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    predicted = (p >= 0.5).astype(np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    metrics = {
        "status": "complete",
        "experiment_id": "M01",
        "evaluation_id": "ext-eval-v1",
        "dataset": report["dataset"],
        "sample_manifest": str(manifest_path),
        "sample_manifest_sha256": manifest_hash,
        "selection_report": str(report_path),
        "model_sha256": model_hash,
        "test_samples": len(rows),
        "test_labels": dict(counts),
        "positive_class": "fake",
        "threshold": 0.5,
        "preprocessing": {
            "face_input": "external dataset images are already square, aligned face crops; use the entire image",
            "resize": "224x224 PIL BICUBIC",
            "color_mode": "RGB",
            "tensor_scale": "uint8 / 255",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "roc_auc": float(roc_auc_score(y, p)),
        "per_class": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]), "f1": float(f1[index]), "support": int(support[index])}
            for index, label in enumerate(("real", "fake"))
        },
        "confusion_matrix": {
            "axes": "rows=true, columns=predicted; order=[real,fake]",
            "counts": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        },
        "inference": {
            "runtime": "ONNX Runtime CPU",
            "elapsed_seconds_including_integrity_checks": duration,
            "milliseconds_per_image_including_integrity_checks": duration * 1000 / len(rows),
        },
        "limitations": [
            "This is a deterministic 250-per-class sample, not the entire 20,000-image test pool.",
            report["identity_independence"],
            "Results apply to this dataset and sampling protocol only; they do not establish real-world performance.",
        ],
    }

    run_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = run_dir / "predictions.csv"
    with predictions_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("sample_id", "label", "probability_fake", "predicted_label", "correct"))
        writer.writeheader()
        for row, probability, prediction in zip(rows, probabilities, predicted, strict=True):
            writer.writerow({
                "sample_id": row["sample_id"], "label": row["label"],
                "probability_fake": f"{probability:.8f}",
                "predicted_label": "fake" if prediction else "real",
                "correct": str(int((row["label"] == "fake") == bool(prediction))).lower(),
            })
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("x", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")
    metadata_path = run_dir / "metadata.json"
    with metadata_path.open("x", encoding="utf-8") as handle:
        json.dump({
            "evaluation_id": "ext-eval-v1",
            "sample_manifest_sha256": manifest_hash,
            "model_sha256": model_hash,
            "predictions_file": predictions_path.name,
            "metrics_file": metrics_path.name,
            "selection_report_sha256": file_sha256(report_path),
        }, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen M01 ONNX inference once on ext-eval-v1.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "manifests" / "ext-eval-v1" / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "training" / "runs" / "ext-eval-v1")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "imageintegrity_v1.onnx")
    parser.add_argument("--deployment", type=Path, default=REPO_ROOT / "training" / "runs" / "M01-20261102" / "deployment.json")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    try:
        result = evaluate(args.manifest.resolve(), args.dataset_root.resolve(), args.run_dir.resolve(), args.model.resolve(), args.deployment.resolve(), args.batch_size)
    except (OSError, RuntimeError, TrainingError, ValueError) as exc:
        parser.exit(1, f"External evaluation stopped: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
