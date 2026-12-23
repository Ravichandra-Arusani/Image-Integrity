from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms


class TrainingError(ValueError):
    """An input or execution policy prevents a trustworthy run."""


REPO_ROOT = Path(__file__).resolve().parents[1]
SEAL_COMMIT = "9c0683c7dec9029fbe50e2c22f76c20d2acf0335"
SPLIT_DIR = Path("data/manifests/openforensics-pilot-v1-seal/splits")
CROP_DIR = Path("data/processed/openforensics-pilot-v1")
# Trust anchors from Dataset Seal v1; never scan for inputs or load shared split
# metadata. Config/CLI cannot override these hashes or relative paths.
SPLITS = {
    "train": {"sha256": "2f200174cf4b0045712f4da4bd5ff7ff5891a85bd9139ce10c02ec551d20c1aa", "per_label": 280},
    "validation": {"sha256": "1db9b60ec319ef05d383acffa19ae937f70fac81c003a71c5be19594a512057e", "per_label": 60},
}
LABELS = {"real": 0, "fake": 1}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BASELINE = {
    "experiment_id": "M01", "architecture": "efficientnet_b0",
    "weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
    "seed": 42, "batch_size": 16, "max_epochs": 10,
    "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
    "betas": [0.9, 0.999], "eps": 1e-8, "patience": 3, "min_delta": 1e-4,
    "threshold": 0.5, "num_workers": 0, "dtype": "float32",
}
UNIQUE_FIELDS = (
    "image_id", "source_group", "parent_image_id", "relative_path",
    "sha256", "pixel_sha256", "parent_sha256", "parent_pixel_sha256",
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    allowed = set(BASELINE) | {"data_root", "output_dir"}
    if not isinstance(config, dict) or set(config) != allowed:
        raise TrainingError("Configuration must contain only the documented M01 keys; unknown or missing keys are forbidden.")
    for key, expected in BASELINE.items():
        if type(config[key]) is not type(expected) or config[key] != expected:
            raise TrainingError(f"M01 configuration is fixed: {key} must be {expected!r}.")
    for key in ("data_root", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise TrainingError(f"{key} must be a nonempty path.")
        config[key] = str((path.resolve().parent / config[key]).resolve())
    return config


def load_crop(root: Path, row: dict) -> Image.Image:
    relative = PurePosixPath(row["relative_path"])
    if len(relative.parts) != 2 or relative.parts[0] != "crops" or relative.suffix != ".png":
        raise TrainingError(f"Invalid sealed crop path: {relative}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise TrainingError(f"Crop escapes the approved root: {path}")
    if not path.is_file():
        raise TrainingError(f"Missing crop: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"] or len(data) != int(row["file_size_bytes"]):
        raise TrainingError(f"Crop byte integrity mismatch: {path}")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (224, 224):
            raise TrainingError(f"Crop must be a sealed 224x224 RGB PNG: {path}")
        image.load()
        if hashlib.sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]:
            raise TrainingError(f"Crop pixel integrity mismatch: {path}")
        return image.copy()


def verify_inputs(data_root: Path) -> tuple[dict, dict]:
    """Only two pinned CSVs and the crops they reference are ever opened."""
    rows_by_split, evidence = {}, {}
    seen = {field: set() for field in UNIQUE_FIELDS}
    required = set(UNIQUE_FIELDS) | {"label", "file_size_bytes", "width", "height", "format", "crop_relative_path"}
    for split, expected in SPLITS.items():
        manifest = data_root / SPLIT_DIR / f"{split}.csv"
        data = manifest.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected["sha256"]:
            raise TrainingError(f"Frozen {split} CSV checksum mismatch: {manifest}")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
        if not required.issubset(reader.fieldnames or []):
            raise TrainingError(f"Missing integrity columns in {split} CSV.")
        rows = list(reader)
        if any(row["label"] not in LABELS for row in rows):
            raise TrainingError(f"Invalid label in {split}; expected real/fake.")
        if Counter(row["label"] for row in rows) != {label: expected["per_label"] for label in LABELS}:
            raise TrainingError(f"Unexpected frozen {split} membership/counts.")
        for row in rows:
            for field in UNIQUE_FIELDS:
                value = row[field]
                if not value or value in seen[field]:
                    raise TrainingError(f"Duplicate/cross-split or empty {field}: {value}")
                seen[field].add(value)
            if (row["width"], row["height"], row["format"]) != ("224", "224", "PNG") or row["crop_relative_path"] != row["relative_path"]:
                raise TrainingError(f"Invalid sealed crop metadata: {row['image_id']}")
            load_crop(data_root / CROP_DIR, row).close()
        rows_by_split[split] = rows
        evidence[split] = {"manifest": str(manifest), "sha256": digest, "samples": len(rows),
                           "labels": dict(Counter(row["label"] for row in rows)),
                           "crop_byte_and_pixel_hashes_verified": True}
    return rows_by_split, evidence


def make_transform(training: bool) -> transforms.Compose:
    steps = [transforms.RandomHorizontalFlip(p=0.5)] if training else []
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class FaceCrops(Dataset):
    def __init__(self, root: Path, rows: list[dict], training: bool) -> None:
        self.root, self.rows, self.transform = root, rows, make_transform(training)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        # Recheck bytes consumed; never silently accept post-preflight edits.
        with load_crop(self.root, row) as image:
            tensor = self.transform(image)
        return tensor, torch.tensor(LABELS[row["label"]], dtype=torch.float32)


def seed_execution(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)


def build_model(weights_file: Path | None = None) -> tuple[nn.Module, dict]:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    filename = weights.url.rsplit("/", 1)[-1]
    path = weights_file or Path(torch.hub.get_dir()) / "checkpoints" / filename
    try:
        if not path.exists() and weights_file is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=filename.split("-")[-1].split(".")[0])
        digest = file_sha256(path)
        if not digest.startswith(filename.split("-")[-1].split(".")[0]):
            raise TrainingError("Pretrained weights do not match the official weight hash prefix.")
        # No forward pass is possible until the complete pretrained state loads strictly.
        model = models.efficientnet_b0(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    except Exception as exc:
        raise TrainingError(f"Required {BASELINE['weights']} could not be loaded from {path}: {exc}. Random initialization is forbidden.") from exc
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model, {"identity": BASELINE["weights"], "url": weights.url, "file": str(path), "sha256": digest}


def classification_metrics(targets: list, probabilities: list, threshold: float) -> dict:
    y, p = np.asarray(targets), np.asarray(probabilities)
    if y.ndim != 1 or p.shape != y.shape or y.size == 0 or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise TrainingError("Metrics require nonempty binary targets and finite probabilities in [0,1].")
    predicted = (p >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    per_class = {label: {"precision": float(precision[index]), "recall": float(recall[index]),
                         "f1": float(f1[index]), "support": int(support[index]),
                         "predicted_count": int((predicted == index).sum())} for label, index in LABELS.items()}
    auc_valid = len(np.unique(y)) == 2
    return {"accuracy": float(accuracy_score(y, predicted)), "precision": float(precision[1]),
            "recall": float(recall[1]), "f1": float(f1[1]),
            "roc_auc": float(roc_auc_score(y, p)) if auc_valid else None,
            "roc_auc_undefined_reason": None if auc_valid else "Only one target class is present.",
            "zero_division": 0, "per_class": per_class,
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist()}


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float,
              optimizer: torch.optim.Optimizer | None = None) -> dict:
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    total_loss, count, targets, probabilities = 0.0, 0, [], []
    with torch.enable_grad() if training else torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise TrainingError("Nonfinite loss; refusing to publish an invalid checkpoint.")
            if training:
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise TrainingError("Nonfinite gradient; refusing optimizer step.")
                optimizer.step()
            count += len(labels)
            total_loss += loss.item() * len(labels)
            targets.extend(labels.detach().cpu().tolist())
            probabilities.extend(torch.sigmoid(logits.detach()).cpu().tolist())
    metrics = classification_metrics(targets, probabilities, threshold)
    return {"loss": total_loss / count, "samples": count, **metrics}


@dataclass
class Selection:
    patience: int
    min_delta: float
    best_loss: float = math.inf
    meaningful_best: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0

    def update(self, loss: float, epoch: int) -> tuple[bool, bool]:
        if not math.isfinite(loss):
            raise TrainingError("Validation loss must be finite.")
        improved = loss < self.best_loss
        if improved:
            self.best_loss, self.best_epoch = loss, epoch
        if loss < self.meaningful_best - self.min_delta:
            self.meaningful_best, self.stale_epochs = loss, 0
        else:
            self.stale_epochs += 1
        return improved, self.stale_epochs >= self.patience


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def code_provenance() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None,
            "train_py_sha256": file_sha256(Path(__file__))}


def flatten_epoch(epoch: int, duration: float, train: dict, validation: dict) -> dict:
    row = {"epoch": epoch, "epoch_duration_seconds": duration}
    for name, metrics in (("train", train), ("validation", validation)):
        for key in ("loss", "samples", "accuracy", "precision", "recall", "f1", "roc_auc", "roc_auc_undefined_reason"):
            row[f"{name}_{key}"] = metrics[key]
        row[f"{name}_confusion_matrix"] = json.dumps(metrics["confusion_matrix"])
        for label in LABELS:
            for metric, value in metrics["per_class"][label].items():
                row[f"{name}_{label}_{metric}"] = value
    return row


def train(config: dict, *, device_name: str, smoke: bool = False, weights_file: Path | None = None) -> dict:
    started = time.perf_counter()
    data_root, output = Path(config["data_root"]), Path(config["output_dir"])
    if output.exists():
        raise TrainingError(f"Output directory already exists; choose a fresh directory: {output}")
    for protected in (data_root / "data", REPO_ROOT / "data"):
        if output.resolve().is_relative_to(protected.resolve()):
            raise TrainingError("Outputs must not be written into dataset storage.")
    rows, evidence = verify_inputs(data_root)  # All integrity checks precede model initialization.
    print("Integrity PASS: frozen train/validation CSVs and every referenced crop.", flush=True)
    seed_execution(config["seed"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise TrainingError("CUDA was requested but is unavailable; no automatic CPU fallback.")
    device = torch.device(device_name)
    model, weights_info = build_model(weights_file)
    model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
                                 betas=tuple(config["betas"]), eps=config["eps"])
    loaders, sample_ids = {}, {}
    for split in SPLITS:
        dataset = FaceCrops(data_root / CROP_DIR, rows[split], training=split == "train")
        indices = list(range(len(dataset)))
        if smoke:
            # One batch with both labels; selection is unrelated to predictions.
            indices = [next(i for i, row in enumerate(rows[split]) if row["label"] == label) for label in LABELS]
            dataset = Subset(dataset, indices)
        sample_ids[split] = [rows[split][i]["image_id"] for i in indices]
        loaders[split] = DataLoader(dataset, batch_size=config["batch_size"], shuffle=split == "train",
                                    num_workers=0, drop_last=False, generator=torch.Generator().manual_seed(config["seed"]))
    metadata = {
        "status": "running", "run_kind": "smoke_verification_only" if smoke else "M01_baseline",
        "is_experiment": not smoke, "resolved_config": config, "architecture": config["architecture"],
        "pretrained_weights": weights_info, "label_mapping": LABELS, "positive_class": "fake", "threshold": config["threshold"],
        "preprocessing": {"size": [224, 224], "color_mode": "RGB", "format": "PNG", "resize": None, "crop": None,
                          "tensor_scale": "uint8 / 255", "mean": MEAN, "std": STD,
                          "train_horizontal_flip_probability": 0.5, "validation_augmentation": None},
        "dataset_seal": {"tag": "dataset-seal-v1", "commit": SEAL_COMMIT, "split_seed": 20260924, "inputs": evidence},
        "code": code_provenance(), "software_versions": {name: version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn")},
        "python": platform.python_version(), "platform": platform.platform(), "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": config["seed"], "strict_determinism": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "torch_cpu_threads": torch.get_num_threads(), "tf32": False,
        "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "loss": "BCEWithLogitsLoss", "checkpoint_criterion": "minimum validation loss; earliest exact tie",
        "metric_policy": {"zero_division": 0, "undefined_auc": None, "confusion_matrix_axes": "rows=true, columns=predicted; order=[real,fake]",
                          "train_metrics": "online training-mode predictions before each optimizer step"},
        "execution": {"max_epochs": 1 if smoke else config["max_epochs"], "sample_ids": sample_ids,
                      "smoke_note": "One batch per split; metrics are not M01 results." if smoke else None},
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "metadata.json", metadata)
    selection = Selection(config["patience"], config["min_delta"])
    fit_started = time.perf_counter()
    try:
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = None
            for epoch in range(1, metadata["execution"]["max_epochs"] + 1):
                epoch_started = time.perf_counter()
                train_metrics = run_epoch(model, loaders["train"], device, config["threshold"], optimizer)
                validation = run_epoch(model, loaders["validation"], device, config["threshold"])
                row = flatten_epoch(epoch, time.perf_counter() - epoch_started, train_metrics, validation)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                improved, stop = selection.update(validation["loss"], epoch)
                if improved:
                    temporary = output / "best.tmp"
                    torch.save({"epoch": epoch, "validation_loss": validation["loss"], "model_state_dict": model.state_dict()}, temporary)
                    temporary.replace(output / "best.pt")
                    metadata.update(selected_epoch=epoch, selected_validation=validation)
                    metadata["checkpoint"] = {"sha256": file_sha256(output / "best.pt"), "size_bytes": (output / "best.pt").stat().st_size}
                metadata.update(epochs_completed=epoch, training_duration_seconds=time.perf_counter() - fit_started,
                                total_duration_seconds=time.perf_counter() - started)
                atomic_json(output / "metadata.json", metadata)
                print(f"{'SMOKE (not an experiment)' if smoke else 'M01'}: epoch {epoch} complete; checkpoint epoch {selection.best_epoch}.", flush=True)
                if stop:
                    break
        metadata["status"] = "complete"
        metadata["stop_reason"] = "smoke_complete" if smoke else ("early_stopping" if stop else "max_epochs")
    except Exception as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        metadata.update(training_duration_seconds=time.perf_counter() - fit_started, total_duration_seconds=time.perf_counter() - started)
        atomic_json(output / "metadata.json", metadata)
        for filename in ("best.tmp", "metadata.tmp"):
            (output / filename).unlink(missing_ok=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="M01 EfficientNet-B0 on frozen development crops only.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Root containing the approved data/ layout.")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory; existing runs are never overwritten.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--weights-file", type=Path, help="Optional official ImageNet weight file for offline execution.")
    parser.add_argument("--smoke", action="store_true", help="Only one batch per split; never an M01 experiment.")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        for key in ("data_root", "output_dir"):
            if getattr(args, key) is not None:
                config[key] = str(getattr(args, key).resolve())
        if args.smoke:
            if args.output_dir is None:
                raise TrainingError("Smoke verification requires an explicit fresh --output-dir to separate it from M01.")
            if args.device == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
        train(config, device_name=args.device, smoke=args.smoke, weights_file=args.weights_file)
    except (TrainingError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Training stopped: {exc}\nStrict determinism and pretrained-weight requirements have not been relaxed.\n")


if __name__ == "__main__":
    main()
