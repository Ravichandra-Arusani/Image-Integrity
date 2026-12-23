# Training Workspace

Use this directory for:

- dataset acquisition instructions
- split manifests
- experiment configs
- Kaggle or Colab notebook exports
- reproducible training entry points

Do not commit raw datasets here.

## M01 baseline

M01 uses the pinned Dataset Seal v1 train and validation CSVs and ImageNet-pretrained EfficientNet-B0 weights. Choose a fresh output directory for every run:

```powershell
python -m training.train --config training/config.example.json --data-root . --output-dir training/runs/M01-<run-id> --device cpu
python -m training.evaluate_test --run-dir training/runs/M01-<run-id> --device cpu
python -m training.export_onnx --run-dir training/runs/M01-<run-id>
```

The evaluator verifies the sealed test-manifest and checkpoint hashes and refuses to evaluate the same run twice. It writes `test-metrics.json` and `test-predictions.csv` beside the checkpoint. The test set must not be used for threshold or checkpoint selection. Training logs and the selected checkpoint are recorded in the run directory; the exported application model is `models/imageintegrity_v1.onnx`.

The first completed M01 run is recorded in [the project journal](../docs/journal/2026-11-02-m01-baseline.md).

## External evaluation

Use the archive's own `test.csv` and `test/real`, `test/fake` pool. The builder makes a deterministic, balanced sample, checks it against the sealed OpenForensics pilot, and does not touch model parameters or threshold:

```powershell
python -m training.build_external_eval --dataset-root "C:\path\to\real-vs-fake" --labels-csv "C:\path\to\140k-faces\test.csv" --archive "C:\path\to\archive.zip" --per-class 250 --seed 20261102 --phash-threshold 6
python -m training.evaluate_external --dataset-root "C:\path\to\real-vs-fake" --manifest data/manifests/ext-eval-v1/manifest.csv --run-dir training/runs/ext-eval-v1 --batch-size 32
```

The first run's selected paths, hashes and screening report are in `data/manifests/ext-eval-v1/`. Results and predictions are in `training/runs/ext-eval-v1/`. Treat this evaluation sample as consumed; do not tune against it. The external result is recorded in [the evaluation journal](../docs/journal/2026-11-02-ext-eval-v1.md).

