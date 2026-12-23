# ImageIntegrity

ImageIntegrity is a local-first deepfake analysis project for still photographs containing human faces. It includes a FastAPI/React application, secure upload validation, SQLite history, and an EfficientNet-B0 baseline trained on a sealed OpenForensics pilot.

## Scope

- Human-face photos only
- Supported inputs: JPG, JPEG, PNG
- Local inference target: CPU, offline-capable
- Version 1 analyzes one primary face per image

## Current Implementation

- FastAPI backend with `health`, `version`, `analyze`, `history`, `feedback`, and `model-info` endpoints
- Upload validation for size, extension, MIME hint, magic bytes, and decoded image safety
- Face-detection pipeline scaffold using OpenCV Haar cascades
- FFT/DCT frequency evidence generation
- M01 EfficientNet-B0 ONNX inference on the sealed OpenForensics pilot (95.8% accuracy, 95.7% fake-class F1, 0.9675 ROC-AUC on its 120-image sealed test split)
- A frozen external evaluation on a reproducible 500-image sample from the supplied real/fake faces archive (41.6% accuracy, 20.7% fake-class F1, 0.353 ROC-AUC; weak transfer observed)
- SQLite persistence for analysis history and feedback
- React + Vite + TypeScript frontend scaffold with upload, results, history, and about pages
- Starter automated tests for backend and frontend

## Repository Layout

- `backend/` FastAPI application, validation, analysis pipeline, SQLite access, tests
- `frontend/` React application
- `training/` model-training entry points and experiment notes
- `models/` exported model artifacts and metadata
- `docs/` architecture, backlog, and implementation notes
- `scripts/` local startup helpers
- `tests/` cross-cutting test notes and future end-to-end suites

## Backend Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements-dev.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

## Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

The frontend expects the backend at `http://127.0.0.1:8000`.

## Notes About Model Integration

This scaffold is honest about what is and is not complete today:

- `models/imageintegrity_v1.onnx` is the exported M01 checkpoint. If it is absent or `onnxruntime` cannot load it, the application returns an `Uncertain` verdict instead of inventing confidence.
- Grad-CAM is scaffolded in the API contract and UI, but requires the final trained spatial model integration to generate real overlays.

## Team Workflow

- Keep datasets, secrets, temporary uploads, and exported model artifacts out of Git.
- Freeze claims to measured results only.
- Use sprint checkpoints to run tests, record screenshots, and tag milestones.

## Sprint 3 Dataset Pipeline

Dataset bytes stay outside Git. Configure source folders in `training/configs/dataset-v1.yaml`, then run:

```powershell
python -m pip install -r training\requirements.txt
python -m training.prepare_dataset --input "data/raw/face-dataset" --config training/configs/dataset-v1.yaml
python -m training.create_splits --manifest data/manifests/dataset.csv --near-duplicates data/manifests/near-duplicates.csv --output-dir data/manifests --seed 20260901 --near-policy group
python -m training.verify_splits --manifest data/manifests/dataset.csv --manifest-dir data/manifests
python -m pytest training\tests -q
```

`dataset.csv` is immutable source evidence and never contains split assignments. The split command creates immutable `split-assignments.csv`, `train.csv`, `validation.csv`, and `test.csv`. It blocks unresolved near-duplicate candidates by default; `--near-policy group` conservatively keeps each candidate group together.

## Pilot Preprocessing

The OpenForensics primary-face crop pipeline verifies acquired source hashes and publishes an immutable crop bundle with a manifest, statistics, and visual examples. M01 training, sealed-test evaluation, ONNX application integration, and one external evaluation are complete. See the [M01 journal](docs/journal/2026-11-02-m01-baseline.md) and [external evaluation journal](docs/journal/2026-11-02-ext-eval-v1.md) for results and limits, and [the execution plan](docs/execution-plan.md) for next stages.

The external result shows weak transfer. The next milestone is an M02 source/provenance and image-integrity audit, followed by a controlled multi-source training experiment only if the audit passes. See the [next-step plan](docs/next-step-plan.md).

## Dataset Seal v1

After preprocessing, verify both the original parents and derived crops, record exact and perceptual duplicate evidence, then freeze the grouped split. This command never deletes samples: every pHash candidate is listed and conservatively kept in one partition.

```powershell
python -B -m training.seal_openforensics_pilot --bundle data/processed/openforensics-pilot-v1 --raw-root data/raw/openforensics-v1.0.0 --output-dir data/manifests/openforensics-pilot-v1-seal --report data/reports/openforensics-pilot-v1-dataset-seal.json --seed 20260924 --phash-threshold 6
python -B -m training.verify_splits --manifest data/manifests/openforensics-pilot-v1-seal/dataset.csv --manifest-dir data/manifests/openforensics-pilot-v1-seal/splits
```

`data/reports/openforensics-pilot-v1-dataset-seal.json` is the review summary. The immutable output directory contains the dataset manifest, full near-duplicate evidence, and `train.csv`, `validation.csv`, and `test.csv`. Do not use the sealed test CSV for model selection.
