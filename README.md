# ImageIntegrity

ImageIntegrity is a local-first deepfake analysis project for still photographs containing human faces. This repository is scaffolded to match the 75-day build plan with a working backend/frontend foundation, secure upload validation, SQLite history, and the model integration points needed for later sprints.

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

- If `models/imageintegrity_v1.onnx` is present and `onnxruntime` can load it, the backend will use it for prediction.
- If no trained model is present yet, the application still runs the validation, face-crop, and frequency-evidence pipeline, but returns an `Uncertain` verdict with a clear notice instead of inventing confidence.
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

The OpenForensics primary-face crop pipeline verifies acquired source hashes and publishes an immutable crop bundle with a manifest, statistics, and visual examples. See [the preprocessing runbook](docs/preprocessing-runbook.md) for the command and [the execution plan](docs/execution-plan.md) for the baseline and evaluation gates. Model training and measured classifier results remain pending.

## Dataset Seal v1

After preprocessing, verify both the original parents and derived crops, record exact and perceptual duplicate evidence, then freeze the grouped split. This command never deletes samples: every pHash candidate is listed and conservatively kept in one partition.

```powershell
python -B -m training.seal_openforensics_pilot --bundle data/processed/openforensics-pilot-v1 --raw-root data/raw/openforensics-v1.0.0 --output-dir data/manifests/openforensics-pilot-v1-seal --report data/reports/openforensics-pilot-v1-dataset-seal.json --seed 20260924 --phash-threshold 6
python -B -m training.verify_splits --manifest data/manifests/openforensics-pilot-v1-seal/dataset.csv --manifest-dir data/manifests/openforensics-pilot-v1-seal/splits
```

`data/reports/openforensics-pilot-v1-dataset-seal.json` is the review summary. The immutable output directory contains the dataset manifest, full near-duplicate evidence, and `train.csv`, `validation.csv`, and `test.csv`. Do not use the sealed test CSV for model selection.
