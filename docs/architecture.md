# Architecture

## Baseline Flow

```text
React UI
  -> FastAPI API
  -> Upload validation
  -> Face detection and crop selection
  -> ONNX model inference when available
  -> Confidence + uncertainty mapping
  -> Frequency evidence generation
  -> SQLite history + feedback
```

## Backend Responsibilities

- Validate uploads defensively before analysis
- Normalize orientation and RGB color space
- Detect one primary face per image
- Run model inference when an ONNX model is available
- Return artifacts, verdict, confidence, and limitation notices
- Persist only the minimum local record needed for reproducibility

## Frontend Responsibilities

- Guide the user through upload, analysis, and result review
- Make errors recoverable and understandable
- Separate evidence from proof in the UI copy
- Surface history, feedback capture, and model metadata

## Planned Extensions

- Grad-CAM overlay generation after the spatial model is frozen
- Experiment registry and split-manifest tooling under `training/`
- End-to-end demo suite under `tests/`

