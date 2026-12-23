# ImageIntegrity Evidence-to-Claim Checklist

Locked: 2026-12-18  
Owner: Person N (Research Evidence and Final Materials)

This checklist locks every quantitative claim, implementation statement, and limitation in the final report, slide deck, and viva notes to verified source artifacts in this repository. Any claim not supported by an existing artifact must be omitted or explicitly labeled as **Planned / Not Implemented**.

---

## 1. Verified Quantitative Results (Source of Truth)

### 1.1 Dataset Preparation & Seal (`Dataset Seal v1`)

| Item | Verified Value | Source Artifact |
| --- | --- | --- |
| Source dataset | OpenForensics v1.0.0 (`Train_poly.json`, CC BY-NC-SA 4.0) | [dataset-card.md](dataset-card.md) |
| Full annotation pool | 44,097 images; 150,866 annotations (85,006 Real=0; 65,860 Fake=1) | [openforensics-inspection.md](../data/reports/openforensics-inspection.md) |
| Label-pure eligible parents | 441 real, 11,041 fake (32,615 mixed-label parents excluded) | [openforensics-pilot-selection.json](../data/reports/openforensics-pilot-selection.json) |
| Pilot selection (seed `20260901`) | 800 unique parents (400 real, 400 fake), complexity-matched (`1`: 213, `2`: 87, `3`: 30, `4+`: 70 per class) | [openforensics-pilot-selection.json](../data/reports/openforensics-pilot-selection.json) |
| Face crops produced | 800 metadata-free 224×224 RGB PNGs (15% padding, LANCZOS); 0 rejected; 17 faces <16 px source side retained | [2026-09-13-preprocessing.md](journal/2026-09-13-preprocessing.md) |
| Duplicate checks | 0 exact crop byte/pixel duplicates; 0 exact parent byte/pixel duplicates; 0 crop pHash candidates; 6 parent pHash candidates (dist 0, conservatively grouped into 794 components) | [openforensics-pilot-v1-dataset-seal.json](../data/reports/openforensics-pilot-v1-dataset-seal.json) |
| Sealed split (seed `20260924`) | Train: 560 (280 real, 280 fake; 556 components) / Validation: 120 (60 real, 60 fake; 119 components) / Test: 120 (60 real, 60 fake; 119 components); 0 split or duplicate-group overlap | [openforensics-pilot-v1-dataset-seal.json](../data/reports/openforensics-pilot-v1-dataset-seal.json) |
| Test manifest SHA-256 | `c4ce0530dbf38a65ff116be4545f8b938e238f69704495904d9eb6573b5cf93b` | [split-metadata.json](../data/manifests/openforensics-pilot-v1-seal/splits/split-metadata.json) |

### 1.2 M01 Baseline Training & Sealed Test (`M01-20261102`)

| Item | Verified Value | Source Artifact |
| --- | --- | --- |
| Architecture & parameters | `efficientnet_b0` (`IMAGENET1K_V1` pretrained), 4,008,829 trainable parameters | [metadata.json](../training/runs/M01-20261102/metadata.json) |
| Label & threshold policy | `real = 0`, `fake = 1` (positive class = `fake`); decision threshold `0.5` | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Training hyperparameters | CPU (`torch 2.8.0`), seed `42`, `BCEWithLogitsLoss`, `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), batch size `16`, train horizontal flip `p=0.5`, ImageNet RGB normalization | [metadata.json](../training/runs/M01-20261102/metadata.json) |
| Early stopping & checkpoint | Ran 7/10 epochs (patience 3, ~16.5 min total); **Epoch 4** selected by min validation loss (`0.0698`, val acc `0.9667`, val F1 `0.9677`, val AUC `0.9989`) | [metrics.csv](../training/runs/M01-20261102/metrics.csv), [metadata.json](../training/runs/M01-20261102/metadata.json) |
| Sealed test samples | 120 (60 real, 60 fake) | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test accuracy | `0.9583` (95.8%) | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test fake Precision / Recall / F1 | Precision `0.9825` (98.2%), Recall `0.9333` (93.3%), F1 `0.9573` (95.7%) | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test real Precision / Recall / F1 | Precision `0.9365`, Recall `0.9833`, F1 `0.9593` | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test ROC-AUC / Loss | ROC-AUC `0.9675` (0.968); Loss `0.4804` | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test confusion matrix | `[[59, 1], [4, 56]]` (`rows=true [real, fake]`, `cols=predicted [real, fake]`; TN=59, FP=1, FN=4, TP=56) | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| Sealed test probability medians | Real median `0.0106` (mean `0.0380`); Fake median `0.9960` (mean `0.9002`) | [diagnostics.json](../training/runs/ext-eval-v1/diagnostics.json) |
| CPU latency (incl. crop load) | `50.8 ms/image` (`6.10s` for 120 images) | [test-metrics.json](../training/runs/M01-20261102/test-metrics.json) |
| ONNX parity & SHA-256 | `models/imageintegrity_v1.onnx` (`88f81532...d90016`), max abs logit error `1.395e-5` vs PyTorch | [deployment.json](../training/runs/M01-20261102/deployment.json) |

### 1.3 Frozen External Evaluation (`ext-eval-v1`)

| Item | Verified Value | Source Artifact |
| --- | --- | --- |
| Source & sampling | User-supplied `archive.zip` (`test.csv`: 10,000 real, 10,000 fake; CSV uses `real=1, fake=0`, mapped to project convention); 500 256×256 JPEGs (250 real, 250 fake) via deterministic SHA-256 path ranking (seed `20261102`) | [selection-report.json](../data/manifests/ext-eval-v1/selection-report.json), [2026-11-02-ext-eval-v1.md](journal/2026-11-02-ext-eval-v1.md) |
| Overlap screen | 0 excluded against OpenForensics byte/pixel/64-bit pHash (threshold 6) | [selection-report.json](../data/manifests/ext-eval-v1/selection-report.json) |
| Inference preprocessing | Full square face crops resized to 224×224 (`PIL BICUBIC`), RGB/ImageNet norm, ONNX Runtime CPU, threshold `0.5` | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External accuracy | `0.416` (41.6%) | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External fake Precision / Recall / F1 | Precision `0.3220` (32.2%), Recall `0.1520` (15.2%), F1 `0.2065` (20.7%) | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External real Precision / Recall / F1 | Precision `0.4450`, Recall `0.6800`, F1 `0.5380` | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External ROC-AUC | `0.3531` (0.353) | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External confusion matrix | `[[170, 80], [212, 38]]` (`rows=true [real, fake]`, `cols=predicted [real, fake]`; TN=170, FP=80, FN=212, TP=38) | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| External probability medians | Fake median `0.1115` (mean `0.2124`); Real median `0.2361` (mean `0.3679`) — **reversed ranking** | [diagnostics.json](../training/runs/ext-eval-v1/diagnostics.json) |
| CPU latency (incl. hash checks) | `62.0 ms/image` (`31.02s` for 500 images) | [metrics.json](../training/runs/ext-eval-v1/metrics.json) |
| Source confounding & qualification | All 70k real rows trace to FFHQ and all 70k fake rows trace to 1 Million Fake Faces (StyleGAN, arXiv:2109.05397); archive has no license/usage docs and no full byte/pixel/identity audit; **not a qualified manipulation benchmark** | [2026-11-02-ext-eval-v1.md](journal/2026-11-02-ext-eval-v1.md), [next-step-plan.md](next-step-plan.md) |

---

## 2. Implementation Status vs. Planned / Absent Features

| Capability | Status | Evidence in Codebase | Required Claim Framing |
| --- | --- | --- | --- |
| Still-image upload validation (JPG/JPEG/PNG, MIME, magic bytes, <=10 MB, 64–8192 px per side, <=40 MP checked before decode, EXIF transpose, RGB) | **Implemented** | `backend/app/services/upload_validation.py`, `backend/app/core/config.py` | State exact limits and checks; still human-face photos only |
| Primary face detection (OpenCV Haar cascade, largest box + 18% margin, 224×224) | **Implemented** | `backend/app/services/face_service.py` | Note single primary face per image; note Haar limitations (422 if missed) |
| ONNX CPU inference (`imageintegrity_v1.onnx`) & `[0.40, 0.60]` `Uncertain` band + missing-model fallback | **Implemented** | `backend/app/services/analyzer.py`, `backend/app/core/config.py` | Model binary is local/Git-ignored; confidence is model output, not calibrated real-world probability |
| FFT & DCT spectral panel + high-band energy ratios | **Implemented (Descriptive Only)** | `backend/app/services/visualization_service.py` | Visual/descriptive evidence only; **not** fused with classifier and **does not** explain model decision |
| FastAPI endpoints (`/health`, `/version`, `/model-info`, `/analyze`, `/history`, `/feedback`) + SQLite storage | **Implemented** | `backend/app/api/routes.py`, `backend/app/db/repository.py` | Local persistence for history & reviewer feedback; feedback does **not** retrain model |
| React + Vite + TypeScript UI (`Analyze`, `Status`, `History`, `About`) | **Implemented** | `frontend/src/App.tsx`, `frontend/src/pages/*` | Note honest UI caveats; app screenshots pending Person M handoff unless supplied |
| Grad-CAM / SHAP visual explanations | **Not Implemented** | `grad_cam_supported=False`, `grad_cam_url=None` in `routes.py` & `analyzer.py` | Must state explicitly as absent / planned future work |
| Spatial + frequency fusion model (`M05`) | **Not Implemented** | Only M01 spatial EfficientNet-B0 exists | Must remove/mark as planned; do not claim multi-domain fusion is implemented |
| Temporal / video / audio analysis | **Not Implemented** | Still-image pipeline only | Must exclude or state as out-of-scope / future work |
| Automated active-learning / feedback retraining | **Not Implemented** | `feedback` table stores labels only | Must state feedback is storage-only |
| Docker containerization | **Not Implemented** | No `Dockerfile` or `docker-compose.yml` in repo | Mark as planned deployment work, not implemented |
| M02+ scaling / FaceForensics++ / Celeb-DF v2 | **Pending / Planned** | `data/raw/faceforensicspp-pending/` only; no Celeb-DF v2 on disk | Correct prior paper draft claim that Celeb-DF v2 was obtained; state FF++ request pending |

### 2.1 Preprocessing parity and confidence limits

- A direct same-crop check on OpenForensics crop `13180.png` compared the 224×224 RGB training input path with the app's resize and ImageNet normalization. The normalized tensors were identical (`max_abs = 0`). This checks resize/normalization only; it does not test runtime face-box or crop parity.
- The training crop uses annotation geometry and 15% padding; runtime Haar uses a detected box and 18% padding. The external evaluation used full 256×256 square crops resized with PIL BICUBIC. These crop paths are not bit-for-bit identical.
- The app's `[0.40, 0.60]` `Uncertain` band is a configured heuristic and has no documented calibration study. Do not call the output score a calibrated probability of authenticity.
- The FFT/DCT panel is descriptive and not fused with the classifier. No platform recompression robustness study is recorded.

---

## 3. Corrections Applied to Earlier Drafts (`ImageIntegrity_Paper_Phased_Revision.docx` & `Major project 1.pptx`)

1. **Omitted quantitative scores -> Replaced with locked metrics:** Earlier paper omitted aggregate M01 scores; final report includes full M01 sealed test results (95.8% acc, 0.957 F1, 0.968 AUC) AND the weak `ext-eval-v1` external transfer result (41.6% acc, 0.207 F1, 0.353 AUC) with confusion matrices and score distribution medians.
2. **Stale Celeb-DF v2 claim -> Corrected to pending manipulation-dataset qualification:** Earlier paper claimed "the Celeb-DF v2 archive has been obtained"; repo reality (`docs/next-step-plan.md`, `data/raw/`) shows FaceForensics++ access was requested (`faceforensicspp-pending/`) and no qualified M02 manipulation dataset is extracted/audited yet.
3. **Old PPTX overclaims -> Removed or moved to Future Work:** Old `Major project 1.pptx` claimed fused spatial+frequency+temporal detection, Grad-CAM/SHAP, active-learning loop, and Docker. New deck separates implemented still-image M01 baseline from planned work.
4. **App screenshots -> Pending Person M handoff:** Per `two-person-completion-plan.md`, Person N must not fabricate app screenshots; report and slide deck reserve explicit screenshot slots labeled as pending Person M's verified live capture.
