# ImageIntegrity Viva Q&A Notes (Person N)

Prepared: 2026-12-18  
Sources: [M01 journal](journal/2026-11-02-m01-baseline.md), [external evaluation journal](journal/2026-11-02-ext-eval-v1.md), [next-step plan](next-step-plan.md), [evidence-to-claim checklist](evidence-to-claim-checklist.md)

---

### Q1. M01 achieved 95.8% accuracy and 0.968 ROC-AUC on OpenForensics, but only 41.6% accuracy and 0.353 ROC-AUC on `ext-eval-v1`. Why did performance collapse?
- On the sealed 120-image OpenForensics test split, M01 cleanly separated real (`0.011` median `P(fake)`) from fake (`0.996` median `P(fake)`), achieving `95.8%` accuracy, `0.957` fake-class F1, and `0.968` ROC-AUC (`[[59, 1], [4, 56]]`).
- On the frozen 500-image external sample (`ext-eval-v1`, `250` real / `250` fake), M01 collapsed to `41.6%` accuracy, `0.207` fake-class F1, `15.2%` fake recall (`212/250` fakes misclassified as real), and `0.353` ROC-AUC (`[[170, 80], [212, 38]]`).
- **What we know:** The external archive's CSV maps `real=1, fake=0`; evaluation explicitly maps this to project convention `real=0, fake=1`, and its labels agree with the folder names. The sample's score ranking is reversed (ROC-AUC `0.353`), but that does not prove a label bug or identify a shortcut.
- **Why transfer may fail:** M01 trained on 560 OpenForensics crops. The external archive couples all real images to FFHQ and all fake images to StyleGAN-generated faces, so source/generator and class are confounded. Crop/compression distribution also differs. Their individual causal contributions are unknown; do not invert the model or tune on this consumed sample.

### Q2. What does ROC-AUC = 0.353 and the reversed median score (`0.111` for fakes vs. `0.236` for reals) mean? Why not invert predictions or re-tune the threshold?
- An ROC-AUC below `0.50` means fake-probability ranking is reversed overall on this sample; the medians are `0.111` for fake and `0.236` for real. It does not prove the model is universally “confident in the wrong direction” or establish the cause.
- **Why we did not tune or flip:** `ext-eval-v1` is a frozen one-time evaluation sample. Adjusting thresholds, flipping polarity, or modifying preprocessing after seeing test scores would leak test information and produce invalid, overfitted metrics. Both M01 and `ext-eval-v1` remain frozen per project policy.

### Q3. Why is the 140k external archive called "source-confounded" and disqualified as a manipulation benchmark?
- Auditing `original_path` across all `140,000` rows (`100k` train, `20k` valid, `20k` test) showed **100% source/class coupling**: all `70,000` real rows trace to FlickrFacesHQ (FFHQ) and all `70,000` fake rows trace to 1 Million Fake Faces (StyleGAN-generated faces, arXiv:2109.05397).
- Consequently, the archive tests whether a model can distinguish StyleGAN synthetic portraits from FFHQ photos—it does not provide manipulated-real-face examples (face swaps/reenactment). Training on it alone would teach dataset/source cues rather than manipulation artifacts, so it is kept only as a source-shift diagnostic.

### Q4. What is the licensing and duplicate-audit status of each dataset?
- **OpenForensics v1.0.0:** Documented via Zenodo (`5528418`) under `CC BY-NC-SA 4.0` (non-commercial academic use). Exact byte/pixel and 64-bit pHash audits were completed on all 800 pilot crops and parents (`794` connected components, `0` cross-split overlap).
- **140k `real_vs_fake` archive:** Supplied without a license or readme file; usage terms of both underlying sources remain unverified. CSV ID/path uniqueness was verified across splits, but a full 140,000-file SHA-256 pass was halted due to slow I/O, so image-level uniqueness and identity independence are **not** established.
- **M02 manipulation dataset (FaceForensics++):** Access request submitted (`data/raw/faceforensicspp-pending/`); Celeb-DF v2 is **not** present on disk. M02 training is blocked until authorized manipulation data passes provenance, license, and duplicate/video-level grouping audits.

### Q5. Why is Grad-CAM absent in the running application?
- `ModelInfoResponse` explicitly returns `grad_cam_supported = False` and `AnalysisResponse` sets `grad_cam_url = None` (`backend/app/api/routes.py`, `backend/app/services/analyzer.py`).
- M01 is exported and served as a CPU ONNX inference graph (`models/imageintegrity_v1.onnx`), which exposes only the forward `fake_logit` output, not intermediate convolutional feature maps and gradients required for Grad-CAM. Implementing genuine Grad-CAM requires either exporting intermediate feature maps / PyTorch gradient hooks or adding a verified spatial explainer in a later milestone. We chose to disable Grad-CAM honestly rather than display a misleading saliency overlay.

### Q6. If FFT and DCT visualizations are generated, does the model use frequency features?
- **No.** `VisualizationService` (`backend/app/services/visualization_service.py`) computes 2D FFT and DCT log-magnitude panels plus `fft_high_band_ratio` and `dct_high_band_ratio` purely as **descriptive visual evidence** for the reviewer.
- The EfficientNet-B0 classifier (M01) receives only the RGB image normalized with ImageNet mean/std. Spatial-frequency fusion (`M05`) is planned future work requiring controlled spatial-only, frequency-only, and fused ablations.

### Q7. How did Dataset Seal v1 prevent data leakage, and what can we still NOT claim?
- `Dataset Seal v1` (`seed = 20260924`) excluded `32,615` mixed-label OpenForensics parents, kept one face crop per unique parent image, checked exact file/pixel hashes (`0` duplicates), grouped `6` parent-level pHash-distance-0 candidates into `794` connected components, and verified `0` component or exact overlap across train (`560`), validation (`120`), and test (`120`).
- **What we cannot claim:** The test contains 119 sealed near-duplicate components among 120 images, not 119 verified people. COCO image IDs do not track person identities or manipulation-source clusters across different parent images, so **identity independence** and **generator independence** are not proven. The small test supports a pilot result, not a precise real-world performance estimate.

### Q8. How does runtime face detection differ from M01 training preprocessing, and how does the app handle failures?
- **Training/OpenForensics:** Ground-truth face boxes from `Train_poly.json`, 15% padding, LANCZOS crop resize to 224×224.
- **Runtime App:** OpenCV Haar selects the largest box with 18% padding, then resizes to 224×224. No-face cases return HTTP 422. A same-crop 224×224 normalization check produced identical tensors (max absolute difference `0`), but this does not establish crop parity: detector, box, and padding differ from training. The external evaluation resized full square 256×256 crops with PIL BICUBIC, so its resize path also differs.
- **Upload safety:** JPG/JPEG/PNG, 10 MB, 64–8192 pixels per side, EXIF transpose, RGB conversion, and a 40-megapixel pre-decode limit. The pixel limit is checked from image dimensions before `verify()` and pixel decoding.
- **Fallback & Uncertainty:** Predictions in `[0.40, 0.60]` map to `Uncertain`; this band is a configured heuristic, not a calibrated operating point. If the ONNX model is unavailable, the app returns `Uncertain` with no model probability. Feedback is logging-only.

### Q9. What does the FFT/DCT panel establish, and is the uncertainty threshold calibrated?
- FFT/DCT panels and high-band ratios are descriptive outputs generated alongside the verdict; they are not model inputs or validated explanations. Platform recompression robustness has not been measured.
- The `[0.40, 0.60]` uncertainty band is a fixed configurable heuristic. It has not been calibrated on a representative held-out deployment set, and model output scores are not validated probabilities of authenticity.

### Q10. What is the exact M02 data gate?
- Do not train until the chosen dataset has documented provenance and permitted usage; verified real/manipulated labels and manipulation types; an immutable manifest with source/video grouping evidence; and completed exact-byte, decoded-pixel, and perceptual duplicate checks across sources and splits. Keep related videos, identities when known, and manipulated variants together. Record unknown grouping explicitly rather than claiming independence.
- Then pin a fresh holdout and seed before training. Keep it untouched for one final evaluation; report per-source and per-manipulation metrics. Require the pilot to beat the declared baseline on the fresh holdout without a source-only shortcut check, and report failure plainly. The source-confounded FFHQ/StyleGAN archive cannot be the sole manipulation source.
