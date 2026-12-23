# Next step: M02 generalization study

Updated: 2026-11-02

## Access and storage status

- FaceForensics++ access request submitted; awaiting the dataset team's review and download instructions.
- C: drive had 224.1 GB free when checked on 2026-11-02. Confirm the approved download's required space before downloading or extracting.
- `D:\Datasets\FaceForensicsPP` has been created for the authorized archive and c23 videos; D: had 248.1 GB free when checked on 2026-11-02. The repository's `data/raw/faceforensicspp-pending/` is only a placeholder. Keep the large dataset outside OneDrive and do not use unofficial mirrors.
- Keep M01 and ext-eval-v1 frozen while access is pending. Check inbox/spam for the response and follow up with the dataset team if no email arrives after one week.
- The official dataset instructions estimate about 10 GB for all c23 compressed videos, about 500 GB for raw videos, and about 2 TB for extracted PNG frames. With 224.1 GB currently free, use c23 and extract only selected frames; do not fetch raw/0 or extract every frame. Recheck free space and the approved download script's exact options before downloading.

## Why this is next

M01 scores well on its OpenForensics test (F1 0.957, ROC-AUC 0.968) and poorly on ext-eval-v1 (accuracy 0.416, fake-class F1 0.207, ROC-AUC 0.353). The external sample's median fake probability is lower for fake images than for real images. This points to weak source transfer; the cause is not established.

M01 and ext-eval-v1 are frozen. Do not tune M01, its threshold, preprocessing, or architecture against ext-eval-v1.

## Work completed to prepare M02

- The supplied archive has 100,000 train rows, 20,000 validation rows, and 20,000 test rows, balanced by class.
- Its CSVs contain no repeated `id`, `path`, or `original_path` across splits.
- The actual label mapping is `real=1`, `fake=0`; map into the project convention explicitly (`real=0`, `fake=1`).
- The archive-level external sample and score diagnostics are saved under `data/manifests/ext-eval-v1/` and `training/runs/ext-eval-v1/`.
- The archive CSV `original_path` fields show complete source/class coupling: all 70,000 real rows come from FlickrFacesHQ/FFHQ, and all 70,000 fake rows come from the 1 Million Fake Faces source. The published dataset description says those fake examples are StyleGAN-generated faces. This was checked across train, valid, and test metadata.

This source/class coupling is a major confound: a model can classify dataset/source style rather than manipulation. The archive distinguishes fully synthetic StyleGAN faces from FFHQ photos; it does not provide the manipulated-real-face examples needed to substantiate a deepfake-manipulation detector. Keep it as a source-shift/synthetic-image diagnostic, not as the sole M02 source or the project's main deepfake benchmark. Its CSV checks do not establish byte/pixel uniqueness, near-duplicate exclusion, person identity independence, generator independence, or dataset licensing. The supplied archive contains no license/readme documentation, and the usage terms of both underlying sources still need verification.

## M02 gates

1. Secure a manipulation dataset with real and manipulated examples (for example, a licensed FaceForensics++ or Celeb-DF subset) and verify its terms and provenance. Keep the 140k archive in a separate synthetic-face diagnostic track.
2. Build and verify an image manifest for the chosen manipulation dataset and OpenForensics pilot. Check exact byte/pixel and perceptual duplicates across sources and splits. Establish what identity/source grouping evidence is available; do not infer identity independence from filenames. The initial 140k-file SHA-256 pass was stopped because per-file I/O was too slow in this environment; no result from that incomplete pass is valid.
3. If the data qualification passes, run a small balanced M02 pilot with EfficientNet-B0 and multiple manipulation sources. Keep the architecture, loss, optimizer, and input normalization aligned with M01 so the data-source change is interpretable. Use only training splits for gradient updates and validation splits for checkpoint/threshold selection.
4. Estimate compute cost before scaling. The machine used for M01 had no CUDA GPU; a full 100,000-image CPU run would be impractical. Start with a fixed, documented subset or arrange GPU compute after the data audit.
5. Before any M02 test scoring, create a new untouched holdout from samples not used in ext-eval-v1, pin its manifest and selection seed, and keep it out of training and validation. Report per-source metrics as well as aggregate metrics.
6. Promote no model into the app unless its ONNX export passes parity checks and its frozen external evaluation is recorded. Keep the M01 checkpoint and its results as the baseline.

### Explicit pass/fail criteria

Pass data qualification only when all of the following are recorded before training:

- Provenance, label semantics, manipulation type, and usage terms are documented for every source; the data includes manipulated real-face examples relevant to the stated task.
- The immutable manifest resolves every selected file and records source, label, and the strongest available video/identity grouping evidence. Unknown identity links are marked unknown.
- Exact byte, decoded-pixel, and perceptual duplicate audits run across all candidate splits and sources. Every near-duplicate candidate is reviewed or conservatively grouped. No known duplicate, parent video, or available identity group crosses splits.
- Train, validation, and fresh test manifests, hashes, and selection seeds are sealed before training. The test set has no use in model, threshold, or preprocessing choices.
- A source-only baseline/check demonstrates that labels are not trivially recoverable from source membership alone. If source and class are coupled, fail the manipulation-detector qualification.

Any missing item is **fail / hold**: do not start M02 training or claim a qualified manipulation benchmark. After a pass, define the target manipulation types and acceptance metrics before training; report per-source and per-type test metrics. Do not promote based on aggregate metrics alone.

## Preparation protocol (pending dataset access)

- Start from the authorized c23 videos. Consider the original sequences and the four manipulation types provided in the access grant; do not assume every optional subset is included.
- Prefer the authors' video split files if available in the approved download, then audit grouping before use. Keep all frames and all manipulated versions linked to a source video in one split; never randomly split extracted frames.
- For a CPU-sized pilot, sample a fixed small number of frames per video (for example, 5 evenly spaced frames) and record the sampling rule and seed in the manifest. Aggregate frame probabilities to a video score for evaluation; describe this as frame-based video scoring, not a temporal model.
- First inventory the downloaded folders, video counts, compression level, and missing files. Only then build the frozen manifest and prepare crops.

## Current stop condition

Do not start M02 training yet. The archive is a synthetic-face versus FFHQ task with complete source/class confounding, not a manipulation dataset; its underlying usage terms and image-level duplicate/identity checks also remain unresolved. The next concrete task is to qualify a real/manipulated-face dataset, then complete the image-level audit before finalizing the M02 manifest and training run.
