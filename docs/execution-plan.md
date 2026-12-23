# ImageIntegrity execution plan

Updated: 2026-09-24. This replaces conflicting experiment numbering in the supplied review. It is a plan, not evidence that every feature exists.

## Project definition and presentation wording

ImageIntegrity aims to detect manipulated face images using spatial deep-learning features and frequency-domain evidence, explain its predictions, evaluate performance across datasets, and support controlled feedback-driven retraining.

- Scope: still photographs containing human faces; one primary face per image in version 1.
- Use **multi-domain** for spatial and frequency representations of the same image.
- Remove temporal analysis: no sequence of frames is processed.
- Objective: develop and evaluate a detector combining spatial features with FFT/DCT evidence. Structural analysis is optional future work, not an implemented branch.
- Deployment objective: deploy a web platform using FastAPI, React, SQLite, and Docker.
- Separate implemented functions, measured results, and planned experiments on every review slide.
- FFT/DCT visualizations already exist in the web scaffold. This does not establish a trained frequency detector or validated fusion benefit.
- M01 EfficientNet-B0 baseline training, one sealed-test evaluation, ONNX export, and one frozen external-sample evaluation are complete; evidence and limits are recorded in the [M01 journal](journal/2026-11-02-m01-baseline.md) and [external evaluation journal](journal/2026-11-02-ext-eval-v1.md).

## Stage A: prove the pilot

1. Preserve the sealed 800-parent selection and the acquisition report. Verify all source hashes before preprocessing.
2. Publish the versioned crop bundle: 224 x 224 RGB PNGs, a row for every selected parent, rejection reasons, counts and original/annotation/crop examples.
3. Build a training manifest from successful crops only. Preserve original parent IDs and provenance.
4. Check exact file identity, decoded-pixel identity and near-duplicate candidates on both parents and crops. Review or conservatively group related samples across labels before splitting. Dataset Seal v1 records six parent-level pHash-distance-zero relationships and conservatively groups them; it does not delete any samples.
5. Freeze deterministic train/validation/test assignments with a recorded seed. A 70/15/15 target gives 560/120/120 only if grouping permits; actual counts take precedence.
6. Verify exact sample coverage, row uniqueness, disjoint parent/source/duplicate groups, assignment-to-CSV agreement, manifest hashes, and both labels in each partition. Report zero **known** leakage only for the checks actually performed. COCO image IDs do not establish identity independence.
7. Train M01, EfficientNet-B0. Record preprocessing and normalization, weights source, software versions, seed, optimizer, learning rate, batch size, epoch count and selected checkpoint.
8. Select checkpoints and any threshold using validation data. Evaluate the frozen test once for the recorded experiment. Keep test data out of model selection and feedback pools.
9. Save losses, accuracy, precision, recall, F1, ROC-AUC, confusion matrix and measured latency. Explicitly state fake is the positive class. Show actual errors where they occur; never manufacture examples.
10. Add compatible Grad-CAM and a small upload-to-inference demonstration using the trained checkpoint. Match inference preprocessing to training.

Gate: do not scale downloads or start several architectures until a reproducible pilot baseline exists.

## Later stages

| Stage | Work | Required evidence |
| --- | --- | --- |
| B: scale | Define an achievable larger dataset and compare EfficientNet-B0, ConvNeXt-Tiny, CLIP/ViT with parameter-efficient tuning | Same frozen evaluation protocol; measured quality, memory, latency and training cost |
| C: improve | Frequency branch, spatial/frequency fusion, suitable explanations, calibration | Spatial-only, frequency-only and fused ablations; validation-fitted calibration |
| D: validate | External dataset testing and robustness experiments | Dataset versions, sampling method, held-out sources and actual metrics |
| E: adapt | Verified feedback and candidate retraining | Human-reviewed labels, provenance, exclusion of held-out data, regression checks and versioned promotion |
| F: deliver | Model-backed FastAPI/React app, SQLite, Docker, report, PPT and viva | Working supported-input flow, model version, failure handling, limitations and reproducible setup |

The current label-pure selection policy found only 441 eligible real parents in the inspected annotation partition. A balanced 20,000-parent dataset is not justified by that pool. Before scaling, explicitly revise the sampling policy or add documented sources and reassess leakage. Do not silently inherit the 400/400 pilot ratio at larger scale.

If external evaluation uses frames from video datasets, keep original videos and related identities grouped, record frame sampling and avoid treating correlated frames as independent evidence. A dataset used for training or tuning cannot simultaneously serve as untouched external evaluation for that experiment.

## Stable experiment IDs

| ID | Candidate | Dataset | Train samples | F1 / ROC-AUC | Status |
| --- | --- | --- | --- | --- | --- |
| M01 | EfficientNet-B0 | OpenForensics pilot, Dataset Seal v1 | 560 train / 120 validation / 120 sealed test | OpenForensics F1/AUC 0.957/0.968; external sample 0.207/0.353 | Complete; weak transfer on ext-eval-v1 |
| M02 | EfficientNet-B0 | Expanded, versioned dataset | Not assigned | Not measured | Planned |
| M03 | ConvNeXt-Tiny | Same expanded protocol as M02 | Not assigned | Not measured | Planned |
| M04 | CLIP/ViT with parameter-efficient tuning | Same expanded protocol as M02 | Not assigned | Not measured | Planned |
| M05 | Selected spatial model + frequency branch | Explicitly versioned dataset and ablations | Not assigned | Not measured | Planned |

Preserve unsuccessful runs. Add run IDs under each experiment rather than replacing old metrics. Distinguish total versus trainable parameters for parameter-efficient tuning. Quality targets are targets, never measured results.

## Evidence for the next review

Show verified selection counts, crop examples, split checks, a saved baseline checkpoint, learning curves, confusion matrix, actual metrics, correct and incorrect predictions where available, one model-derived explanation and a working inference demonstration. State any missing item plainly.

Suggested four-member ownership: problem/research; data/preprocessing/splits; training/evaluation; integration/explanations/demo. Each member should explain the evidence they produced and its limitations.

## Journal template

Every completed phase gets a dated entry using these exact questions:

1. What problem are we solving?
2. What did we do?
3. Why did we choose this method?
4. What data did we use?
5. What result did we get?
6. How did we verify it?
7. What problems occurred?
8. What is next?

Link the entry to the actual configuration, commands and result artifacts. The supplied feedback says it reviewed a PPT; that presentation was not supplied for direct inspection in this task.
