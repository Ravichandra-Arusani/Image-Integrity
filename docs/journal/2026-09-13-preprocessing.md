# Stage: OpenForensics pilot face preprocessing

Date: 2026-09-13

## What problem are we solving?

The acquired face images have different sizes and may contain several faces. Training needs consistently sized, labelled inputs whose identity remains traceable to the source image and annotation.

## What did we do?

Verified the sealed selection, annotation checksum and all 800 acquired-image checksums. Chose the largest valid face annotation, with the lowest numeric annotation ID as a tie-breaker. Applied 15% padding on each side, rounded and clipped the box, converted to RGB and resized to 224 x 224 using LANCZOS. Published metadata-free PNG crops, a manifest, statistics, visual examples and a checksum inventory together in one immutable directory.

The manifest distinguishes the selected face record from the face actually cropped. Reruns verify the existing bundle without replacing it. Drift or incomplete outputs stop the run. Rejected samples would receive explicit manifest statuses and reasons.

## Why did we choose this method?

A fixed input size supports the planned baseline. A deterministic primary-face policy matches the one-primary-face scope and prevents annotation order from changing the crop. Padding retains surrounding context. Traceable hashes and atomic bundle publication make later experiments reproducible and avoid treating partial output as a completed dataset. This preprocessing run does not establish that the policy improves classifier accuracy.

## What data did we use?

OpenForensics v1.0.0 Train annotations and the existing sealed pilot: 800 unique parent images, 400 real and 400 fake. Label-pure parents were selected; parents with mixed real/fake annotations were excluded by the earlier selection policy. Raw images and the original selection were preserved.

## What result did we get?

| Measurement | Actual result |
| --- | ---: |
| Selected parents | 800 |
| Successful crops | 800 |
| Rejected crops | 0 |
| Real crops | 400 |
| Fake crops | 400 |
| Duplicate crop paths | 0 |
| Duplicate crop file hashes | 0 |
| Duplicate crop pixel hashes | 0 |
| Duplicate parent file hashes | 0 |
| Primary face differs from originally selected face | 242 |
| Primary faces with a side shorter than 16 source pixels | 17 |
| Files changed by an identical rerun | 0 |

The 242 changed face choices retain the same parent label because these parents are label-pure. They are recorded explicitly rather than reusing a different face's ID. The 17 tiny faces remain in this pilot; their upscaled resolution is not evidence of restored image detail.

## How did we verify it?

- All 68 training-pipeline tests passed: 27 preprocessing tests and 41 existing dataset/annotation/selection/archive/acquisition tests.
- Regression tests cover geometry, source safety, metadata stripping, configuration changes, source checksum changes, output corruption, idempotency, rejected samples and failed publication cleanup.
- Independently opened all 800 generated PNGs and checked dimensions, mode, format, absent metadata, file hashes, pixel hashes, unique IDs and actual annotation IDs in the sample identity.
- Repeated the real pilot preprocessing call and checked every bundle file's content hash and modification time: no file changed.
- No trained model or prediction metrics were created by this run.

## What problems occurred?

The project move left the preprocessing worktree's Git pointers aimed at the old Desktop location; those links were repaired. The initial test invocation under the user account could not access a sandbox-owned pytest temporary folder. Tests ran successfully under the sandbox account with bytecode/cache writes disabled. The previous crop script reused the earlier selected face ID while cropping the largest face; the new manifest fixes that mismatch.

The current selection report lists only 441 eligible real parents. A balanced 20,000-parent dataset requires revisiting that policy or adding documented sources. Exact hash uniqueness does not establish the absence of near duplicates, shared identities, or related manipulation sources. Annotation-based training crops also differ from runtime face detection and must be evaluated later.

## What is next?

Prepare a crop training manifest, audit parent/crop near duplicates, repair and verify any cross-label grouping assumptions in the generic splitter, then freeze train/validation/test assignments. Train the EfficientNet-B0 baseline only after those gates pass. Model metrics remain not measured.

## Evidence and reproduction

- [Runbook](../preprocessing-runbook.md)
- [Execution plan and experiment register](../execution-plan.md)
- [Crop manifest](../../data/processed/openforensics-pilot-v1/manifest.csv)
- [Crop statistics](../../data/processed/openforensics-pilot-v1/report.json)
- [Independent verification](../../data/reports/openforensics-pilot-preprocessing-verification.json)
- [Visual examples](../../data/processed/openforensics-pilot-v1/examples.png)

The crop bundle is intentionally ignored by Git and remains local. The verification report and this journal record the measured result. Reproduce artifacts using the runbook and the sealed local source data.
