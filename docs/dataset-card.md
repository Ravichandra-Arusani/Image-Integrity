# OpenForensics Dataset Card

## Identification

- Dataset ID and version: `openforensics` v`1.0.0`
- Dataset source and access date: [Zenodo record](https://zenodo.org/record/5528418), accessed `2026-09-04`
- License ID, terms, and academic-use permission: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); non-commercial academic use
- Annotation file: `Train_poly.json` (Train partition)
- Annotation MD5: `37a081e324f35b4605d70e7b781e8dd9`
- Annotation SHA-256: `c09e3dfa8b024f4a82c6b0f39fe9c3995436d297c1d3512b2457656adde6d7e0`

## Intended Use

This dataset supports academic evaluation of still human-face image authenticity. It is not evidence for legal, biometric, or automated high-impact decisions.

## Provenance And Labels

- Real-image origin: official COCO category `0`, named `Real`.
- Fake-image generator/manipulation origin: official COCO category `1`, named `Fake`; the pilot does not claim a specific generator or manipulation technique.
- Label definitions and known uncertainty: `0 -> real` and `1 -> fake`, taken directly from the official category names, not inferred.
- Source-group basis and quality: `image:<parent_image_id>`, based on the COCO image ID. The pilot selects one deterministic face annotation from each label-pure parent image and excludes mixed-label parents.
- References: [project](https://sites.google.com/view/ltnghia/research/openforensics), [ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/html/Le_OpenForensics_Large-Scale_Challenging_Dataset_for_Multi-Face_Forgery_Detection_and_Segmentation_ICCV_2021_paper.html), [Zenodo record](https://zenodo.org/record/5528418).

## Processing And Splits

- Validation, hash, and duplicate policy:
- Near-duplicate review policy:
- Pilot seed: `20260901`; target: 400 real and 400 fake face annotations.
- Split ratios: 70% train, 15% validation, 15% test

## Bias, Privacy, And Limitations

- Demographic and geographic coverage:
- Compression/source artifacts that may leak labels:
- Consent, privacy, retention, and takedown considerations:
- Cross-dataset generalization limitations:
- Single-face-pilot limitation: the initial pilot excludes multi-face parent images and therefore is not representative of the full OpenForensics dataset.
- Original policy result: the single-annotation-only gate was infeasible at the 400-per-label target (`213` eligible real parents and `5,262` eligible fake parents). The revised pilot keeps the target, admits label-pure multi-face parents, and matches fake parent complexity to the selected real parents.
