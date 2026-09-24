# Stage: Dataset Seal v1

Date: 2026-09-24

## What problem are we solving?

Model evaluation is only trustworthy when exact duplicates, related parents and perceptual near-duplicates cannot cross training, validation and test partitions.

## What did we do?

Verified the immutable OpenForensics crop bundle and each original parent, created a training manifest with parent provenance, audited exact hashes and 64-bit perceptual hashes, and froze parent-aware train/validation/test assignments with seed `20260924`.

## Why did we choose this method?

Exact file and decoded-pixel hashes catch identical content. Parent hashes retain known provenance. A conservative pHash graph retains suspicious relationships without deleting data and assigns each connected component to one partition.

## What data did we use?

The sealed OpenForensics pilot contains 800 successful 224×224 RGB face crops: 400 real and 400 fake. It includes 17 retained tiny-face crops and zero rejected samples.

## What result did we get?

| Measurement | Actual result |
| --- | ---: |
| Exact crop byte/pixel duplicates | 0 / 0 |
| Exact parent byte/pixel duplicates | 0 / 0 |
| Crop pHash candidates | 0 |
| Parent pHash candidates | 6 |
| Train | 560 (280 real, 280 fake) |
| Validation | 120 (60 real, 60 fake) |
| Test | 120 (60 real, 60 fake) |
| Cross-split exact or duplicate-group overlap | 0 |

All six parent pHash candidates have distance zero. They were retained, recorded, and conservatively grouped; no dataset item was silently deleted.

## How did we verify it?

- Re-ran immutable preprocessing: it verified all inputs and completed outputs without rewriting files.
- Verified the seal report's preprocessing manifest, completion inventory and dataset-manifest checksums.
- Reconstructed groups from manifest evidence and validated all frozen split CSVs, assignments and artifact checksums.
- Ran the training test suite after updating its synthetic source-group fixture to use a genuinely distinct sample.

## What problems occurred?

The existing source-group test initially reused an original row's hashes for its supposed extra sample. The hardened exact-duplicate grouping correctly joined that fixture row to the original component, leaving fewer than three independent real groups. The test fixture now supplies distinct synthetic hashes, preserving its intended source-group coverage without weakening duplicate protection.

## What is next?

After code review, commit and tag this checkpoint as `dataset-seal-v1`. Do not modify or use the frozen test split for model-development decisions. The next development milestone is M01, a reproducible EfficientNet-B0 baseline.

## Evidence and reproduction

- [Dataset seal report](../../data/reports/openforensics-pilot-v1-dataset-seal.json)
- [Full near-duplicate audit](../../data/manifests/openforensics-pilot-v1-seal/near-duplicate-audit.csv)
- [Frozen split metadata](../../data/manifests/openforensics-pilot-v1-seal/splits/split-metadata.json)
- [Sealing command](../../training/seal_openforensics_pilot.py)
