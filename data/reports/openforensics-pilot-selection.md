# OpenForensics Pilot Selection

- Selection algorithm/version: `openforensics-label-pure-parent-complexity-v2`
- Seed: `20260901`
- Input annotation SHA-256: `c09e3dfa8b024f4a82c6b0f39fe9c3995436d297c1d3512b2457656adde6d7e0`
- Eligible label-pure real parents: 441
- Eligible label-pure fake parents: 11041
- Mixed-label parents excluded: 32615
- Unknown-category parents excluded: 0
- Invalid parents excluded: 0
- Original single-face gate: real 213, fake 5262, required 400
- Requested per label: 400
- Selected real annotations: 400
- Selected fake annotations: 400
- Unique parent images: 800
- Duplicate parent images: 0
- One selected record per parent: **True**
- Zero mixed-label parents selected: **True**
- Zero shared parent IDs across labels: **True**
- Quotas satisfied: **True**
- Determinism status: **pass**
- Selection CSV SHA-256: `5ab2be766c22bb73e1ac0036cfca454ffdec3e47202756bfdc23fb35ef77ee2a`

## Complexity Matching

- Requested from selected real parents: {'1': 213, '2': 87, '3': 30, '4+': 70}
- Achieved for fake parents: {'1': 213, '2': 87, '3': 30, '4+': 70}
- Bucket redistributions: []

## Limitations

- Every selected parent contributes exactly one face record, even when it has multiple face annotations.
- Parents containing both real and fake annotations, unknown categories, or invalid annotations are excluded.
- No image files were downloaded, decoded, hashed, cropped, or used for model training.
- generation_source is blank because the official annotation categories do not identify a specific generator or manipulation technique.
