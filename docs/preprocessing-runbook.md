# OpenForensics pilot preprocessing

Run from the main ImageIntegrity repository folder. Source images remain in `data/raw/openforensics-v1.0.0/pilot-images/` and are never overwritten.

```powershell
python -B -m training.preprocess_openforensics_faces --selection-csv data/manifests/openforensics-pilot-selection.csv --selection-report data/reports/openforensics-pilot-selection.json --acquisition-report data/reports/openforensics-pilot-acquisition.json --annotations data/raw/openforensics-v1.0.0/Train_poly.json --images-root data/raw/openforensics-v1.0.0/pilot-images --output-root data/processed/openforensics-pilot-v1 --config training/configs/openforensics-preprocessing-v1.yaml
```

The output directory is a single immutable bundle:

```text
data/processed/openforensics-pilot-v1/
  crops/<parent_id>.png
  manifest.csv
  report.json
  examples.png
  completion.json
```

`manifest.csv` records every selected parent, including rejections. Only rows with `status=success` may become training inputs. Crop paths are relative to this bundle; parent paths are relative to the OpenForensics raw dataset root.

The crop's `sample_id` identifies the actual primary annotation. `selected_face_record_id` preserves the earlier sampled face record; the two can differ for multi-face parents. The policy chooses the largest valid annotated face, resolving ties by lowest numeric annotation ID. It does not run a face detector and does not validate runtime detection quality.

Padding is 15% on each side before floor/ceil rounding and clipping. An originally outside-image box is rejected even if padding would bring it into view. Valid tiny faces are retained and counted, with no claim that upscaling recovers detail. Outputs contain only RGB pixels without inherited EXIF or ICC metadata. Non-identity EXIF orientation is rejected because annotations use stored-image coordinates.

Rerunning the same command checks the sealed selection, annotations and all 800 acquired source hashes, then checks the completed artifacts and reuses them without rewriting. Byte changes to the configuration, preprocessing script, source evidence or inputs, and Pillow version changes, require a new output version. Missing or altered output files stop the run; the script never silently repairs a frozen bundle.

A temporary directory beside the destination holds the entire new bundle. One directory rename publishes crops, manifest, report, examples and their checksum inventory together. Failures before that rename leave the published destination absent. This is application-level publication atomicity, not a guarantee against storage-device failure. An exclusive adjacent `.lock` prevents concurrent writers. Normal exceptions clean staging and release the lock. A killed process may leave staging or a lock: inspect whether a writer is still active before manually removing those exact leftovers. Never delete a completed bundle to bypass a drift error.

Run the tests without creating Python bytecode or a project pytest cache:

```powershell
python -B -m pytest training/tests -q -p no:cacheprovider
```

The crop bundle does not contain frozen train/validation/test splits or a trained detector. See `docs/execution-plan.md` for those gates. Exact duplicate counts in the preprocessing report are not a claim that near duplicates or shared identities have been excluded.

## Dataset Seal v1

Once the crop bundle passes preprocessing verification, run the seal exactly once with the fixed seed. It verifies every crop's dimensions, RGB mode and recorded crop/parent checksums; calculates exact identity and 64-bit pHash evidence for both crops and parents; records every perceptual candidate; and creates parent-aware split assignments. No sample is silently removed. pHash candidates are conservatively grouped into a single partition.

```powershell
python -B -m training.seal_openforensics_pilot --bundle data/processed/openforensics-pilot-v1 --raw-root data/raw/openforensics-v1.0.0 --output-dir data/manifests/openforensics-pilot-v1-seal --report data/reports/openforensics-pilot-v1-dataset-seal.json --seed 20260924 --phash-threshold 6
python -B -m training.verify_splits --manifest data/manifests/openforensics-pilot-v1-seal/dataset.csv --manifest-dir data/manifests/openforensics-pilot-v1-seal/splits
```

The resulting `data/manifests/openforensics-pilot-v1-seal/splits/test.csv` is the sealed test set. Use it only once for the final M01 evaluation after training decisions and threshold selection have completed on the validation split.
