# Acquisition Dependencies

Remote archive tooling is isolated from application code and installed from `training/requirements-acquisition.txt`, generated with `pip-compile --generate-hashes`.

| Dependency | Version | Source | License | Artifact integrity |
| --- | --- | --- | --- | --- |
| `remotezip` | `0.12.6` | PyPI | MIT | Wheel SHA-256: `ffbfe0d8658fd56b8de540686ae647e50150f6ee7ec25a2cd96fa6fbadb84418` |
| `requests` | `2.32.5` | PyPI | Apache-2.0 | Fully hash-locked with transitive dependencies in `requirements-acquisition.txt` |

Install acquisition tooling only with `python -m pip install --require-hashes -r training/requirements-acquisition.txt`.
