# VISION AI 0.14.3 — branch test build

**Release type:** pre-release test build from the open `arena/eb0eeb5a-vision-ai-srm-trp` branch. It is not a stable release and is not merged into `main`.

## What is included

- Batch still-image scan and extraction: annotated frames, vehicle and plate crops, CSV/JSON results, OCR confidence diagnostics, ranked readings from each preprocessing view, and `manifest.json` with model versions and scan settings.
- Accuracy-first detection settings: YOLOX-tiny for vehicles and overlapping small-plate tiles. These use more CPU than the prior defaults. Switch to YOLOX-nano or disable tiled search in Settings if processing cannot keep up.
- The existing India-tuned `cct-xs-in` OCR model remains the default. No new OCR model was trained, and no real-gate accuracy gain is claimed.
- Annotated video replay remains available for passage review. Still-image scans mark direction `UNKNOWN` because a single image contains no direction evidence.

## Downloads in the Actions artifact

- `VISION-AI-Setup-0.14.3.exe`: install on a new PC or update an existing installation in place.
- `VISION-AI-Update-0.14.3.exe`: code-only update for an existing installation. It keeps Python, installed libraries, downloaded models, recorded events, photos, settings, cameras and accounts.
- SHA-256 checksum files accompany both installers.

Runtime dependencies did not change from the preceding application version, so the code-only update package is suitable for updating an existing installation.

## Verification and limits

Local verification: the Python `tests/` suite passed 287 tests with 4 skips; Ruff, Pylint, Mypy, YAML, formatting and wheel-build checks passed. The Windows workflow is configured to install and start the 0.14.3 setup, then install the official 0.14.2 setup and apply the 0.14.3 code-only updater. It checks the installed package version, preserves a data sentinel, and verifies startup and uninstall. This Windows workflow has not yet run for this branch build. The upstream model integration tests require model downloads unavailable in the local environment.

The detector settings have not been evaluated on labeled SRM gate footage. YOLOX-tiny costs more compute; tiled search can add up to four plate-detector passes per frame. Test speed and plate reads at the gate before relying on this build operationally.
