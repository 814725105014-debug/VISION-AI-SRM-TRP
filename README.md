# VISION AI

> **VISION AI** is the SRM TRP ANPR engine, built on the open-source [FastALPR](https://github.com/ankandrew/fast-alpr) project by ankandrew (MIT License).

## ⬇️ Download for Windows

**Branch test build: VISION AI 0.14.3 (pre-release).** Download the [branch test release](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/tag/v0.14.3-test). Use `VISION-AI-Update-0.14.3.exe` to update an existing installation in place, or `VISION-AI-Setup-0.14.3.exe` for a new installation (the setup installer can also update an existing copy). This is for testing the open branch, not a stable release.

Double-click it. On a PC without VISION AI it **installs** it; on a PC that already has it, it
**updates** that copy in place and keeps every recorded vehicle, photo, camera, user and setting.
No internet and no administrator rights are needed, and nothing else has to be installed. Windows
may say *"Windows protected your PC"* (the file is not signed): click **More info → Run anyway**.
Then follow [START_HERE.md](START_HERE.md).

All setup files and their SHA-256 checksums are on the
[`downloads` branch](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/tree/downloads).

## Versions

The newest version is at the top. To see which version a PC runs: **Settings → System health**
(or the Windows *Apps* list). The setup file of the newest version always updates an older copy.

| Version | Date | What changed | Setup file | Details |
|---|---|---|---|---|
| **0.14.3 (branch test build)** | 2026-12-16 | Indian plate OCR scan with ranked preprocessing alternatives and model manifest; tiled small-plate search; higher-capacity vehicle detector | [Pre-release installers](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/tag/v0.14.3-test) | [report](docs/reports/VISION_AI_v0.14.3_Update.md) |
| 0.14.2 | 2026-12-16 | Latest stable release on main | [Release](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/tag/v0.14.2) | |
| 0.14.1 | 2026-12-16 | Firebase staff accounts with verified-email sign-in and installation roles; blur-aware OCR enhancement for soft plate crops; shared device settings clarified | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/download/v0.14.1/VISION-AI-Setup-0.14.1.exe) | [report](docs/reports/VISION_AI_v0.14.1_Update.md) |
| 0.12.2 | 2026-12-16 | Firebase Authentication for the fixed verified admin UID; reviewed-event metadata sync to Supabase with offline queue, without media uploads | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/download/v0.12.2/VISION-AI-Setup-0.12.2.exe) | [report](docs/reports/VISION_AI_v0.12.2_Update.md) |
| 0.12.1 (latest published) | 2026-12-17 | Opening VISION AI twice while it loads brings the first window forward instead of an error; the log names the version | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.12.1.exe) | [report](docs/reports/VISION_AI_v0.12_Update.md) |
| 0.12.0 | 2026-12-17 | VISION AI in its own program window (not a browser); closing it keeps recording; sign-in with Firebase e-mail accounts, approved and given roles by the administrator | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.12.0.exe) | [report](docs/reports/VISION_AI_v0.12_Update.md) |
| 0.11.0 | 2026-12-17 | Headlight and sun glare: plate contrast boost (night, rain and fog measured); optional campus e-mail sign-in (Supabase) and photo upload (Cloudflare R2) | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.11.0.exe) | [report](docs/reports/VISION_AI_v0.11_Update.md) |
| 0.10.0 | 2026-12-17 | Tilted plates read in the photo check; Cameras page says how to fix a blurred picture; dashboard in its own window | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.10.0.exe) | [report](docs/reports/VISION_AI_v0.10_Update.md) |
| 0.9.0 | 2026-12-15 | Testing phase with Excel reports, camera grids up to 4×4, live video at camera speed, one passage per vehicle per gate, one setup file that installs or updates | [Setup](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.9.0.exe) | [report](docs/reports/VISION_AI_v0.9_Update.md) |
| 0.8.1 | 2026-12-13 | Test results kept apart from real data; phone camera form fixed | | |
| 0.8.0 | 2026-12-13 | Plate reader fine-tuned on Indian plates, safer auto-accept, smooth live video, auto-rickshaw check, update installer | | [report](docs/reports/VISION_AI_v0.8_Model_Update.md) |
| 0.7.0 | 2026-12-13 | Dashboard redesigned as a gate control room, cameras grouped by gate | | |
| 0.6.0 | 2026-12-11 | Windows setup wizard, college and VISION AI logos, registered-vehicles list | | |
| 0.5.0 | 2026-12-11 | Phase 1 complete, Phase 1.5 validation fixes | | [report](docs/reports/VISION_AI_Phase1.5_Validation_Report.md) |
| 0.4.0 | 2026-12-10 | First VISION AI: live camera engine, plate locking, entry log, dashboard | | [report](docs/reports/VISION_AI_Phase1_Report.md) |

[![Actions status](https://github.com/ankandrew/fast-alpr/actions/workflows/test.yaml/badge.svg)](https://github.com/ankandrew/fast-alpr/actions)
[![Actions status](https://github.com/ankandrew/fast-alpr/actions/workflows/release.yaml/badge.svg)](https://github.com/ankandrew/fast-alpr/actions)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/pylint-dev/pylint)
[![Checked with mypy](http://www.mypy-lang.org/static/mypy_badge.svg)](http://mypy-lang.org/)
[![ONNX Model](https://img.shields.io/badge/model-ONNX-blue?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-orange)](https://huggingface.co/spaces/ankandrew/fast-alpr)
[![Documentation Status](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://ankandrew.github.io/fast-alpr/)
[![image](https://img.shields.io/pypi/pyversions/fast-alpr.svg)](https://pypi.python.org/pypi/fast-alpr)
[![GitHub version](https://img.shields.io/github/v/release/ankandrew/fast-alpr)](https://github.com/ankandrew/fast-alpr/releases)
[![License](https://img.shields.io/github/license/ankandrew/fast-alpr)](./LICENSE)

[![ALPR Demo Animation](https://raw.githubusercontent.com/ankandrew/fast-alpr/f672fbbec2ddf86aabfc2afc0c45d1fa7612516c/assets/alpr.gif)](https://youtu.be/-TPJot7-HTs?t=652)

**VISION AI** is a high-performance, customizable Automatic License Plate Recognition (ALPR) system. We offer fast and
efficient ONNX models by default, but you can easily swap in your own models if needed.

For Optical Character Recognition (**OCR**), we use [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) by
default, and for **license plate detection**, we
use [open-image-models](https://github.com/ankandrew/open-image-models). However, you can integrate any OCR or detection
model of your choice.

## 📹 VISION AI: campus gate system

**To install and test quickly, read [START_HERE.md](START_HERE.md)** (Windows: double-click `install.bat`, then `start.bat`).

`fast-alpr` itself only reads images. The `vision_ai` package turns it into a local gate system: vehicle
detection and tracking, plate reading voted over each vehicle's passage, IN/OUT direction, one event per
vehicle with photo evidence, a review queue for uncertain readings, and a signed-in dashboard. Recognition
always runs on the gate PC. In the 0.12.2 work-in-progress, Firebase Authentication is used for the fixed verified admin,
and only reviewed event metadata syncs to Supabase; photos and videos stay local. The separate 0.12.1
optional Worker/R2 cloud upload feature remains off by default ([cloud setup](docs/CLOUD_SETUP.md)).

```powershell
pip install -e ".[onnx,dashboard]"
python -m vision_ai models download          # once, about 39 MB (internet needed only here)
python -m vision_ai user add admin --role admin
python -m vision_ai run                      # then open http://127.0.0.1:8000
python -m vision_ai scan path/to/image-folder --out data/scan --recursive
```

`scan` handles still images (or folders of images), saves annotated copies and vehicle/plate crops,
and writes `results.csv` plus `results.json` with raw, normalized and Indian-corrected OCR results,
ranked alternatives from each preprocessing view, per-character confidence, unreadable/not-detected status, and a `manifest.json` recording model versions and scan settings. A format-valid flag is only a syntax check,
not proof that a plate was read correctly or an event was accepted. A still image cannot establish IN/OUT
direction; use `replay` for videos and camera-passage events.

The app's existing OCR default is already the India-tuned `cct-xs-in`; scanning uses that same reader.
Detection defaults are now accuracy-first: YOLOX-tiny for vehicles and a full-frame plus overlapping-tile
search for small plates. Both cost more compute (the vehicle model is about 5× YOLOX-nano; tiled plate
search can add four detector passes). You can switch to YOLOX-nano or turn off tiled search in Settings
if your gate PC cannot keep up. These changes are intended to improve small-object detection but still
need evaluation on labeled footage from your camera before making an accuracy claim.

Add cameras in the dashboard (*Settings → Cameras*): an Android phone running IP Webcam
(`192.168.1.7:8080`), DroidCam, an RTSP CCTV camera on the local network, a USB webcam (`0`), or `demo`.

| Guide | |
|---|---|
| [Installation, first start, CPU/GPU, speed](docs/vision-ai-setup.md) | |
| [Cameras: phone step by step, RTSP, direction modes, line drawing](docs/vision-ai-cameras.md) | |
| [Dashboard, review workflow, database, evidence, API, security, privacy, troubleshooting](docs/vision-ai-reference.md) | |
| [Models and licences](docs/vision-ai-models.md) | |
| [Testing and accuracy evaluation](docs/vision-ai-testing.md) | |
| [Architecture](docs/vision-ai-architecture.md) | |
| [Campus cloud: Firebase or Supabase sign-in, Cloudflare R2 photos, every key and command](docs/CLOUD_SETUP.md) | |

The dashboard is only reachable from the gate PC unless started with `--host 0.0.0.0 --allow-lan`. Do not
expose it to the internet. Accuracy on Indian plates has not been measured yet; uncertain readings go to
the review queue instead of being recorded as registrations. Firebase handles sign-in; the 0.12.2 work-in-progress syncs reviewed event metadata to Supabase only. See [Firebase + Supabase sync](docs/firebase-cloud-sync.md).

## 📋 Table of Contents

* [✨ Features](#-features)
* [📦 Installation](#-installation)
* [🚀 Quick Start](#-quick-start)
* [🛠️ Customization and Flexibility](#-customization-and-flexibility)
* [📖 Documentation](#-documentation)
* [🤝 Contributing](#-contributing)
* [🙏 Acknowledgements](#-acknowledgements)
* [📫 Contact](#-contact)

## ✨ Features

- **High Accuracy**: Uses advanced models for precise license plate detection and OCR.
- **Customizable**: Easily switch out detection and OCR models.
- **Easy to Use**: Quick setup with a simple API.
- **Out-of-the-Box Models**: Includes ready-to-use detection and OCR models
- **Fast Performance**: Optimized with ONNX Runtime for speed.

## 📦 Installation

```shell
pip install fast-alpr[onnx-gpu]
```

By default, **no ONNX runtime is installed**. To run inference, you **must** install at least one ONNX backend using an appropriate extra.

| Platform/Use Case  | Install Command                        | Notes                |
|--------------------|----------------------------------------|----------------------|
| CPU (default)      | `pip install fast-alpr[onnx]`          | Cross-platform       |
| NVIDIA GPU (CUDA)  | `pip install fast-alpr[onnx-gpu]`      | Linux/Windows        |
| Intel (OpenVINO)   | `pip install fast-alpr[onnx-openvino]` | Best on Intel CPUs   |
| Windows (DirectML) | `pip install fast-alpr[onnx-directml]` | For DirectML support |
| Qualcomm (QNN)     | `pip install fast-alpr[onnx-qnn]`      | Qualcomm chipsets    |


## 🚀 Quick Start

> [!TIP]
> Try `fast-alpr` in [Hugging Spaces](https://huggingface.co/spaces/ankandrew/fast-alpr).

Here's how to get started with FastALPR:

```python
from fast_alpr import ALPR

# You can also initialize the ALPR with custom plate detection and OCR models.
alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
)

# The "assets/test_image.png" can be found in repo root dir
alpr_results = alpr.predict("assets/test_image.png")
print(alpr_results)
```

Output:

<img alt="ALPR Result" src="https://raw.githubusercontent.com/ankandrew/fast-alpr/5063bd92fdd30f46b330d051468be267d4442c9b/assets/alpr_result.webp"/>

You can also draw the predictions directly on the image:

```python
import cv2

from fast_alpr import ALPR

# Initialize the ALPR
alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
)

# Load the image
image_path = "assets/test_image.png"
frame = cv2.imread(image_path)

# Draw predictions on the image and get the ALPR results
drawn = alpr.draw_predictions(frame)
annotated_frame = drawn.image
results = drawn.results
```

Annotated frame:

<img alt="ALPR Draw Predictions" src="https://github.com/ankandrew/fast-alpr/releases/download/assets/alpr_draw_predictions.webp"/>

## 🛠️ Customization and Flexibility

FastALPR is designed to be flexible. You can customize the detector and OCR models according to your requirements.
You can very easily integrate with **Tesseract** OCR to leverage its capabilities:

```python
import re
from statistics import mean

import numpy as np
import pytesseract

from fast_alpr.alpr import ALPR, BaseOCR, OcrResult


class PytesseractOCR(BaseOCR):
    def __init__(self) -> None:
        """
        Init PytesseractOCR.
        """

    def predict(self, cropped_plate: np.ndarray) -> OcrResult | None:
        if cropped_plate is None:
            return None
        # You can change 'eng' to the appropriate language code as needed
        data = pytesseract.image_to_data(
            cropped_plate,
            lang="eng",
            config="--oem 3 --psm 6",
            output_type=pytesseract.Output.DICT,
        )
        plate_text = " ".join(data["text"]).strip()
        plate_text = re.sub(r"[^A-Za-z0-9]", "", plate_text)
        avg_confidence = mean(conf for conf in data["conf"] if conf > 0) / 100.0
        return OcrResult(text=plate_text, confidence=avg_confidence)


alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr=PytesseractOCR())

alpr_results = alpr.predict("assets/test_image.png")
print(alpr_results)
```

> [!TIP]
> See the [docs](https://ankandrew.github.io/fast-alpr/) for more examples!

## 📖 Documentation

Comprehensive documentation is available [here](https://ankandrew.github.io/fast-alpr/), including detailed API
references and additional examples.

## 🤝 Contributing

Contributions to the repo are greatly appreciated. Whether it's bug fixes, feature enhancements, or new models,
your contributions are warmly welcomed.

To start contributing or to begin development, you can follow these steps:

1. Clone repo
    ```shell
    git clone https://github.com/ankandrew/fast-alpr.git
    ```
2. Install all dependencies (make sure you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed):
    ```shell
    make install
    ```
3. To ensure your changes pass linting and tests before submitting a PR:
    ```shell
    make checks
    ```

## 🙏 Acknowledgements

- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) for default **OCR** models.
- [open-image-models](https://github.com/ankandrew/open-image-models) for default plate **detection** models.

## 📫 Contact

For questions or suggestions, feel free to open an issue.
