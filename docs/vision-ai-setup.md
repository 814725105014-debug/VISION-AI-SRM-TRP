# VISION AI: installation and first start

Camera access, ANPR inference, evidence files and the SQLite source database run on the gate PC. The Firebase-enabled build uses Firebase Authentication for sign-in and Supabase for reviewed-event metadata sync. Internet is required to sign in and sync; local processing and the outbox continue offline after sign-in.

**Fastest way:** on Windows double-click `install.bat`, then `start.bat` (Linux: `./install.sh`, `./start.sh`).
They run steps 2 to 5 below. See [START_HERE.md](../START_HERE.md) for testing with a photo, video, webcam or phone.

## 1. Requirements

| | Minimum that was tested | Notes |
|---|---|---|
| OS | Windows 10 (64-bit) | Linux works the same way (commands below). |
| Python | 3.10 – 3.13 | Tested with 3.12. |
| CPU | 2-core AMD laptop CPU, 3.5 GB RAM | Works, but slowly (about 2 processed frames/s, see *Speed*). A 4+ core CPU is recommended. |
| GPU | Optional | NVIDIA (CUDA), any DirectX 12 GPU on Windows (DirectML) or Intel (OpenVINO). |
| Disk | 1 GB + evidence | Evidence images are capped by *Max evidence storage* (default 20 GB). |

## 2. Install

### Windows (PowerShell)

```powershell
git clone https://github.com/814725105014-debug/alpr.git
cd alpr
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[onnx,dashboard]"
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Linux

```bash
git clone https://github.com/814725105014-debug/alpr.git
cd alpr
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[onnx,dashboard]"
```

Developers can use `uv` instead: `make install` (runs `uv sync --locked --all-groups --extra onnx --extra dashboard`).

## 3. Download the models (once, needs internet)

```powershell
python -m vision_ai models download
python -m vision_ai models verify
```

Files go to `models/` (about 39 MB) and are checked against SHA-256 hashes pinned in
`vision_ai/models.py`. Missing or modified model files are reported as errors, never silently
re-downloaded. Firebase Auth and the Supabase sync endpoint use the internet separately for sign-in and reviewed-event
metadata sync. See [models](vision-ai-models.md) and [Firebase cloud sync](firebase-cloud-sync.md).

To copy models to another PC, copy the whole `models/` folder and run `python -m vision_ai models verify`.

## 4. Firebase account and Supabase sync

Create and verify the administrator account in Firebase Console → Authentication → Users. Do not
create a local password account. For the first sign-in, the PC needs internet. Deploy the additive Supabase metadata table and Firebase-token-verifying Edge Function; see the
[Firebase cloud sync guide](firebase-cloud-sync.md). This initial build authorizes only the configured
admin UID. Other Firebase users do not receive app access automatically.

Version 0.12.2 keeps the existing app roles and all local processing features, but this configured Firebase integration authorizes only the fixed admin UID as `admin`. Account provisioning and verification remain in Firebase Console; additional Firebase users are not enabled for this integration.

## 5. Start

```powershell
python -m vision_ai run
```

Open <http://127.0.0.1:8000> on the same PC and sign in. Add a camera under *Settings → Cameras*
(see [cameras](vision-ai-cameras.md)), or try it without one:

```powershell
python -m vision_ai camera add demo --source demo --mode line
```

Stop with `Ctrl+C`. Only one copy can run per data folder.

### Opening the dashboard from another computer

By default the dashboard listens on this PC only. To allow other PCs on the **trusted college network**:

```powershell
python -m vision_ai run --host 0.0.0.0 --allow-lan
```

It refuses to start without `--allow-lan`, without an admin account, or on a public IP address. Prefer
HTTPS on the LAN (`--ssl-certfile cert.pem --ssl-keyfile key.pem`, or a reverse proxy such as Caddy
or nginx on the gate PC). Never forward the port to the internet.

## 6. CPU or GPU

*Settings → Detection and recognition → Inference device*: `auto` (default) uses the first available of
CUDA, DirectML, OpenVINO, then CPU. Install the matching runtime **instead of** `onnxruntime`:

| Hardware | Install |
|---|---|
| NVIDIA GPU | `pip uninstall onnxruntime` then `pip install -e ".[onnx-gpu]"` (needs CUDA/cuDNN that match onnxruntime-gpu) |
| Any DirectX 12 GPU on Windows | `pip uninstall onnxruntime` then `pip install -e ".[onnx-directml]"` |
| Intel CPU/iGPU | `pip uninstall onnxruntime` then `pip install -e ".[onnx-openvino]"` |

*Settings → System health* shows which device the models run on. GPU use was not tested on the
development PC (it has no GPU).

## 7. Speed on your PC

```powershell
python -m vision_ai benchmark data\videos\gate.mp4 --line 0,0.6,1,0.6
```

prints the time of every stage (vehicle detection, plate detection, tracking, OCR) with p50/p95.
Measured on the development PC (AMD PRO A4-4350B, 2 cores, 3.5 GB RAM, CPU only, yolox-nano +
cct-xs) on a synthetic 518×900 clip: about 2.2 processed frames per second; vehicle detection p50
174 ms, plate detection p50 221 ms, OCR p50 21 ms, tracking under 1 ms. Live, with one 1280×720
camera and the default *cct-s* OCR: vehicle detection p50 122 ms, plate detection p50 237 ms, OCR p50
221 ms per read (a few reads per vehicle), CPU about 92 %. Your numbers will differ: measure on the
gate PC.

If the PC is too slow: keep *yolox-nano*, lower *Max processed frames per second*, keep
*Skip inference when nothing moves* on, and point the camera so plates are at least 80–100 px wide.

## 8. Updating

```powershell
git pull
pip install -e ".[onnx,dashboard]"
python -m vision_ai run
```

The database upgrades itself on start (see [database](vision-ai-reference.md#database)). Copy
`data/vision_ai.db` somewhere safe first.
