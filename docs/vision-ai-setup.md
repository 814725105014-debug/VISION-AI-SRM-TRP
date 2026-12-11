# VISION AI: installation and first start

Everything runs on the gate PC. No cloud service, account or internet connection is needed after the
models are downloaded once.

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
`vision_ai/models.py`. After this the system never contacts the internet: a missing or modified model
file is reported as an error, never re-downloaded silently. See [models](vision-ai-models.md).

To copy models to an offline PC, copy the whole `models/` folder and run `python -m vision_ai models verify`.

## 4. Create the first administrator

```powershell
python -m vision_ai user add admin --role admin
```

You are asked for a password (at least 10 characters). Add more people later from the dashboard
(*Settings → Users*) or with `python -m vision_ai user add NAME --role operator|security`.

| Role | Can |
|---|---|
| security | See live video, latest vehicles, history, analytics; export CSV. |
| operator | Everything above, plus the review queue (confirm, correct, reject readings). |
| admin | Everything, plus cameras, settings, users, deleting events, activity log. |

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
