#!/usr/bin/env bash
# VISION AI one-time setup for Linux. Run: ./install.sh   (safe to run again)
set -euo pipefail
cd "$(dirname "$0")"
PY=""
for v in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$v" >/dev/null && "$v" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)'; then PY="$v"; break; fi
done
[ -n "$PY" ] || { echo "Python 3.10 to 3.13 not found. Install python3 and python3-venv, then run again."; exit 1; }
echo "[1/5] Using $PY"
[ -x .venv/bin/python ] || { echo "[2/5] Creating .venv"; "$PY" -m venv .venv; }
echo "[3/5] Installing VISION AI"
.venv/bin/python -m pip install --disable-pip-version-check -q --upgrade pip
.venv/bin/python -m pip install --disable-pip-version-check -q -e ".[onnx,dashboard]"
echo "[4/5] Downloading and checking the AI models"
.venv/bin/python -m vision_ai models download
.venv/bin/python -m vision_ai models verify
if [ -z "$(.venv/bin/python -m vision_ai user list)" ]; then
  echo "[5/5] Create the administrator account (password: at least 10 characters)"
  .venv/bin/python -m vision_ai user add admin --role admin
else
  echo "[5/5] An account already exists. Skipping."
fi
echo "Setup finished. Run ./start.sh to start VISION AI."
