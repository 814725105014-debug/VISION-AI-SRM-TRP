#!/usr/bin/env bash
# Start VISION AI. Dashboard: http://127.0.0.1:8000 . Ctrl+C stops it.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Not installed yet. Run ./install.sh first."; exit 1; }
( sleep 8; command -v xdg-open >/dev/null && xdg-open http://127.0.0.1:8000 >/dev/null 2>&1 || true ) &
exec .venv/bin/python -m vision_ai run "$@"
