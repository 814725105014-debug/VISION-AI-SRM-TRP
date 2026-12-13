#!/usr/bin/env bash
# Build dist/VISION-AI-Update-<version>.exe: a small update for PCs that already have VISION AI
# installed. It carries only the vision_ai and fast_alpr packages (with the models that ship
# inside vision_ai). Libraries, Python and downloaded models stay as installed, so this is only
# for releases that do not change dependencies: check uv.lock against the installed version.
#
#   installer/build_update.sh        (needs: uv, makensis; run from the repository)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/update"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/pyproject.toml" | head -1)"
OUT="$ROOT/dist/VISION-AI-Update-$VERSION.exe"

command -v makensis >/dev/null || { echo "makensis not found: apt install nsis"; exit 1; }
rm -rf "$BUILD" && mkdir -p "$BUILD/update" "$ROOT/dist"
cd "$ROOT"

echo "==> Bundled models"
uv run -q python -m vision_ai models verify cct-xs-in vehicle-type-in

echo "==> VISION AI $VERSION package"
uv build -q --wheel -o "$BUILD/wheel"
unzip -q "$BUILD"/wheel/vision_ai-*.whl -d "$BUILD/update"

echo "==> Icon and wizard pictures"
uv run -q --no-project --with pillow python installer/make_icon.py "$BUILD" >/dev/null
cp installer/vision_ai_update.nsi "$BUILD/"

echo "==> Update installer"
(cd "$BUILD" && makensis -V2 -DVERSION="$VERSION" -DPAYLOAD=update -DOUTFILE="$OUT" vision_ai_update.nsi)
ls -la "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"
