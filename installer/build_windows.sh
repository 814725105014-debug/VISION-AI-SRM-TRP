#!/usr/bin/env bash
# Build the Windows installer (VISION-AI-Setup-<version>.exe) on Linux.
#
# Needs: uv, makensis (apt install nsis), curl, unzip, and internet for the downloads.
# Bundles: official CPython for Windows (NuGet "python" package by the Python Software Foundation),
# every library pinned in uv.lock as Windows 64-bit wheels, the Microsoft C++ runtime DLLs that
# onnxruntime needs, and the AI models verified against the hashes in vision_ai/models.py.
#
#   installer/build_windows.sh            -> dist/VISION-AI-Setup-<version>.exe
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_VERSION="${PY_VERSION:-3.12.10}"          # Windows Python bundled in the installer
VCRT_VERSION="${VCRT_VERSION:-14.51.36231}"  # msvc-runtime wheel with Microsoft's redistributable DLLs
BUILD="$ROOT/build/windows"
PAYLOAD="$BUILD/payload"
CACHE="$ROOT/build/cache"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/pyproject.toml" | head -1)"
OUT="$ROOT/dist/VISION-AI-Setup-$VERSION.exe"

command -v makensis >/dev/null || { echo "makensis not found: apt install nsis"; exit 1; }
rm -rf "$BUILD" && mkdir -p "$PAYLOAD" "$CACHE" "$ROOT/dist"
cd "$ROOT"

echo "==> Windows Python $PY_VERSION"
NUPKG="$CACHE/python.$PY_VERSION.nupkg"
[ -f "$NUPKG" ] || curl -fsSL -o "$NUPKG" "https://api.nuget.org/v3-flatcontainer/python/$PY_VERSION/python.$PY_VERSION.nupkg"
unzip -q "$NUPKG" 'tools/*' -d "$BUILD/nuget"
grep -q "<authors>Python Software Foundation</authors>" <(unzip -p "$NUPKG" python.nuspec) \
  || { echo "Unexpected publisher in python.nuspec"; exit 1; }
mv "$BUILD/nuget/tools" "$PAYLOAD/python"
rm -rf "$PAYLOAD/python/Lib/site-packages/pip" "$PAYLOAD/python/Lib/site-packages/pip-"*
# The launcher: a copy of pythonw.exe (no console window) under a recognisable name, so Task
# Manager shows "VISION AI" and the installer can stop exactly this program on upgrade.
cp "$PAYLOAD/python/pythonw.exe" "$PAYLOAD/python/VISION AI.exe"

echo "==> Microsoft C++ runtime for onnxruntime"
VCRT_WHL="$CACHE/msvc_runtime-$VCRT_VERSION-cp312-cp312-win_amd64.whl"
if [ ! -f "$VCRT_WHL" ]; then
  url="$(curl -fsSL "https://pypi.org/pypi/msvc-runtime/$VCRT_VERSION/json" \
    | python3 -c 'import json,sys; print(next(f["url"] for f in json.load(sys.stdin)["urls"] if f["filename"].endswith("cp312-win_amd64.whl")))')"
  curl -fsSL -o "$VCRT_WHL" "$url"
fi
unzip -q "$VCRT_WHL" -d "$BUILD/vcrt"
for dll in msvcp140.dll msvcp140_1.dll msvcp140_2.dll vcruntime140.dll vcruntime140_1.dll; do
  cp "$BUILD/vcrt/msvc_runtime-$VCRT_VERSION.data/data/Scripts/$dll" "$PAYLOAD/python/$dll"
done

echo "==> Libraries (versions from uv.lock, Windows 64-bit wheels)"
uv export --frozen --format requirements-txt --extra onnx --extra dashboard --extra desktop \
  --no-default-groups --no-emit-project --no-hashes -q > "$BUILD/requirements.txt"
SITE="$PAYLOAD/python/Lib/site-packages"
uv pip install -q --target "$SITE" --python-platform x86_64-pc-windows-msvc \
  --python-version "${PY_VERSION%.*}" -r "$BUILD/requirements.txt"
uv build -q --wheel -o "$BUILD/wheel"
uv pip install -q --target "$SITE" --python-platform x86_64-pc-windows-msvc \
  --python-version "${PY_VERSION%.*}" --no-deps "$BUILD"/wheel/vision_ai-*.whl
rm -rf "$SITE/bin"  # console-script stubs built for Linux
# onnxruntime lists sympy (and mpmath) for its model-conversion tools; running models never
# imports them. Leaving them out keeps the installer under GitHub's 100 MB file limit.
rm -rf "$SITE/sympy" "$SITE"/sympy-*.dist-info "$SITE/mpmath" "$SITE"/mpmath-*.dist-info "$SITE/isympy.py"

echo "==> AI models (checked against pinned SHA-256)"
MODELS="$CACHE/models"
uv run -q python -m vision_ai --models-dir "$MODELS" models download >/dev/null
uv run -q python -m vision_ai --models-dir "$MODELS" models verify
cp -r "$MODELS" "$PAYLOAD/models"

echo "==> Icon, wizard pictures, licence"
uv run -q --no-project --with pillow python installer/make_icon.py "$BUILD" >/dev/null
cp "$ROOT/LICENSE" "$BUILD/LICENSE.txt"
cp "$ROOT/LICENSE" "$PAYLOAD/LICENSE.txt"
cp installer/vision_ai.nsi "$BUILD/"

echo "==> Installer"
(cd "$BUILD" && makensis -V2 -DVERSION="$VERSION" -DPAYLOAD=payload -DOUTFILE="$OUT" vision_ai.nsi)
ls -la "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"
