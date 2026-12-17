#!/usr/bin/env python3
"""The gate upload client now lives in the VISION AI package: vision_ai/gate_uploader.py.

This file loads that module by path (no other package code runs), so the commands in
cloud/README.md (`python3 gate_uploader.py activate|upload|protect|download`) and the
integration tests keep working unchanged.
"""

import importlib.util
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[2] / "vision_ai" / "gate_uploader.py"
_SPEC = importlib.util.spec_from_file_location("gate_uploader", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules["gate_uploader"] = _MODULE
_SPEC.loader.exec_module(_MODULE)

if __name__ == "__main__":
    sys.exit(_MODULE.main())
