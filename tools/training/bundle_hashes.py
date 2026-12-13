"""Record the SHA-256 of every bundled model file (vision_ai/bundled_models/SHA256SUMS.json).

Run after replacing a bundled model; `python -m vision_ai models verify` checks against it."""

import json
from pathlib import Path

from vision_ai.models import BUNDLED_DIR, REGISTRY, sha256_of


def main() -> None:
    out = {}
    for name, spec in REGISTRY.items():
        if not spec.bundled:
            continue
        files = {}
        for role, mf in spec.files.items():
            path = BUNDLED_DIR / name / mf.url
            if path.is_file():
                files[role] = sha256_of(path)
        if files:
            out[name] = files
    (BUNDLED_DIR / "SHA256SUMS.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
