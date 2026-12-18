#!/usr/bin/env python3
"""Local end-to-end smoke test with the synthetic files in cloud/synthetic/.

Starts the mocked dev Worker (real Worker code in Node + in-memory Supabase/R2), activates the
seeded dev device, then uploads every synthetic file through the gate client and verifies the
manifest SHA-256 values and the resulting storage keys. No Cloudflare account or network needed.

    python3 cloud/tools/local_e2e.py
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parent
REPO = CLOUD.parent
sys.path.insert(0, str(CLOUD / "gate_client"))

import gate_uploader as gu  # noqa: E402

SYNTHETIC = CLOUD / "synthetic"
DEV_SERVER = HERE / "dev_worker_server.mjs"
DEVICE_ID = "dev-gate-pc"
DEVICE_CODE = "vac_" + "d" * 40
EVENT_ID = "SYNTH-EVT-PHASE2-001"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(url: str, proc: subprocess.Popen) -> None:
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/v1/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(0.15)
    raise RuntimeError("dev worker server failed to start")


def main() -> int:
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        ["node", str(DEV_SERVER)],
        env=dict(os.environ, PORT=str(port)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tmp = Path(tempfile.mkdtemp(prefix="vision-ai-e2e-"))
    try:
        wait_health(url, proc)
        manifest = json.loads((SYNTHETIC / "manifest.json").read_text())

        client = gu.GateClient.activate(url, DEVICE_ID, DEVICE_CODE, creds_path=tmp / "device.json")
        print(f"activated device: key_id={client.creds.key_id}")

        uploads = [
            ("full-frame.png", "full-frame"),
            ("vehicle-crop.png", "vehicle-crop"),
            ("plate-crop.png", "plate-crop"),
            ("event-video.mp4", "event-video"),
        ]
        for name, kind in uploads:
            res = client.upload_event_media(SYNTHETIC / name, EVENT_ID, kind, camera_id="entry-1")
            assert res.verified and res.status == "ready", res
            assert res.sha256_uploaded == manifest[name]["sha256"], (name, res.sha256_uploaded)
            assert res.bytes_uploaded == manifest[name]["bytes"], name
            print(f"  uploaded {name:20s} kind={kind:12s} bytes={res.bytes_uploaded:4d} "
                  f"mode={res.mode:5s} key={res.storage_key}")

        clip = client.upload_continuous_recording(
            SYNTHETIC / "continuous-sample.mp4", "2026-12-16", camera_id="entry-1", demo=True
        )
        assert clip.verified and clip.status == "ready"
        assert clip.sha256_uploaded == manifest["continuous-sample.mp4"]["sha256"]
        print(f"  uploaded continuous-sample.mp4 bytes={clip.bytes_uploaded} key={clip.storage_key}")

        # Read one back through a short-lived URL and check the bytes.
        dest = tmp / "plate-crop.roundtrip.png"
        client.download_to(EVENT_ID, "plate-crop", dest)
        assert dest.read_bytes() == (SYNTHETIC / "plate-crop.png").read_bytes()
        print("  download round-trip verified (plate-crop)")

        listing = client.media_for_event(EVENT_ID)
        assert {i["kind"] for i in listing["items"]} == {k for _, k in uploads}
        print(f"  event media listing: {len(listing['items'])} ready items")

        with urllib.request.urlopen(url + "/__mock/state") as r:
            state = json.loads(r.read())
        print(f"  bucket objects: {len(state['r2_keys'])}; event_media rows: {len(state['db']['event_media'])}; "
              f"continuous rows: {len(state['db']['continuous_recordings'])}")
        print("LOCAL E2E OK")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
