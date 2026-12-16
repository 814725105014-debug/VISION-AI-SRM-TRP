#!/usr/bin/env python3
"""Integration tests for gate_uploader.py against the real Worker code.

Starts cloud/tools/dev_worker_server.mjs (the actual vision-ai-api Worker running on Node with
an in-memory Supabase + R2 mock), then drives the full device lifecycle over HTTP:
activation -> single upload -> verification -> download -> multipart video upload ->
integrity failure -> continuous recording upload -> rejection cases.

Run:  python3 cloud/gate_client/test_gate_uploader.py
(stdlib only; needs `node` on PATH)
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
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

import gate_uploader as gu  # noqa: E402

SYNTHETIC = REPO / "cloud" / "synthetic"
DEV_SERVER = REPO / "cloud" / "tools" / "dev_worker_server.mjs"
DEVICE_ID = "dev-gate-pc"
DEVICE_CODE = "vac_" + "d" * 40
EVENT_ID = "SYNTH-EVT-PHASE2-001"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class DevServer:
    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def start(self) -> None:
        env = dict(os.environ, PORT=str(self.port))
        self.proc = subprocess.Popen(
            ["node", str(DEV_SERVER)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.url + "/v1/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.15)
        out = ""
        if self.proc and self.proc.poll() is not None:
            out = self.proc.stdout.read() if self.proc.stdout else ""
        raise RuntimeError(f"dev server did not start; output:\n{out}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def state(self) -> dict:
        with urllib.request.urlopen(self.url + "/__mock/state") as r:
            return json.loads(r.read())


class GateClientIntegration(unittest.TestCase):
    server: DevServer

    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("node") is None:
            raise unittest.SkipTest("node not available")
        cls.server = DevServer()
        cls.server.start()
        cls.tmp = Path(tempfile.mkdtemp(prefix="vision-ai-test-"))
        # a fresh, valid device for this test run (registered via the admin API)
        cls.admin_client = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def creds_path(self, name: str) -> Path:
        return self.tmp / f"{name}.json"

    def activate_dev_device(self) -> gu.GateClient:
        creds_path = self.creds_path("dev-gate-pc")
        client = gu.GateClient.activate(self.server.url, DEVICE_ID, DEVICE_CODE, creds_path=creds_path)
        self.assertTrue(creds_path.exists())
        # credentials file must be owner-only
        self.assertEqual(creds_path.stat().st_mode & 0o077, 0)
        return client

    # ---- 1. activation ------------------------------------------------------------------
    def test_01_activation_returns_credentials_and_is_single_use(self):
        client = self.activate_dev_device()
        self.assertTrue(client.creds.key_id.startswith("vk_"))
        self.assertEqual(len(client.creds.key_id), 3 + 18)
        # second activation with the same code is refused
        with self.assertRaises(gu.AlreadyActivated):
            gu.GateClient.activate(self.server.url, DEVICE_ID, DEVICE_CODE, creds_path=self.creds_path("again"))

    def test_02_bad_activation_code_refused(self):
        with self.assertRaises(gu.UploadError) as ctx:
            gu.GateClient.activate(self.server.url, "no-such-device", "vac_" + "0" * 40, creds_path=self.creds_path("nope"))
        self.assertEqual(ctx.exception.status, 401)

    # ---- 2. single upload ---------------------------------------------------------------
    def test_03_single_image_upload_and_download(self):
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        plate = SYNTHETIC / "plate-crop.png"
        res = client.upload_event_media(plate, EVENT_ID, "plate-crop", camera_id="entry-1")
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "ready")
        self.assertEqual(res.bytes_uploaded, plate.stat().st_size)
        self.assertEqual(res.sha256_uploaded, gu.sha256_file(plate)[0])
        self.assertEqual(
            res.storage_key,
            f"campus/srm-trp/gates/main-gate/events/{EVENT_ID}/plate-crop/plate-crop.png",
        )
        # metadata listing shows it as ready
        listing = client.media_for_event(EVENT_ID)
        kinds = {i["kind"]: i for i in listing["items"]}
        self.assertIn("plate-crop", kinds)
        self.assertEqual(kinds["plate-crop"]["status"], "ready")
        # download URL is short-lived and the file round-trips with matching sha256
        dest = self.tmp / "downloaded-plate.png"
        client.download_to(EVENT_ID, "plate-crop", dest)
        self.assertEqual(dest.read_bytes(), plate.read_bytes())
        info = client.download_url(EVENT_ID, "plate-crop")
        self.assertIn("X-Amz-Signature=", info["download"]["url"])
        self.assertEqual(info["download"]["expiresIn"], 300)
        self.assertEqual(info["sha256"], gu.sha256_file(plate)[0])

    def test_04_uploading_same_kind_again_is_idempotent_already_ready(self):
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        res = client.upload_event_media(SYNTHETIC / "plate-crop.png", EVENT_ID, "plate-crop")
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "ready")

    def test_05_rejections_unknown_event_wrong_type_oversize(self):
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        with self.assertRaises(gu.UploadError) as ctx:
            client.upload_event_media(SYNTHETIC / "plate-crop.png", "NO-SUCH-EVENT", "plate-crop")
        self.assertEqual(ctx.exception.code, "event_not_found")
        # content type mismatch: pass video type for an image kind
        with self.assertRaises(gu.UploadError) as ctx:
            client.upload_event_media(SYNTHETIC / "plate-crop.png", EVENT_ID, "plate-crop", content_type="video/mp4")
        self.assertEqual(ctx.exception.status, 422)
        # oversize image (> 10 MiB) is rejected before any bytes are sent
        big = self.tmp / "big.jpg"
        big.write_bytes(b"\xff\xd8" + b"0" * (11 * 1024 * 1024))
        with self.assertRaises(gu.UploadError) as ctx:
            client.upload_event_media(big, EVENT_ID, "full-frame")
        self.assertEqual(ctx.exception.status, 422)
        big.unlink()

    # ---- 3. multipart video upload ------------------------------------------------------
    def test_06_multipart_event_video_upload(self):
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        # 9 MiB deterministic synthetic "video" (must be > 8 MiB part size to go multipart)
        video = self.tmp / "event-video.mp4"
        size = 9 * 1024 * 1024
        video.write_bytes(bytes((i * 31 + 7) & 0xFF for i in range(1024)) * (size // 1024))
        res = client.upload_event_media(video, EVENT_ID, "event-video", camera_id="entry-1")
        self.assertTrue(res.verified)
        self.assertEqual(res.mode, "multipart")
        self.assertEqual(res.status, "ready")
        self.assertEqual(res.bytes_uploaded, size)
        self.assertEqual(res.sha256_uploaded, gu.sha256_file(video)[0])
        self.assertEqual(
            res.storage_key,
            f"campus/srm-trp/gates/main-gate/events/{EVENT_ID}/event-video/event-video.mp4",
        )
        # the object in the mocked bucket has the exact bytes
        state = self.server.state()
        self.assertIn(res.storage_key, state["r2_keys"])
        video.unlink()

    def test_07_integrity_check_rejects_wrong_hash_server_side(self):
        # Drive the Worker directly: declare one sha256, then upload different bytes. The
        # presigned URL signs x-amz-meta-sha256, so the mock stores the declared hash; the
        # Worker must catch the content mismatch. In the Workers runtime that is done by
        # streaming the object through crypto.DigestStream. Plain Node lacks DigestStream,
        # so this test also tampers with the stored metadata (through the dev server's
        # test-only endpoint) to exercise the metadata check that always runs.
        creds = gu.DeviceCredentials.load(self.creds_path("dev-gate-pc"))
        client = gu.GateClient(creds)
        declared = gu.sha256_hex(b"\x01\x02\x03\x04")
        payload = {
            "event_id": EVENT_ID,
            "kind": "vehicle-crop",
            "content_type": "image/png",
            "file_name": "vehicle-crop.png",
            "bytes": 4,
            "sha256": declared,
            "camera_id": "entry-1",
        }
        status, body = client._call("POST", "/v1/uploads", payload)
        self.assertEqual(status, 201, body)
        storage_key = body["media"]["storage_key"]
        put = body["upload"]["upload"]
        req = urllib.request.Request(put["url"], data=b"\x09\x09\x09\x09", method="PUT", headers=put["headers"])
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
        # Tamper with the stored metadata so it no longer matches the declared hash.
        tamper = urllib.request.Request(
            self.server.url + "/__mock/tamper_meta",
            data=json.dumps({"key": storage_key, "sha256": "f" * 64}).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(tamper) as r:
            self.assertEqual(r.status, 200)

        complete_path = f"/v1/uploads/{body['media']['id']}/complete"
        status, comp = client._call("POST", complete_path, {})
        self.assertEqual(status, 422, comp)
        self.assertFalse(comp["verified"])
        self.assertIn("sha256", comp["reason"])
        self.assertEqual(comp["media"]["status"], "failed")

        # The row stays failed and the event listing does not offer a download for it.
        listing = client.media_for_event(EVENT_ID)
        stale = [i for i in listing["items"] if i["kind"] == "vehicle-crop"]
        self.assertTrue(all(i["status"] == "failed" for i in stale))
        with self.assertRaises(gu.UploadError) as ctx:
            client.download_url(EVENT_ID, "vehicle-crop")
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(ctx.exception.code, "not_ready")

    # ---- 4. continuous recording --------------------------------------------------------
    def test_08_continuous_recording_upload(self):
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        clip = self.tmp / "2026-12-16_10-00.mp4"
        clip.write_bytes(bytes((i * 13) & 0xFF for i in range(2048)))
        res = client.upload_continuous_recording(clip, "2026-12-16", camera_id="entry-1", demo=True)
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "ready")
        self.assertEqual(
            res.storage_key,
            "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/2026-12-16_10-00.mp4",
        )
        state = self.server.state()
        self.assertEqual(len(state["db"]["continuous_recordings"]), 1)
        self.assertEqual(state["db"]["continuous_recordings"][0]["status"], "ready")

    def test_08b_continuous_recording_retry_is_idempotent(self):
        """F4: retrying the same continuous recording must reuse the row, not duplicate it."""
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        clip = self.tmp / "2026-12-16_10-00.mp4"  # same file as test_08 -> same storage_key
        res = client.upload_continuous_recording(clip, "2026-12-16", camera_id="entry-1", demo=True)
        self.assertTrue(res.verified)
        self.assertTrue(res.already_ready)
        self.assertEqual(res.status, "ready")
        self.assertEqual(
            res.storage_key,
            "campus/srm-trp/gates/main-gate/continuous-recordings/entry-1/2026-12-16/2026-12-16_10-00.mp4",
        )
        state = self.server.state()
        self.assertEqual(len(state["db"]["continuous_recordings"]), 1, "no duplicate continuous record")

    def test_08c_continuous_recording_retry_after_interrupted_upload(self):
        """F4: a row left in 'uploading' by an interrupted upload is reused on retry."""
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        clip = self.tmp / "2026-12-16_10-05.mp4"
        clip.write_bytes(bytes((i * 17) & 0xFF for i in range(1500)))
        # First attempt: init only, then interrupt (no PUT, no complete) by hand.
        import hashlib as _hashlib
        payload = {
            "kind": "continuous-recording",
            "recording_date": "2026-12-16",
            "camera_id": "entry-1",
            "content_type": "video/mp4",
            "file_name": clip.name,
            "bytes": clip.stat().st_size,
            "sha256": _hashlib.sha256(clip.read_bytes()).hexdigest(),
            "demo": True,
        }
        status, first = client._call("POST", "/v1/uploads", payload)
        self.assertEqual(status, 201, first)
        row_id = first["media"]["id"]
        self.assertEqual(first["media"]["status"], "uploading")
        # Retry through the public API.
        res = client.upload_continuous_recording(clip, "2026-12-16", camera_id="entry-1", demo=True)
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "ready")
        self.assertEqual(res.media_id, row_id, "same row reused")
        state = self.server.state()
        rows = [r for r in state["db"]["continuous_recordings"] if r["id"] == row_id]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "ready")
        self.assertGreaterEqual(rows[0]["attempt"], 2)
        same_key = [r for r in state["db"]["continuous_recordings"] if r["storage_key"] == res.storage_key]
        self.assertEqual(len(same_key), 1, "exactly one row for the storage_key")

    def test_05b_allow_unlisted_event_bypass_is_ignored(self):
        """F3: the legacy client flag must not allow attaching evidence to an unknown event."""
        client = gu.GateClient(gu.DeviceCredentials.load(self.creds_path("dev-gate-pc")))
        body = {
            "event_id": "EVT-UNKNOWN-F3",
            "kind": "plate-crop",
            "content_type": "image/png",
            "file_name": "x.png",
            "bytes": 4,
            "sha256": gu.sha256_hex(b"\x01\x02\x03\x04"),
            "allow_unlisted_event": True,
        }
        status, data = client._call("POST", "/v1/uploads", body)
        self.assertEqual(status, 422, data)
        self.assertEqual(data["error"]["code"], "event_not_found")

    # ---- 5. authenticated download is not anonymous -------------------------------------
    def test_09_unauthenticated_download_is_refused(self):
        url = self.server.url + f"/v1/media/{EVENT_ID}/plate-crop/download-url"
        req = urllib.request.Request(url, method="POST", data=b"{}", headers={"content-type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 401)

    # ---- 6. user JWT path -----------------------------------------------------------------
    def test_10_user_jwt_can_list_and_list_is_campus_scoped(self):
        body = gu.list_media_for_user(self.server.url, "dev-viewer-jwt", EVENT_ID)
        kinds = {i["kind"] for i in body["items"]}
        self.assertTrue({"plate-crop", "event-video"} <= kinds)
        with self.assertRaises(gu.UploadError) as ctx:
            gu.list_media_for_user(self.server.url, "bogus-jwt", EVENT_ID)
        self.assertEqual(ctx.exception.status, 401)

    # ---- 7. signing edge cases -------------------------------------------------------------
    def test_11_replayed_request_is_rejected(self):
        creds = gu.DeviceCredentials.load(self.creds_path("dev-gate-pc"))
        path = "/v1/media/" + EVENT_ID
        ts = int(time.time())
        nonce = "fixed-nonce-" + gu.sha256_hex(b"replay")[:16]
        sig = gu.sign_device_request(creds.signing_key, ts, nonce, "GET", path)
        headers = {
            "x-device-key": creds.key_id,
            "x-device-timestamp": str(ts),
            "x-device-nonce": nonce,
            "x-device-signature": sig,
        }
        first = urllib.request.Request(self.server.url + path, headers=headers, method="GET")
        with urllib.request.urlopen(first) as r:
            self.assertEqual(r.status, 200)
        second = urllib.request.Request(self.server.url + path, headers=headers, method="GET")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(second)
        self.assertEqual(ctx.exception.code, 401)
        err = json.loads(ctx.exception.read())["error"]
        self.assertEqual(err["code"], "device_replay")

    def test_12_bad_signature_and_stale_timestamp(self):
        creds = gu.DeviceCredentials.load(self.creds_path("dev-gate-pc"))
        path = "/v1/media/" + EVENT_ID
        ts = int(time.time())
        nonce = "sig-check-nonce-0001"
        wrong = "0" * 64
        headers = {
            "x-device-key": creds.key_id,
            "x-device-timestamp": str(ts),
            "x-device-nonce": nonce,
            "x-device-signature": wrong,
        }
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(urllib.request.Request(self.server.url + path, headers=headers, method="GET"))
        self.assertEqual(ctx.exception.code, 401)
        self.assertEqual(json.loads(ctx.exception.read())["error"]["code"], "device_signature")

        old_ts = ts - 3600
        sig = gu.sign_device_request(creds.signing_key, old_ts, "stale-nonce-0001", "GET", path)
        headers = {
            "x-device-key": creds.key_id,
            "x-device-timestamp": str(old_ts),
            "x-device-nonce": "stale-nonce-0001",
            "x-device-signature": sig,
        }
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(urllib.request.Request(self.server.url + path, headers=headers, method="GET"))
        self.assertEqual(json.loads(ctx.exception.read())["error"]["code"], "device_timestamp")

    # ---- 8. admin device management via HTTP ---------------------------------------------
    def test_13_admin_creates_and_revokes_device_over_http(self):
        # Use the stdlib directly (the dashboard would use supabase-js / fetch)
        req = urllib.request.Request(
            self.server.url + "/v1/admin/devices",
            data=json.dumps({"device_id": "gate-pc-http", "gate_id": "hostel-gate", "name": "Hostel gate"}).encode(),
            headers={"authorization": "Bearer dev-admin-jwt", "content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            created = json.loads(r.read())
        self.assertEqual(r.status, 201)
        code = created["activation_code"]
        self.assertTrue(code.startswith("vac_"))
        # activate the new device through the client
        c2 = gu.GateClient.activate(self.server.url, "gate-pc-http", code, creds_path=self.creds_path("gate-pc-http"))
        self.assertTrue(c2.creds.key_id.startswith("vk_"))
        # revoke it
        req = urllib.request.Request(
            self.server.url + "/v1/admin/devices/gate-pc-http/revoke",
            data=json.dumps({"reason": "integration test"}).encode(),
            headers={"authorization": "Bearer dev-admin-jwt", "content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            revoked = json.loads(r.read())
        self.assertTrue(revoked["device"]["revoked_at"])
        # a revoked device can no longer call the API
        with self.assertRaises(gu.UploadError) as ctx:
            c2.media_for_event(EVENT_ID)
        self.assertEqual(ctx.exception.status, 403)
        self.assertEqual(ctx.exception.code, "device_revoked")


if __name__ == "__main__":
    unittest.main(verbosity=2)
