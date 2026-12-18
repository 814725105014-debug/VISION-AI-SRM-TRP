"""HTTP API: authentication, roles, CSRF header, camera policy, review flow, export, images,
live video and events, and the command line's LAN safety checks."""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name  # pytest fixtures, scene names

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from vision_ai.auth import hash_password
from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.server import create_app

H = {"X-VisionAI": "1"}
PW = "correct-horse-battery"


@pytest.fixture
def api(tmp_path, gate_scene):
    _, _, make_bundle = gate_scene
    scene_cls, _, _ = gate_scene
    db = Database(tmp_path / "v.db")
    for name, role in (("admin", "admin"), ("op", "operator"), ("guard", "security")):
        db.upsert_user(name, hash_password(PW), role)
    evidence = EvidenceStore(tmp_path / "evidence")
    engine = Engine(db, evidence, bundle=make_bundle(scene_cls([])))
    app = create_app(engine, data_dir=tmp_path, firebase_enabled=False)

    def client(user: str | None = None) -> TestClient:
        c = TestClient(app)
        if user:
            r = c.post("/api/login", json={"username": user, "password": PW}, headers=H)
            assert r.status_code == 200, r.text
        return c

    yield client, db, engine, evidence
    engine.stop()


def add_event(db, evidence, **kw):
    e = {
        "ts": time.time(),
        "first_seen": time.time(),
        "last_seen": time.time(),
        "camera_id": "gate",
        "direction": "IN",
        "status": "pending",
        "plate": "",
        "plate_candidate": "TN45AB1Z34",
        "plate_raw": "TN45AB1Z34",
        "vehicle_type": "car",
        "ocr_confidence": 0.7,
    }
    e.update(kw)
    saved = db.insert_event(e)
    rel = evidence.save(saved["id"], "plate", b"\xff\xd8jpeg", saved["ts"])
    return db.update_event(saved["id"], {"plate_image": rel})


def test_everything_needs_login(api):
    client, *_ = api
    c = client()
    assert c.get("/").status_code == 200  # the page itself shows the sign-in form
    assert c.get("/api/health").json()["users_configured"] is True
    for path in (
        "/api/status",
        "/api/events",
        "/api/events.csv",
        "/api/analytics",
        "/api/cameras",
        "/api/settings",
        "/api/review",
        "/events",
        "/video/gate",
        "/api/entries",
    ):
        assert c.get(path).status_code == 401, path


def test_login_logout_and_wrong_password(api):
    client, db, *_ = api
    c = client()
    assert (
        c.post("/api/login", json={"username": "admin", "password": "nope"}, headers=H).status_code
        == 401
    )
    c = client("admin")
    assert c.get("/api/me").json() == {"username": "admin", "role": "admin"}
    cookie = c.cookies.get("vai_session")
    assert cookie and len(cookie) > 30
    c.post("/api/logout", headers=H)
    assert c.get("/api/me").status_code == 401
    assert any(a["action"] == "login_failed" for a in db.audit_entries())


def test_login_throttled_after_repeated_failures(api):
    client, *_ = api
    c = client()
    for _ in range(5):
        c.post("/api/login", json={"username": "guard", "password": "bad"}, headers=H)
    r = c.post("/api/login", json={"username": "guard", "password": PW}, headers=H)
    assert r.status_code == 429


def test_state_changes_need_csrf_header(api):
    client, *_ = api
    c = client("admin")
    assert c.put("/api/settings", json={"ocr": {"settle_reads": 4}}).status_code == 403
    assert c.put("/api/settings", json={"ocr": {"settle_reads": 4}}, headers=H).status_code == 200


def test_roles(api):
    client, db, _, evidence = api
    e = add_event(db, evidence)
    guard, op = client("guard"), client("op")
    assert guard.get("/api/events").status_code == 200
    assert (
        guard.post(
            f"/api/events/{e['id']}/review", json={"action": "confirm"}, headers=H
        ).status_code
        == 403
    )
    assert op.get("/api/review").status_code == 200
    assert op.get("/api/settings").status_code == 403
    assert op.delete(f"/api/events/{e['id']}", headers=H).status_code == 403
    assert (
        op.post(
            "/api/cameras", json={"id": "x", "name": "x", "source": "demo"}, headers=H
        ).status_code
        == 403
    )
    assert guard.get("/api/users").status_code == 403


def test_review_correct_keeps_original_ocr_and_history(api):
    client, db, _, evidence = api
    e = add_event(db, evidence)
    op = client("op")
    r = op.post(
        f"/api/events/{e['id']}/review",
        json={"action": "correct", "plate": "tn 45 ab 1234", "note": "Z is a 2"},
        headers=H,
    )
    assert r.status_code == 200
    got = op.get(f"/api/events/{e['id']}").json()
    assert got["status"] == "corrected" and got["plate"] == "TN45AB1234"
    assert got["plate_raw"] == "TN45AB1Z34" and got["plate_candidate"] == "TN45AB1Z34"  # untouched
    rv = got["reviews"][0]
    assert (rv["old_plate"], rv["new_plate"], rv["username"], rv["note"]) == (
        "TN45AB1Z34",
        "TN45AB1234",
        "op",
        "Z is a 2",
    )


def test_review_confirm_and_reject(api):
    client, db, _, evidence = api
    a = add_event(db, evidence, plate_candidate="TN45AB1234")
    b = add_event(db, evidence)
    op = client("op")
    assert (
        op.post(
            f"/api/events/{a['id']}/review",
            json={"action": "confirm", "direction": "OUT"},
            headers=H,
        ).json()["status"]
        == "confirmed"
    )
    assert db.get_event(a["id"])["direction"] == "OUT"
    assert (
        op.post(f"/api/events/{b['id']}/review", json={"action": "reject"}, headers=H).json()[
            "status"
        ]
        == "rejected"
    )
    assert op.get("/api/review").json()["total"] == 0


def test_events_list_filters_csv_and_images(api):
    client, db, _, evidence = api
    for i in range(1205):  # more than the old 1,000-row cap
        db.insert_event(
            {
                "ts": 1000 + i,
                "first_seen": 0,
                "last_seen": 0,
                "camera_id": "gate",
                "status": "accepted",
                "plate": "=HYPERLINK(1)" if i == 0 else f"TN45AB{i:04d}",
                "direction": "IN",
            }
        )
    e = add_event(db, evidence)
    c = client("guard")
    page = c.get("/api/events?limit=10&direction=IN").json()
    assert page["total"] == 1206 and len(page["items"]) == 10
    assert "plate_image" not in page["items"][0] and "has_plate_image" in page["items"][0]
    csv_text = c.get("/api/events.csv").text
    assert csv_text.count("\n") == 1207  # header + every row
    assert "'=HYPERLINK" in csv_text  # formula injection neutralised
    assert c.get(f"/api/events/{e['id']}/image/plate").content == b"\xff\xd8jpeg"
    assert c.get(f"/api/events/{e['id']}/image/frame").status_code == 404
    assert c.get(f"/api/events/{e['id']}/image/..%2F..%2Fv.db").status_code == 404
    assert c.get("/api/events?direction=SIDEWAYS").status_code == 422


def test_delete_event_admin_only_and_audited(api):
    client, db, _, evidence = api
    e = add_event(db, evidence)
    c = client("admin")
    assert c.delete(f"/api/events/{e['id']}", headers=H).status_code == 200
    assert db.get_event(e["id"]) is None
    assert any(a["action"] == "delete_event" for a in c.get("/api/audit").json())


def test_camera_policy_and_no_credentials_in_responses(api):
    client, db, _, _ = api
    c = client("admin")
    bad = c.post(
        "/api/cameras", json={"id": "x", "name": "x", "source": "rtsp://8.8.8.8/s"}, headers=H
    )
    assert bad.status_code == 422 and "not allowed" in bad.json()["detail"]
    bad = c.post(
        "/api/cameras", json={"id": "x", "name": "x", "source": "C:\\Windows\\win.ini"}, headers=H
    )
    assert bad.status_code == 422
    ok = c.post(
        "/api/cameras",
        json={
            "id": "gate",
            "name": "Gate",
            "mode": "in",
            "source": "rtsp://admin:s3cret@192.168.1.20:554/stream1",
        },
        headers=H,
    )
    assert ok.status_code == 200 and "s3cret" not in ok.text
    listed = c.get("/api/cameras").text
    assert "s3cret" not in listed and "192.168.1.20" in listed
    # Editing without re-sending the address keeps the stored one.
    c.post("/api/cameras", json={"id": "gate", "name": "Gate 2", "mode": "out"}, headers=H)
    assert db.get_camera("gate").source.endswith("@192.168.1.20:554/stream1")
    assert "s3cret" not in str(db.audit_entries())
    status = c.get("/api/status").text
    assert "s3cret" not in status
    assert c.delete("/api/cameras/gate", headers=H).status_code == 200


def test_camera_region_is_persisted_and_can_be_cleared(api):
    client, db, *_ = api
    c = client("admin")
    points = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    saved = c.post(
        "/api/cameras",
        json={"id": "roi-gate", "name": "ROI gate", "source": "demo", "mode": "line", "region": points},
        headers=H,
    )
    assert saved.status_code == 200
    assert saved.json()["region"] == points
    assert db.get_camera("roi-gate").region == [tuple(p) for p in points]

    cleared = c.post(
        "/api/cameras",
        json={"id": "roi-gate", "name": "ROI gate", "mode": "line", "region": []},
        headers=H,
    )
    assert cleared.status_code == 200 and cleared.json()["region"] == []
    assert db.get_camera("roi-gate").region == []


def test_camera_test_endpoint_runs_policy_first(api, phone_camera):
    client, *_ = api
    c = client("admin")
    assert (
        c.post("/api/cameras/test", json={"source": "http://1.1.1.1/video"}, headers=H).status_code
        == 422
    )
    r = c.post("/api/cameras/test", json={"source": phone_camera}, headers=H).json()
    assert r["ok"] is True and r["width"] == 320, r


def test_live_camera_video_and_status(api, phone_camera):
    client, *_ = api
    c = client("admin")
    assert (
        c.post(
            "/api/cameras", json={"id": "gate", "name": "Gate", "source": phone_camera}, headers=H
        ).status_code
        == 200
    )
    deadline = time.time() + 8
    while time.time() < deadline:
        cams = c.get("/api/status").json()["cameras"]
        if cams and cams[0]["connected"] and cams[0]["processing_fps"] > 0:
            break
        time.sleep(0.2)
    cam = c.get("/api/status").json()["cameras"][0]
    assert (
        cam["connected"] and cam["processing_fps"] > 0 and cam["pipeline"]["counters"]["frames"] > 0
    )
    assert c.get("/api/cameras/gate/snapshot.jpg").content[:2] == b"\xff\xd8"


def test_settings_validation_and_persistence(api):
    client, db, engine, _ = api
    c = client("admin")
    assert (
        c.put("/api/settings", json={"recognition": {"accept_conf": 3}}, headers=H).status_code
        == 422
    )
    assert (
        c.put("/api/settings", json={"recognition": {"accept_conf": 0.85}}, headers=H).status_code
        == 200
    )
    assert (
        db.load_settings().recognition.accept_conf == 0.85
        and engine.settings.recognition.accept_conf == 0.85
    )


def test_user_management_keeps_an_admin(api):
    client, *_ = api
    c = client("admin")
    assert (
        c.post("/api/users", json={"username": "admin", "role": "security"}, headers=H).status_code
        == 422
    )
    assert c.delete("/api/users/admin", headers=H).status_code == 422
    assert (
        c.post(
            "/api/users",
            json={"username": "newguard", "password": "short", "role": "security"},
            headers=H,
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/api/users",
            json={"username": "newguard", "password": PW, "role": "security"},
            headers=H,
        ).status_code
        == 200
    )
    assert any(u["username"] == "newguard" for u in c.get("/api/users").json())


def test_analytics_endpoint(api):
    client, db, _, evidence = api
    add_event(db, evidence, status="accepted", plate="TN45AB1234")
    a = client("guard").get("/api/analytics").json()
    assert a["entries_today"] == 1 and a["on_campus_estimate"]["approximate"] is True


# ---- command line -------------------------------------------------------------------------------
def test_cli_refuses_lan_without_flag_and_public_ip(tmp_path, capsys):
    from vision_ai.__main__ import main

    assert main(["--data-dir", str(tmp_path), "run", "--host", "0.0.0.0"]) == 2
    assert "--allow-lan" in capsys.readouterr().out
    assert (
        main(["--data-dir", str(tmp_path), "run", "--host", "0.0.0.0", "--allow-lan"]) == 2
    )  # no admin yet
    db = Database(tmp_path / "vision_ai.db")
    db.upsert_user("admin", hash_password(PW), "admin")
    db.close()
    assert main(["--data-dir", str(tmp_path), "run", "--host", "8.8.8.8", "--allow-lan"]) == 2


def test_cli_user_and_camera_commands(tmp_path, monkeypatch, capsys):
    from vision_ai.__main__ import main

    monkeypatch.setenv("VISION_AI_PASSWORD", PW)
    d = ["--data-dir", str(tmp_path)]
    assert main([*d, "user", "add", "boss", "--role", "admin"]) == 0
    assert (
        main([*d, "camera", "add", "gate", "--source", "rtsp://u:pw@192.168.0.9/s", "--mode", "in"])
        == 0
    )
    assert main([*d, "camera", "add", "bad", "--source", "rtsp://8.8.8.8/s"]) == 2
    main([*d, "camera", "list"])
    out = capsys.readouterr().out
    assert "pw@" not in out and "192.168.0.9" in out


def test_cli_first_account_is_admin_and_short_password_is_explained(tmp_path, monkeypatch, capsys):
    import io

    from vision_ai.__main__ import main

    d = ["--data-dir", str(tmp_path)]
    monkeypatch.setattr("sys.stdin", io.StringIO(f"short\n{PW}\n{PW}\n"))
    assert main([*d, "user", "add", "boss"]) == 0
    out = capsys.readouterr().out
    assert "Too short" in out and "Created admin 'boss'" in out
    monkeypatch.setenv("VISION_AI_PASSWORD", "short")
    with pytest.raises(SystemExit, match="at least 10"):
        main([*d, "user", "add", "x"])
    db = Database(tmp_path / "vision_ai.db")
    assert [(u["username"], u["role"]) for u in db.list_users()] == [("boss", "admin")]
    db.close()
    client = TestClient(
        create_app(
            Engine(Database(tmp_path / "vision_ai.db"), EvidenceStore(tmp_path / "e")),
            data_dir=tmp_path,
            firebase_enabled=False,
        )
    )
    r = client.post("/api/login", json={"username": "boss", "password": PW}, headers=H)
    assert r.status_code == 200 and r.json()["role"] == "admin"


def test_dashboard_script_parses(tmp_path):
    """A syntax error in the page script leaves the whole dashboard blank: check it with Node."""
    import re
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    page = (Path(__file__).parents[1] / "vision_ai" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", page, re.S)
    assert scripts
    for i, code in enumerate(scripts):
        f = tmp_path / f"page{i}.js"
        f.write_text(code, encoding="utf-8")
        r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr


def test_camera_form_mistakes_get_a_readable_answer(api):
    """A phone camera added without an ID, with spaces in the ID, or with the app's whole address
    pasted next to the port used to fail as a bare "Unprocessable Entity" (or a crash)."""
    client, db, _, _ = api
    c = client("admin")
    phone = {"name": "Phone Cam", "mode": "in", "source": "192.168.1.7:8080"}
    r = c.post("/api/cameras", json={"id": "", **phone}, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["id"] == "phone-cam"
    assert db.get_camera("phone-cam").source == "http://192.168.1.7:8080/video"
    # the same name again gets its own ID instead of replacing the first camera
    assert c.post("/api/cameras", json=phone, headers=H).json()["id"] == "phone-cam-2"
    assert (
        c.post("/api/cameras", json={"id": "Gate Phone 1", **phone}, headers=H).json()["id"]
        == "gate-phone-1"
    )
    r = c.post(
        "/api/cameras",
        json={**phone, "id": "p", "source": "http://192.168.1.7:8080:8080"},
        headers=H,
    )
    assert r.status_code == 422 and "port" in r.json()["detail"]
    r = c.post("/api/cameras", json={"id": "p", "name": "", "source": "0"}, headers=H)
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str) and r.json()["detail"].startswith("Name:")


def test_test_camera_results_stay_apart_and_are_deleted_with_it(api):
    client, db, _, evidence = api
    c = client("admin")
    assert (
        c.post(
            "/api/cameras",
            json={"id": "trial", "name": "Trial", "mode": "in", "source": "demo"},
            headers=H,
        ).status_code
        == 200
    )
    assert (
        c.post(
            "/api/cameras",
            json={"id": "gate", "name": "Gate", "mode": "in", "source": "192.168.1.7"},
            headers=H,
        ).status_code
        == 200
    )
    test_ev = add_event(db, evidence, camera_id="trial", plate="TN01AB1234", status="accepted")
    real_ev = add_event(db, evidence, camera_id="gate", plate="TN02CD5678", status="accepted")
    assert test_ev["test"] == 1 and real_ev["test"] == 0
    # after go-live (testing phase off) the real views show no test results
    assert c.put("/api/settings", json={"testing": {"active": False}}, headers=H).status_code == 200
    plates = [e["plate"] for e in c.get("/api/events").json()["items"]]
    assert plates == ["TN02CD5678"]
    a = c.get("/api/analytics").json()
    assert a["entries_today"] == 1 and a["on_campus_estimate"]["plates"] == ["TN02CD5678"]
    assert c.get("/api/plates/TN01AB1234/history").json()["items"] == []
    assert "TN01AB1234" not in c.get("/api/events.csv").text
    # the Test tab sees them
    assert [e["plate"] for e in c.get("/api/events?test=true").json()["items"]] == ["TN01AB1234"]
    # removing the test camera deletes its results and photos; the real event stays
    photo = evidence.resolve(test_ev["plate_image"])
    assert photo is not None
    cams = {x["id"]: x for x in c.get("/api/cameras").json()}
    assert cams["trial"]["test"] is True and cams["gate"]["test"] is False
    r = c.delete("/api/cameras/trial", headers=H).json()
    assert r["test"] is True and r["test_events_deleted"] == 1
    assert db.get_event(test_ev["id"]) is None and not photo.exists()
    assert db.get_event(real_ev["id"]) is not None
    # removing a real camera never deletes events
    assert c.delete("/api/cameras/gate", headers=H).json()["test_events_deleted"] == 0
    assert db.get_event(real_ev["id"]) is not None


def test_clear_test_results_and_one_day_limit(api):
    from vision_ai.evidence import TEST_KEEP_S, apply_retention

    client, db, _, evidence = api
    c = client("admin")
    c.post("/api/cameras", json={"id": "trial", "name": "T", "source": "demo"}, headers=H)
    old = add_event(db, evidence, camera_id="trial", ts=time.time() - TEST_KEEP_S - 60)
    new = add_event(db, evidence, camera_id="trial")
    real = add_event(db, evidence, camera_id="gate", ts=time.time() - TEST_KEEP_S - 60)
    result = apply_retention(db, evidence, image_days=30, event_days=365, max_bytes=1e12)
    assert result["test_events"] == 1
    assert db.get_event(old["id"]) is None and db.get_event(new["id"]) is not None
    assert db.get_event(real["id"]) is not None  # real events follow the normal retention
    assert client("guard").delete("/api/test-events", headers=H).status_code == 403
    assert client("op").delete("/api/test-events", headers=H).json()["deleted"] == 1
    assert db.get_event(new["id"]) is None and db.get_event(real["id"]) is not None


def test_testing_phase_shows_trials_and_saves_them_to_excel_before_clearing(api, tmp_path):
    from vision_ai.xlsx import read_xlsx_rows

    client, db, _, evidence = api
    admin, guard = client("admin"), client("guard")
    c = admin
    c.post(
        "/api/cameras", json={"id": "phone", "name": "Phone", "source": "192.168.1.7"}, headers=H
    )
    c.post("/api/cameras", json={"id": "clip", "name": "Clip", "source": "demo"}, headers=H)
    phone = add_event(
        db, evidence, camera_id="phone", plate="TN45AB1234", status="confirmed", test=1
    )
    corrected = add_event(
        db, evidence, camera_id="phone", plate="TN45AB1284", status="corrected", test=1
    )
    clip = add_event(db, evidence, camera_id="clip", plate="TN01AB1234", status="confirmed")
    real = add_event(db, evidence, camera_id="phone", plate="TN09ZZ9999", status="accepted")
    # testing phase (on by default): trial results are on the dashboard, log and counts
    plates = {e["plate"]: e["test"] for e in guard.get("/api/events").json()["items"]}
    assert plates == {"TN45AB1234": 1, "TN45AB1284": 1, "TN01AB1234": 1, "TN09ZZ9999": 0}
    assert guard.get("/api/analytics").json()["entries_today"] == 4
    # only an administrator clears; real results stay unless asked for explicitly
    assert guard.post("/api/testing/clear", json={}, headers=H).status_code == 403
    r = c.post("/api/testing/clear", json={}, headers=H).json()
    assert r["deleted"] == 3 and r["training"] == 2  # the video's result is no training label
    assert db.get_event(real["id"]) is not None
    assert all(db.get_event(e["id"]) is None for e in (phone, corrected, clip))
    # the Excel report and the training crops were saved first
    listing = c.get("/api/testing/archives").json()
    item = listing["items"][0]
    assert item["events"] == 3 and listing["trial_results"] == 0
    folder = tmp_path / "test-archive" / item["name"]
    labels = (folder / "training" / "labels.csv").read_text(encoding="utf-8")
    assert "TN45AB1234" in labels and "TN45AB1284" in labels and "TN01AB1234" not in labels
    assert len(list((folder / "plates").glob("*.jpg"))) == 3
    xlsx = guard.get(f"/api/testing/archives/{item['name']}/report.xlsx")
    assert xlsx.status_code == 403  # reports are for operators and administrators
    xlsx = c.get(f"/api/testing/archives/{item['name']}/report.xlsx")
    assert xlsx.status_code == 200 and xlsx.content[:2] == b"PK"
    summary = read_xlsx_rows(folder / item["report"], 1)
    assert ["Vehicles", "3"] in summary
    results = read_xlsx_rows(folder / item["report"], 2)
    assert results[0][0] == "Time" and len(results) == 4
    assert c.get("/api/testing/archives/..%2F..%2Fetc/report.xlsx").status_code == 404
    # real results only on request, and never after go-live
    c.put("/api/settings", json={"testing": {"active": False}}, headers=H)
    assert c.post("/api/testing/clear", json={"include_real": True}, headers=H).status_code == 409
    c.put("/api/settings", json={"testing": {"active": True}}, headers=H)
    assert (
        c.post("/api/testing/clear", json={"include_real": True}, headers=H).json()["deleted"] == 1
    )
    assert db.get_event(real["id"]) is None


def test_automatic_clear_saves_to_excel_first(api, tmp_path):
    from vision_ai.evidence import RetentionWorker

    client, db, engine, evidence = api
    client("admin").post(
        "/api/cameras", json={"id": "clip", "name": "Clip", "source": "demo"}, headers=H
    )
    old = add_event(db, evidence, camera_id="clip", ts=time.time() - 25 * 3600)
    new = add_event(db, evidence, camera_id="clip")
    worker = RetentionWorker(db, evidence, engine.get_settings, data_dir=tmp_path)
    result = worker.run_once()
    assert result["test_events"] == 1 and result["test_archive"]
    assert db.get_event(old["id"]) is None and db.get_event(new["id"]) is not None
    report = list((tmp_path / "test-archive").rglob("*.xlsx"))
    assert len(report) == 1
