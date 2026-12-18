"""Registered vehicles: CSV parsing, matching events (exact vs possible), the API and its roles."""
# pylint: disable=redefined-outer-name  # pytest fixtures

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from vision_ai.auth import hash_password
from vision_ai.db import SCHEMA_VERSION, Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.server import create_app
from vision_ai.vehicles import clean_plate, parse_category, parse_csv, with_vehicles

H = {"X-VisionAI": "1"}
PW = "correct-horse-battery"


@pytest.fixture
def api(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "v.db")
    for name, role in (("admin", "admin"), ("op", "operator"), ("guard", "security")):
        db.upsert_user(name, hash_password(PW), role)
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    app = create_app(engine, data_dir=tmp_path, firebase_enabled=False)

    def client(user: str) -> TestClient:
        c = TestClient(app)
        r = c.post("/api/login", json={"username": user, "password": PW}, headers=H)
        assert r.status_code == 200, r.text
        return c

    yield client, db
    engine.stop()


def event(db, **kw) -> dict:
    now = time.time()
    e = {"ts": now, "first_seen": now, "last_seen": now, "camera_id": "gate", "direction": "IN"}
    e.update(kw)
    return db.insert_event(e)


# ---- parsing ----------------------------------------------------------------------------------
def test_plate_and_category_cleaning():
    assert clean_plate(" tn 09-ck 4521 ") == "TN09CK4521"
    assert clean_plate("AB1") is None
    assert clean_plate("X" * 13) is None
    assert parse_category("College Bus") == "college_bus"
    assert parse_category("FACULTY") == "staff"
    assert parse_category("Blacklisted") == "blocked"
    assert parse_category("alien") is None


def test_csv_import_rows_and_problems():
    text = (
        "﻿Plate,Name,Category,Note\n"
        "TN 45 AB 1234,Dr. Kumar,staff,Block A\n"
        "tn09ck4521,,bus,\n"
        "XY,Someone,staff,\n"
        "TN01AA0001,Someone,alien,\n"
        "\n"
        "TN45AB1234,Dr. Kumar,blocked,lost pass\n"  # repeated plate: the last row wins
    )
    vehicles, problems = parse_csv(text)
    by_plate = {v["plate"]: v for v in vehicles}
    assert set(by_plate) == {"TN45AB1234", "TN09CK4521"}
    assert by_plate["TN45AB1234"]["category"] == "blocked"
    assert by_plate["TN45AB1234"]["owner"] == "Dr. Kumar"
    assert by_plate["TN09CK4521"]["category"] == "college_bus"
    assert [p["line"] for p in problems] == [4, 5]


def test_csv_without_required_columns_is_refused():
    vehicles, problems = parse_csv("number,owner\nTN45AB1234,x\n")
    assert not vehicles
    assert "plate and category" in problems[0]["reason"]
    assert parse_csv("")[1][0]["reason"] == "The file is empty."


# ---- database and matching --------------------------------------------------------------------
def test_migration_creates_vehicles_table(tmp_path):
    db = Database(tmp_path / "v.db")
    assert db.schema_version() == SCHEMA_VERSION >= 3
    assert db.list_vehicles() == ([], 0)


def test_trusted_plate_matches_exactly_and_candidate_only_possibly(tmp_path):
    db = Database(tmp_path / "v.db")
    db.save_vehicles(
        [
            {"plate": "TN45AB1234", "owner": "Dr. Kumar", "category": "staff", "note": ""},
            {"plate": "TN09CK4521", "owner": "", "category": "blocked", "note": "stolen"},
        ],
        "admin",
    )
    trusted = event(db, plate="TN45AB1234", plate_candidate="TN45AB1234", status="accepted")
    unsure = event(db, plate="", plate_candidate="TN09CK4521", status="pending")
    stranger = event(db, plate="KA01MN0001", plate_candidate="KA01MN0001", status="accepted")
    out = with_vehicles(db, [trusted, unsure, stranger])
    assert out[0]["vehicle"]["match"] == "exact"
    assert out[0]["vehicle"]["owner"] == "Dr. Kumar"
    assert out[1]["vehicle"]["match"] == "possible"  # never shown as a confirmed registration
    assert out[1]["vehicle"]["category"] == "blocked"
    assert out[2]["vehicle"] is None


def test_save_updates_existing_vehicle(tmp_path):
    db = Database(tmp_path / "v.db")
    v = {"plate": "TN45AB1234", "owner": "A", "category": "staff", "note": ""}
    assert db.save_vehicles([v], "admin") == {"added": 1, "updated": 0}
    assert db.save_vehicles([{**v, "category": "blocked"}], "op") == {"added": 0, "updated": 1}
    row = db.get_vehicle("TN45AB1234")
    assert row["category"] == "blocked"
    assert row["updated_by"] == "op"
    with pytest.raises(ValueError, match="category"):
        db.save_vehicles([{**v, "category": "nope"}], "admin")


def test_search_escapes_like_wildcards(tmp_path):
    db = Database(tmp_path / "v.db")
    db.save_vehicles(
        [
            {"plate": "TN45AB1234", "owner": "100% sure", "category": "staff", "note": ""},
            {"plate": "TN45AB9999", "owner": "1000 sure", "category": "staff", "note": ""},
        ],
        "admin",
    )
    items, total = db.list_vehicles("100%")
    assert total == 1
    assert items[0]["plate"] == "TN45AB1234"


# ---- API ---------------------------------------------------------------------------------------
def test_admin_adds_vehicle_and_events_show_it(api):
    client, db = api
    admin = client("admin")
    r = admin.post(
        "/api/vehicles",
        json={"plate": "tn 45 ab 1234", "owner": "Dr. Kumar", "category": "staff"},
        headers=H,
    )
    assert r.status_code == 200, r.text
    assert r.json()["vehicle"]["plate"] == "TN45AB1234"
    event(db, plate="TN45AB1234", plate_candidate="TN45AB1234", status="accepted")
    guard = client("guard")
    items = guard.get("/api/events").json()["items"]
    assert items[0]["vehicle"]["owner"] == "Dr. Kumar"
    listing = guard.get("/api/vehicles", params={"q": "kumar"}).json()
    assert listing["total"] == 1
    assert listing["counts"] == {"staff": 1}
    hist = guard.get("/api/plates/TN45AB1234/history").json()
    assert hist["vehicle"]["category"] == "staff"
    assert admin.delete("/api/vehicles/TN45AB1234", headers=H).status_code == 200
    assert guard.get("/api/events").json()["items"][0]["vehicle"] is None


def test_only_admin_changes_the_list(api):
    client, _ = api
    body = {"plate": "TN45AB1234", "category": "blocked"}
    for user in ("guard", "op"):
        c = client(user)
        assert c.post("/api/vehicles", json=body, headers=H).status_code == 403
        assert (
            c.post("/api/vehicles/import", content=b"plate,category\n", headers=H).status_code
            == 403
        )
    assert client("guard").get("/api/vehicles.csv").status_code == 403
    assert client("op").get("/api/vehicles.csv").status_code == 200


def test_bad_vehicle_input_is_refused(api):
    client, _ = api
    admin = client("admin")
    assert (
        admin.post(
            "/api/vehicles", json={"plate": "AB", "category": "staff"}, headers=H
        ).status_code
        == 422
    )
    assert (
        admin.post(
            "/api/vehicles", json={"plate": "TN45AB1234", "category": "x"}, headers=H
        ).status_code
        == 422
    )
    assert admin.get("/api/vehicles", params={"category": "x"}).status_code == 422
    assert admin.delete("/api/vehicles/TN00ZZ0000", headers=H).status_code == 404


def test_csv_import_export_round_trip(api):
    client, db = api
    admin = client("admin")
    csv_text = (
        "plate,owner,category,note\n"
        "TN45AB1234,=HYPERLINK(1),staff,\n"
        "TN09CK4521,Bus 4,bus,\n"
        "bad,x,staff,\n"
    )
    r = admin.post("/api/vehicles/import", content=csv_text.encode(), headers=H)
    assert r.status_code == 200, r.text
    assert r.json() == {
        "added": 2,
        "updated": 0,
        "skipped": 1,
        "problems": [{"line": 4, "reason": "Not a plate: 'bad'"}],
    }
    out = admin.get("/api/vehicles.csv")
    assert out.headers["content-type"].startswith("text/csv")
    assert "'=HYPERLINK(1)" in out.text  # spreadsheet formulas are neutralised on export
    assert "TN09CK4521,Bus 4,college_bus," in out.text
    actions = [a["action"] for a in db.audit_entries()]
    assert "vehicles_imported" in actions
    assert "vehicles_exported" in actions


def test_csv_import_size_limit(api):
    client, _ = api
    big = b"plate,category\n" + b"TN45AB1234,staff\n" * 150_000
    assert client("admin").post("/api/vehicles/import", content=big, headers=H).status_code == 413


def test_excel_cp1252_csv_is_accepted(api):
    client, db = api
    data = "plate,owner,category\nTN45AB1234,José,staff\n".encode("cp1252")
    r = client("admin").post("/api/vehicles/import", content=data, headers=H)
    assert r.json()["added"] == 1
    assert db.get_vehicle("TN45AB1234")["owner"] == "José"
