"""Command line for VISION AI.

    python -m vision_ai run                       start cameras + dashboard (http://127.0.0.1:8000)
    python -m vision_ai models download           fetch models once (needs internet)
    python -m vision_ai user add admin --role admin
    python -m vision_ai camera add gate --name "Main gate" --source 192.168.1.7:8080 --mode line
    python -m vision_ai check 192.168.1.7:8080    test that a camera opens
    python -m vision_ai replay clip.mp4 ...       process a recording offline
    python -m vision_ai scan image-or-folder --out results
    python -m vision_ai evaluate plates|events    accuracy reports
    python -m vision_ai benchmark clip.mp4        speed report for this PC
    python -m vision_ai export-verified --out d   human-verified plate crops for training

Running `python -m vision_ai --source demo` (the prototype's command) still works: it registers or
updates a camera called "main" with that address and starts the system.
"""
# pylint: disable=import-outside-toplevel  # heavy/optional modules load only when needed

from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import logging
import os
import sys
from pathlib import Path

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
RUNNING: list = []  # the uvicorn server of a `run` in progress, for vision_ai.desktop


def _paths(args) -> tuple[Path, Path]:
    return Path(args.data_dir), Path(args.models_dir)


def _db(args):
    from vision_ai.db import Database  # noqa: PLC0415

    data_dir, _ = _paths(args)
    return Database(data_dir / "vision_ai.db")


def _ask(prompt: str) -> str:
    # getpass hides typing but, on Windows, reads the console directly and hangs when input is
    # piped or the terminal is not a real console; fall back to a normal line read there.
    if sys.stdin is not None and sys.stdin.isatty():
        return getpass.getpass(prompt)
    print(prompt, end="", flush=True)
    return sys.stdin.readline().rstrip("\r\n") if sys.stdin else ""


def _password(prompt: str = "Password: ") -> str:
    from vision_ai.auth import MIN_LOGIN_LENGTH  # noqa: PLC0415

    env = os.environ.get("VISION_AI_PASSWORD")
    if env:
        if len(env) < MIN_LOGIN_LENGTH:
            raise SystemExit(f"VISION_AI_PASSWORD must be at least {MIN_LOGIN_LENGTH} characters.")
        return env
    for _ in range(3):
        hidden = ", typing is hidden" if sys.stdin is not None and sys.stdin.isatty() else ""
        first = _ask(f"{prompt}(at least {MIN_LOGIN_LENGTH} characters{hidden}) ")
        if len(first) < MIN_LOGIN_LENGTH:
            print(f"  Too short: use at least {MIN_LOGIN_LENGTH} characters.")
            continue
        if _ask("Repeat password: ") != first:
            print("  The two passwords do not match. Try again.")
            continue
        return first
    raise SystemExit("No account was changed.")


# ---- run -----------------------------------------------------------------------------------
def cmd_run(args) -> int:
    from vision_ai.instance import AlreadyRunningError, InstanceLock  # noqa: PLC0415

    data_dir, models_dir = _paths(args)
    lock = InstanceLock(data_dir)
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        print(f"{exc}. Stop the other copy first.")
        return 2
    try:
        return _run(args, data_dir, models_dir)
    finally:
        lock.release()


def _run(args, data_dir, models_dir) -> int:  # noqa: PLR0915 - the start-up steps, in order
    import uvicorn  # noqa: PLC0415

    from vision_ai.cameras import CameraSourceError, validate_source  # noqa: PLC0415
    from vision_ai.cloud import CloudSync  # noqa: PLC0415
    from vision_ai.config import CameraConfig, LineConfig  # noqa: PLC0415
    from vision_ai.engine import Engine  # noqa: PLC0415
    from vision_ai.evidence import EvidenceStore, RetentionWorker  # noqa: PLC0415
    from vision_ai.server import create_app  # noqa: PLC0415

    db = _db(args)
    host = args.host
    if host not in LOOPBACK:
        if not args.allow_lan:
            print(
                f"Refusing to listen on {host}: the dashboard is only reachable from this PC "
                "by default.\n"
                "If the gate network is trusted, add --allow-lan "
                "(and preferably --ssl-certfile/--ssl-keyfile).\n"
                "Never expose VISION AI directly to the internet."
            )
            return 2
        try:
            if ipaddress.ip_address(host).is_global:
                print("Refusing to bind to a public IP address.")
                return 2
        except ValueError:
            pass
        if db.count_users("admin") == 0:
            print(
                "Create an admin account before enabling LAN access: "
                "python -m vision_ai user add NAME --role admin"
            )
            return 2

    if args.source is not None:
        try:
            src = validate_source(
                args.source,
                data_dir=data_dir,
                allowed_hosts=db.load_settings().security.allowed_camera_hosts,
            )
        except CameraSourceError as exc:
            print(f"--source rejected: {exc}")
            return 2
        existing = db.get_camera("main")
        db.save_camera(
            CameraConfig(
                id="main",
                name=existing.name if existing else "Main gate",
                source=src,
                mode=existing.mode if existing else "line",
                line=existing.line if existing else LineConfig(),
            )
        )

    evidence = EvidenceStore(data_dir / "evidence")
    engine = Engine(db, evidence, model_dir=models_dir)
    retention = RetentionWorker(db, evidence, engine.get_settings, data_dir=data_dir)
    cloud = CloudSync(db, evidence, engine.get_settings, data_dir)
    engine.start()
    retention.start()
    cloud.start()
    if db.count_users() == 0:
        print(
            "\n  Sign in with the configured Firebase administrator account "
            "when the dashboard opens.\n"
        )
    if not db.list_cameras():
        print(
            "  No cameras configured. Add one from the dashboard (Settings -> Cameras) "
            "or with `camera add`."
        )
    scheme = "https" if args.ssl_certfile else "http"
    shown = "localhost" if host in LOOPBACK else host
    print(f"\n  VISION AI dashboard -> {scheme}://{shown}:{args.port}\n")
    app = create_app(
        engine,
        data_dir=data_dir,
        secure_cookies=bool(args.ssl_certfile),
        retention=retention,
        cloud=cloud,
        firebase_enabled=True,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=args.port,
            log_level="warning",
            ssl_certfile=args.ssl_certfile,
            ssl_keyfile=args.ssl_keyfile,
        )
    )
    RUNNING.append(server)  # lets the desktop launcher stop it from its tray menu
    try:
        server.run()
        if not server.started:
            print(f"Could not start the dashboard on port {args.port}: is it already in use?")
            return 3
    finally:
        RUNNING.remove(server)
        retention.stop()
        cloud.stop()
        engine.stop()
        db.close()
    return 0


# ---- check ---------------------------------------------------------------------------------
def cmd_check(args) -> int:
    from vision_ai.cameras import open_address, redact  # noqa: PLC0415
    from vision_ai.source import check_source  # noqa: PLC0415

    result = check_source(open_address(args.address), timeout=12)
    label = redact(args.address)
    if result["ok"]:
        print(f"OK    {label}  {result['width']}x{result['height']}  ~{result['fps']} fps")
        return 0
    print(f"FAIL  {label}: {result['error']}")
    return 1


# ---- models --------------------------------------------------------------------------------
def cmd_models(args) -> int:
    from vision_ai import models  # noqa: PLC0415

    _, models_dir = _paths(args)
    names = args.names or list(models.DEFAULT_SET)
    if args.action == "download":
        for n in names:
            paths = models.download(n, models_dir, force=args.force)
            print(f"OK  {n}: {', '.join(str(p) for p in paths.values())}")
        return 0
    if args.action == "verify":
        bad = 0
        for n in names:
            problems = models.verify(n, models_dir)
            print(
                f"{'OK ' if not problems else 'BAD'}  {n}"
                + ("" if not problems else f": {'; '.join(problems)}")
            )
            bad += bool(problems)
        return 1 if bad else 0
    for n, spec in models.REGISTRY.items():
        try:
            models.resolve(n, models_dir)
            state = "installed"
        except models.ModelMissingError:
            state = "missing"
        print(f"{n:22} {spec.kind:8} {spec.licence:11} {state:10} {spec.source}")
    return 0


# ---- users ---------------------------------------------------------------------------------
def cmd_user(args) -> int:
    from vision_ai.auth import hash_password  # noqa: PLC0415

    db = _db(args)
    if args.action == "list":
        for u in db.list_users():
            print(f"{u['username']:20} {u['role']:9} {'disabled' if u['disabled'] else 'active'}")
        return 0
    if not args.username:
        raise SystemExit("username required")
    if args.action == "add":
        if db.get_user(args.username):
            raise SystemExit("User exists. Use `user passwd` or `user role`.")
        role = args.role
        if role is None:
            # The very first account must be able to configure the system.
            role = "admin" if db.count_users() == 0 else "security"
            print(f"No --role given: creating {'an' if role == 'admin' else 'a'} {role} account.")
        db.upsert_user(args.username, hash_password(_password()), role)
        db.audit("cli", "user_saved", {"target": args.username, "role": role})
        print(
            f"Created {role} '{args.username}' in {Path(args.data_dir).resolve()}.\n"
            "Start with `python -m vision_ai run` from this same folder and sign in at "
            "http://127.0.0.1:8000"
        )
    elif args.action == "passwd":
        u = db.get_user(args.username) or {}
        if not u:
            raise SystemExit("No such user.")
        db.upsert_user(
            args.username,
            hash_password(_password("New password: ")),
            u["role"],
            bool(u["disabled"]),
        )
        db.audit("cli", "password_changed", {"target": args.username})
        print("Password changed; existing sessions signed out.")
    elif args.action in ("disable", "enable", "role"):
        u = db.get_user(args.username) or {}
        if not u:
            raise SystemExit("No such user.")
        if args.action == "role" and args.role is None:
            raise SystemExit("Give the new role with --role admin|operator|security.")
        role = args.role if args.action == "role" else u["role"]
        disabled = args.action == "disable" or (bool(u["disabled"]) and args.action == "role")
        db.upsert_user(args.username, None, role, disabled)
        db.audit("cli", f"user_{args.action}", {"target": args.username, "role": role})
        print("Done.")
    elif args.action == "delete":
        print("Deleted." if db.delete_user(args.username) else "No such user.")
    return 0


# ---- campus cloud --------------------------------------------------------------------------
def cmd_cloud(args) -> int:
    from vision_ai import __version__, cloud  # noqa: PLC0415
    from vision_ai.evidence import EvidenceStore  # noqa: PLC0415

    db = _db(args)
    data_dir, _ = _paths(args)
    settings = db.load_settings()
    cfg = settings.cloud
    if args.action == "setup":
        patch = {
            k: v
            for k, v in {
                "firebase_login": args.firebase_login,
                "firebase_api_key": args.firebase_api_key,
                "firebase_default_role": args.firebase_default_role,
                "supabase_url": args.supabase_url,
                "publishable_key": args.publishable_key,
                "campus_id": args.campus,
                "api_url": args.api_url,
                "supabase_login": args.login,
                "upload": args.upload,
                "upload_kinds": args.kinds.split(",") if args.kinds else None,
                "include_tests": args.include_tests,
            }.items()
            if v is not None
        }
        try:
            settings = settings.merged({"cloud": patch})
        except ValueError as exc:
            raise SystemExit(f"Not saved: {exc}") from exc
        db.save_settings(settings, user="cli")
        db.audit("cli", "cloud_settings_saved", patch)
        print("Saved. Restart VISION AI so the running program uses them.")
        cfg = settings.cloud
    if args.action == "activate":
        if not cfg.api_url:
            raise SystemExit("Set the Worker address first: cloud setup --api-url https://...")
        if not args.device_id or not args.code:
            raise SystemExit("Give --device-id and --code (the vac_... code from the admin).")
        from vision_ai.gate_uploader import AlreadyActivated, GateClient  # noqa: PLC0415

        path = cloud.credentials_path(data_dir)
        try:
            GateClient.activate(
                cfg.api_url,
                args.device_id,
                args.code,
                creds_path=path,
                platform=sys.platform,
                agent_version=f"vision-ai/{__version__}",
            )
        except AlreadyActivated as exc:
            raise SystemExit(f"{exc}. Credentials: {path}") from exc
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise SystemExit(f"Activation failed: {exc}") from exc
        db.audit("cli", "cloud_device_activated", {"device_id": args.device_id})
        print(f"Activated. Device credentials saved (owner-only) in {path}")
        return 0
    if args.action == "test-login":
        return _cloud_test_login(db, cfg, args.email)
    sync = cloud.CloudSync(db, EvidenceStore(data_dir / "evidence"), lambda: settings, data_dir)
    if args.action == "sync":
        print(json.dumps(sync.run_once(), indent=1))
        if sync.last_error:
            print(sync.last_error)
    print(json.dumps({"settings": cfg.model_dump(), **sync.status()}, indent=1, default=str))
    return 0


def _cloud_test_login(db, cfg, email: str | None) -> int:
    from vision_ai import cloud  # noqa: PLC0415

    if not email:
        raise SystemExit("Give --email of a campus account.")
    email = email.strip().lower()
    try:
        if cfg.firebase_login:
            if not cloud.firebase_password_ok(cfg, email, _ask_secret()):
                print("Refused by Firebase (wrong e-mail or password, or account disabled).")
                return 1
            user = db.get_user(email)
            if user is None:
                print("Firebase accepts the password. VISION AI access is decided at the first")
                print(f"sign-in (new accounts: {cfg.firebase_default_role}).")
            else:
                state = "switched off" if user["disabled"] else "allowed"
                print(f"Firebase accepts the password. In VISION AI: {user['role']}, {state}.")
            return 0
        role = cloud.supabase_role(cfg, email, _ask_secret())
    except cloud.CloudUnavailableError as exc:
        raise SystemExit(f"Sign-in service not reachable: {exc}") from exc
    print(f"Signs in as: {role}" if role else "Refused (wrong password, campus or role).")
    return 0 if role else 1


def _ask_secret() -> str:
    return os.environ.get("VISION_AI_PASSWORD") or getpass.getpass("Password (hidden): ")


# ---- cameras -------------------------------------------------------------------------------
def cmd_camera(args) -> int:
    from vision_ai.cameras import CameraSourceError, redact, validate_source  # noqa: PLC0415
    from vision_ai.config import CameraConfig, LineConfig  # noqa: PLC0415

    db = _db(args)
    data_dir, _ = _paths(args)
    if args.action == "list":
        for c in db.list_cameras():
            print(
                f"{c.id:12} {c.mode:5} {'on ' if c.enabled else 'off'} "
                f"{c.name:20} {redact(c.source)}"
            )
        return 0
    if args.action == "remove":
        print("Removed." if db.delete_camera(args.id) else "No such camera.")
        return 0
    if not args.id or not args.source:
        raise SystemExit("camera add needs an ID and --source")
    try:
        src = validate_source(
            args.source,
            data_dir=data_dir,
            allowed_hosts=db.load_settings().security.allowed_camera_hosts,
        )
    except CameraSourceError as exc:
        print(f"Rejected: {exc}")
        return 2
    line = LineConfig()
    if args.line:
        x1, y1, x2, y2 = (float(v) for v in args.line.split(","))
        line = LineConfig(x1=x1, y1=y1, x2=x2, y2=y2, in_side=args.in_side)
    db.save_camera(
        CameraConfig(
            id=args.id,
            name=args.name or args.id,
            gate=args.gate,
            source=src,
            mode=args.mode,
            line=line,
        )
    )
    db.audit("cli", "camera_saved", {"camera": args.id, "address": redact(src), "mode": args.mode})
    print(f"Saved camera '{args.id}' ({redact(src)}, mode {args.mode}).")
    return 0


# ---- replay / benchmark / evaluation -------------------------------------------------------
def _replay_setup(args):
    from vision_ai.config import CameraConfig, LineConfig  # noqa: PLC0415
    from vision_ai.db import Database  # noqa: PLC0415
    from vision_ai.detectors import load_models  # noqa: PLC0415
    from vision_ai.evidence import EvidenceStore  # noqa: PLC0415

    _, models_dir = _paths(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = Database(out / "replay.db")
    settings = db.load_settings()
    if args.settings_from:
        settings = Database(args.settings_from).load_settings()
    if getattr(args, "no_motion_gate", False):
        settings.detection.motion_gate = False
    settings.testing.active = False  # a replay stands in for a live gate: its results are scored
    line = LineConfig()
    if args.line:
        x1, y1, x2, y2 = (float(v) for v in args.line.split(","))
        line = LineConfig(x1=x1, y1=y1, x2=x2, y2=y2, in_side=args.in_side)
    # frames are fed directly; "replay" is only a label (a "demo" source would mark them as tests)
    cam = CameraConfig(id="replay", name="replay", source="replay", mode=args.mode, line=line)
    bundle = load_models(settings.detection, settings.ocr, models_dir)
    return db, EvidenceStore(out / "evidence"), settings, cam, bundle


def cmd_replay(args) -> int:
    from vision_ai.engine import replay_video  # noqa: PLC0415

    db, evidence, settings, cam, bundle = _replay_setup(args)

    def progress(i: int, total: int) -> None:
        if i % 100 == 0:
            print(f"  frame {i}/{total or '?'}", file=sys.stderr)

    events, pipeline = replay_video(
        args.video,
        cam,
        bundle,
        db,
        evidence,
        settings,
        every_nth=args.every,
        max_frames=args.max_frames,
        progress=progress,
        annotated_path=args.annotated,
    )
    for e in events:
        print(
            f"{e['ts']:8.2f}s  {e['direction']:7} {e['vehicle_type']:10} "
            f"{e['plate_candidate'] or '-':12} {e['status']}"
        )
    print(json.dumps(pipeline.diagnostics(), indent=2))
    print(f"\n{len(events)} events written to {Path(args.out) / 'replay.db'}")
    if args.annotated:
        print(f"Annotated video written to {args.annotated}")
    return 0


def cmd_scan(args) -> int:
    """Scan still images and export annotated images, crops, and OCR details."""
    from vision_ai.config import Settings  # noqa: PLC0415
    from vision_ai.detectors import load_models  # noqa: PLC0415
    from vision_ai.scanner import scan_images  # noqa: PLC0415

    settings = Settings()
    if args.settings_from:
        from vision_ai.db import Database  # noqa: PLC0415

        settings = Database(args.settings_from).load_settings()
    _, models_dir = _paths(args)
    bundle = load_models(settings.detection, settings.ocr, models_dir)
    rows = scan_images(
        args.input,
        args.out,
        bundle,
        settings,
        recursive=args.recursive,
        run_ocr=not args.detect_only,
    )
    counts: dict[str, int] = {}
    for row in rows:
        status = row.get("plate_status", "image_error")
        counts[status] = counts.get(status, 0) + 1
    print(f"Scanned {len(rows)} vehicle/plate rows from {args.input}")
    print(json.dumps(counts, indent=2))
    print(f"\nAnnotated images, crops, CSV, and JSON written to {args.out}")
    return 0


def cmd_benchmark(args) -> int:
    from vision_ai.engine import replay_video  # noqa: PLC0415
    from vision_ai.metrics import SystemMonitor  # noqa: PLC0415

    args.out = args.out or str(Path(args.data_dir) / "benchmark")
    args.no_motion_gate = True
    db, evidence, settings, cam, bundle = _replay_setup(args)
    import time  # noqa: PLC0415

    t0 = time.perf_counter()
    events, pipeline = replay_video(
        args.video, cam, bundle, db, evidence, settings, max_frames=args.max_frames
    )
    wall = time.perf_counter() - t0
    diag = pipeline.diagnostics()
    frames = diag["counters"]["frames"]
    report = {
        "video": str(args.video),
        "frames_processed": frames,
        "wall_seconds": round(wall, 2),
        "processing_fps": round(frames / wall, 2) if wall else None,
        "stages_ms": diag["stages_ms"],
        "events": len(events),
        "model_version": bundle.version,
        "system": SystemMonitor(Path(args.data_dir)).snapshot(),
    }
    print(json.dumps(report, indent=2))
    return 0


def cmd_evaluate(args) -> int:
    from vision_ai import evaluation  # noqa: PLC0415

    if args.kind == "plates":
        report = evaluation.evaluate_plates_cli(args)
    else:
        report = evaluation.evaluate_events_cli(args)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    return 0


def cmd_export_verified(args) -> int:
    from vision_ai import evaluation  # noqa: PLC0415

    data_dir, _ = _paths(args)
    n = evaluation.export_verified(
        _db(args), data_dir / "evidence", Path(args.out), include_auto=args.include_auto
    )
    print(f"Exported {n} human-verified plate images to {args.out}")
    return 0


# ---- parser --------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915 - one flat parser definition
    # The options may be given before or after the subcommand. Subcommands use SUPPRESS so their
    # copy of an option never overwrites a value given before the subcommand.
    top = argparse.ArgumentParser(add_help=False)
    top.add_argument(
        "--data-dir", default="data", help="database, evidence and test videos (default: data)"
    )
    top.add_argument("--models-dir", default="models", help="local model files (default: models)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir", default=argparse.SUPPRESS, help="database, evidence and test videos"
    )
    common.add_argument("--models-dir", default=argparse.SUPPRESS, help="local model files")

    p = argparse.ArgumentParser(
        prog="vision_ai", description="VISION AI campus gate ANPR", parents=[top]
    )
    sub = p.add_subparsers(dest="cmd")

    def run_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--host", default="127.0.0.1", help="listen address (default: this PC only)"
        )
        sp.add_argument("--port", type=int, default=8000)
        sp.add_argument(
            "--allow-lan", action="store_true", help="required to listen on a non-loopback address"
        )
        sp.add_argument("--ssl-certfile")
        sp.add_argument("--ssl-keyfile")
        sp.add_argument(
            "--source", help="(prototype compatibility) set camera 'main' to this address"
        )

    run_args(p)
    p.add_argument(
        "--check",
        action="store_true",
        help="(prototype compatibility) only test --source, then exit",
    )
    run_args(sub.add_parser("run", parents=[common], help="start the gate system and dashboard"))

    c = sub.add_parser("check", parents=[common], help="test that a camera address opens")
    c.add_argument("address")

    m = sub.add_parser("models", parents=[common], help="list, download or verify local models")
    m.add_argument("action", choices=["list", "download", "verify"])
    m.add_argument("names", nargs="*")
    m.add_argument("--force", action="store_true")

    u = sub.add_parser("user", parents=[common], help="manage dashboard accounts")
    u.add_argument(
        "action", choices=["add", "passwd", "role", "disable", "enable", "delete", "list"]
    )
    u.add_argument("username", nargs="?")
    u.add_argument(
        "--role",
        choices=["admin", "operator", "security"],
        default=None,
        help="default: admin for the first account, otherwise security",
    )

    cam = sub.add_parser("camera", parents=[common], help="manage cameras")
    cam.add_argument("action", choices=["add", "list", "remove"])
    cam.add_argument("id", nargs="?")
    cam.add_argument("--name")
    cam.add_argument("--gate", default="Main gate", help="gate this camera belongs to")
    cam.add_argument("--source")
    cam.add_argument("--mode", choices=["in", "out", "line"], default="line")
    cam.add_argument("--line", help="x1,y1,x2,y2 in 0..1 image coordinates")
    cam.add_argument("--in-side", choices=["left", "right"], default="left")

    def replay_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("video")
        sp.add_argument("--mode", choices=["in", "out", "line"], default="line")
        sp.add_argument("--line", help="x1,y1,x2,y2 in 0..1 image coordinates")
        sp.add_argument("--in-side", choices=["left", "right"], default="left")
        sp.add_argument("--max-frames", type=int)
        sp.add_argument(
            "--settings-from", help="copy settings from this database (e.g. data/vision_ai.db)"
        )

    r = sub.add_parser("replay", parents=[common], help="process a recorded video offline")
    replay_args(r)
    r.add_argument("--annotated", help="write an annotated MP4 for visual verification")
    r.add_argument("--out", default="data/replay")
    r.add_argument("--every", type=int, default=1, help="process every Nth frame")
    r.add_argument("--no-motion-gate", action="store_true")

    scan = sub.add_parser(
        "scan", parents=[common], help="detect and extract plates from an image or image folder"
    )
    scan.add_argument("input", help="image file or folder containing images")
    scan.add_argument("--out", default="data/scan", help="output folder for crops and reports")
    scan.add_argument("--recursive", action="store_true", help="scan nested folders too")
    scan.add_argument(
        "--detect-only", action="store_true", help="skip OCR and export detections only"
    )
    scan.add_argument("--settings-from", help="use OCR/model settings from a database")

    b = sub.add_parser(
        "benchmark", parents=[common], help="measure speed of every stage on this PC"
    )
    replay_args(b)
    b.add_argument("--out")

    e = sub.add_parser("evaluate", parents=[common], help="accuracy reports")
    e.add_argument("kind", choices=["plates", "events"])
    e.add_argument("--labels", help="plates: CSV with filename,plate[,x1,y1,x2,y2]")
    e.add_argument("--images", help="plates: folder with the images")
    e.add_argument("--truth", help="events: CSV with ts,plate,direction (seconds or epoch)")
    e.add_argument("--db", help="events: database to score (default: data/vision_ai.db)")
    e.add_argument("--camera")
    e.add_argument("--tolerance", type=float, default=5.0, help="events: match window in seconds")
    e.add_argument("--report", help="also write the JSON report here")

    cl = sub.add_parser(
        "cloud", parents=[common], help="campus cloud: Firebase or Supabase sign-in, photo upload"
    )
    cl.add_argument("action", choices=["setup", "activate", "status", "sync", "test-login"])
    cl.add_argument("--firebase-api-key", help="the web apiKey (AIza..., public by design)")
    cl.add_argument(
        "--firebase-login",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Firebase e-mail sign-in on/off",
    )
    cl.add_argument(
        "--firebase-default-role",
        choices=["none", "security", "operator"],
        help="role of a new Firebase account (none: waits for an administrator)",
    )
    cl.add_argument("--supabase-url", help="https://<project>.supabase.co")
    cl.add_argument("--publishable-key", help="sb_publishable_... (public key)")
    cl.add_argument("--campus", help="campus id in the accounts' app_metadata, e.g. srm-trp")
    cl.add_argument("--api-url", help="the vision-ai-api Worker, https://...workers.dev")
    onoff = argparse.BooleanOptionalAction
    cl.add_argument("--login", action=onoff, default=None, help="Supabase sign-in on/off")
    cl.add_argument("--upload", action=onoff, default=None, help="photo upload on/off")
    cl.add_argument("--kinds", help="photos to upload: plate,vehicle,frame")
    cl.add_argument("--include-tests", action=onoff, default=None)
    cl.add_argument("--device-id", help="activate: the device id the admin registered")
    cl.add_argument("--code", help="activate: the one-time vac_... activation code")
    cl.add_argument("--email", help="test-login: a Supabase account e-mail")

    x = sub.add_parser(
        "export-verified", parents=[common], help="export human-verified plate crops"
    )
    x.add_argument("--out", required=True)
    x.add_argument(
        "--include-auto",
        action="store_true",
        help="also include auto-accepted (NOT human-verified)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    if args.cmd is None and getattr(args, "check", False):
        args.address = args.source if args.source is not None else "0"
        return cmd_check(args)
    handlers = {
        None: cmd_run,
        "run": cmd_run,
        "check": cmd_check,
        "models": cmd_models,
        "user": cmd_user,
        "camera": cmd_camera,
        "replay": cmd_replay,
        "scan": cmd_scan,
        "benchmark": cmd_benchmark,
        "evaluate": cmd_evaluate,
        "export-verified": cmd_export_verified,
        "cloud": cmd_cloud,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
