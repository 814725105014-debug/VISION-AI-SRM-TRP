"""Desktop launcher used by the Windows installer's "VISION AI" shortcut.

Runs without a console window: starts the gate system in the background, opens the dashboard in
its own window (an app window of Microsoft Edge, which Windows 10/11 include, or of Chrome: no
address bar or tabs, its own taskbar icon; the normal browser when neither is found) and shows an
icon next to the clock with "Open dashboard" and "Stop VISION AI". Starting it again while it runs
only opens the dashboard. Output goes to `data/vision_ai.log`.

    pythonw -m vision_ai.desktop [--data-dir DIR] [--models-dir DIR] [--port 8000] [--browser]
"""
# pylint: disable=import-outside-toplevel  # optional GUI modules load only when available

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP = "VISION AI"


def default_data_dir() -> Path:
    """Per-user, writable: %LOCALAPPDATA%\\VISION AI\\data on Windows, ~/.local/share elsewhere."""
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "share")
    return Path(base) / APP / "data"


def default_models_dir() -> Path:
    """`models` next to the installed program (the installer puts them there)."""
    here = Path(sys.executable).resolve().parent
    for candidate in (here.parent / "models", here / "models", Path.cwd() / "models"):
        if candidate.is_dir():
            return candidate
    return here.parent / "models"


def app_browser() -> str | None:
    """Microsoft Edge or Google Chrome, which can show a page as a window of its own."""
    if sys.platform == "win32":
        roots = [os.environ.get(k) for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
        tails = (
            ("Microsoft", "Edge", "Application", "msedge.exe"),
            ("Google", "Chrome", "Application", "chrome.exe"),
        )
        for tail in tails:
            for root in roots:
                if root and (exe := Path(root, *tail)).is_file():
                    return str(exe)
        return None
    names = ("microsoft-edge", "google-chrome", "chromium", "chromium-browser")
    return next((p for n in names if (p := shutil.which(n))), None)


def window_command(exe: str, url: str, profile: Path) -> list[str]:
    """Open `url` as an app window. Its own profile folder keeps the sign-in and gives the window
    its own taskbar entry, apart from the person's everyday browser."""
    return [
        exe,
        f"--app={url}",
        f"--user-data-dir={profile}",
        "--window-size=1440,900",
        "--no-first-run",
        "--no-default-browser-check",
    ]


def open_dashboard(url: str, data_dir: Path, *, browser: bool = False) -> None:
    """The dashboard in its own window; in the normal browser if asked or if that fails."""
    exe = None if browser else app_browser()
    if exe:
        try:
            subprocess.Popen(  # pylint: disable=consider-using-with
                window_command(exe, url, data_dir / "window"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            return
        except OSError as exc:
            print(f"No app window ({exc}); opening the browser.")
    webbrowser.open(url)


def is_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return bool(json.load(r).get("ok"))
    except (OSError, ValueError):
        return False


def message(text: str) -> None:
    """A Windows message box (the launcher has no console); printed elsewhere."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.MessageBoxW(None, text, APP, 0x40)  # type: ignore[attr-defined]
    else:
        print(text)


def wait_until_up(port: int, seconds: float, server_thread: threading.Thread) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline and server_thread.is_alive():
        if is_running(port):
            return True
        time.sleep(0.5)
    return False


def _tray_image():
    """The VISION AI badge from the dashboard's static folder, sized for the tray."""
    # pylint: disable-next=import-error
    from PIL import Image  # type: ignore[import-not-found]  # noqa: PLC0415

    logo = Path(__file__).resolve().parent / "static" / "vision-ai-logo.png"
    return Image.open(logo).convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)


def run_tray(open_it, stop) -> None:
    """Block in the tray icon's loop until "Stop" is chosen; without pystray, block forever."""
    try:
        import pystray  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError:  # e.g. a developer install without the desktop extra
        threading.Event().wait()
        return

    def on_open(_icon=None, _item=None) -> None:
        open_it()

    def on_stop(icon, _item=None) -> None:
        icon.visible = False
        stop()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open dashboard", on_open, default=True),
        pystray.MenuItem("Stop VISION AI", on_stop),
    )
    try:
        pystray.Icon("vision_ai", _tray_image(), f"{APP}: running", menu).run()
    except Exception as exc:  # pylint: disable=broad-exception-caught  # no tray: keep serving
        print(f"No tray icon ({exc}); VISION AI keeps running. Stop it from Task Manager.")
        threading.Event().wait()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vision_ai.desktop", description=__doc__)
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    p.add_argument("--browser", action="store_true", help="open it in a browser tab, not a window")
    args = p.parse_args(argv)
    url = f"http://127.0.0.1:{args.port}"

    def open_it() -> None:
        open_dashboard(url, args.data_dir, browser=args.browser)

    if is_running(args.port):
        if not args.no_browser:
            open_it()
        return 0

    args.data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.models_dir or default_models_dir()
    log = open(args.data_dir / "vision_ai.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115  # pylint: disable=consider-using-with
    sys.stdout = sys.stderr = log  # pythonw has no console
    print(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting; models: {models_dir}")

    from vision_ai import __main__ as cli  # noqa: PLC0415

    result: dict[str, int] = {}

    def serve() -> None:
        result["code"] = cli.main(
            [
                "--data-dir",
                str(args.data_dir),
                "--models-dir",
                str(models_dir),
                "run",
                "--port",
                str(args.port),
            ]
        )

    server_thread = threading.Thread(target=serve, name="vision-ai-server", daemon=True)
    server_thread.start()
    if not wait_until_up(args.port, 90, server_thread):
        server_thread.join(timeout=1)
        message(
            f"{APP} could not start (code {result.get('code', '?')}).\n\n"
            f"Details are in:\n{args.data_dir / 'vision_ai.log'}\n\n"
            f"If another program uses port {args.port}, close it and try again."
        )
        return 1
    if not args.no_browser:
        open_it()

    def stop() -> None:
        for server in list(cli.RUNNING):
            server.should_exit = True

    run_tray(open_it, stop)
    stop()
    server_thread.join(timeout=20)
    with contextlib.suppress(Exception):
        log.flush()
    return result.get("code", 0)


if __name__ == "__main__":
    sys.exit(main())
