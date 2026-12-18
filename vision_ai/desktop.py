"""Desktop launcher used by the Windows installer's "VISION AI" shortcut.

Runs without a console window: starts the gate system in the background and opens the dashboard
in VISION AI's own program window (pywebview, drawn by Windows' built-in WebView2 component: a
window of this program, with its own title, icon and taskbar entry, not a browser). Closing the
window hides it while the cameras keep recording; the icon next to the clock has "Open dashboard"
and "Stop VISION AI". Starting it again while it runs brings the window back.

Without that component the dashboard opens as an app window of Microsoft Edge or Chrome, and
without those in the normal browser. Output goes to `data/vision_ai.log`.

    pythonw -m vision_ai.desktop [--data-dir DIR] [--models-dir DIR] [--port 8000] [--browser]
"""

# pylint: disable=import-error  # pystray and webview are optional platform extras.
# pylint: disable=import-outside-toplevel  # optional GUI modules load only when available

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from vision_ai.instance import AlreadyRunningError, InstanceLock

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


# ---- VISION AI's own window ------------------------------------------------------------------
SHOW = b"show"


def window_icon(data_dir: Path) -> str | None:
    """The VISION AI badge as a Windows .ico for the window and taskbar (made once)."""
    ico = data_dir / "window" / "vision-ai.ico"
    if not ico.is_file():
        try:
            ico.parent.mkdir(parents=True, exist_ok=True)
            _tray_image().save(ico, sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
        except (ImportError, OSError):
            return None
    return str(ico)


def listen_for_show(data_dir: Path, show) -> socket.socket:
    """A second start of the shortcut asks this one to bring its window back, through a local
    socket whose port is written to `data/window.port` (this PC only)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    (data_dir / "window.port").write_text(str(srv.getsockname()[1]), encoding="utf-8")

    def loop() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return  # closed at shutdown
            with conn:
                conn.settimeout(2)
                with contextlib.suppress(OSError):
                    if conn.recv(16) == SHOW:
                        show()

    threading.Thread(target=loop, name="window-show", daemon=True).start()
    return srv


def ask_to_show(data_dir: Path) -> bool:
    """True when a running VISION AI window was asked to come to the front."""
    try:
        port = int((data_dir / "window.port").read_text(encoding="utf-8"))
        with socket.create_connection(("127.0.0.1", port), timeout=2) as conn:
            conn.sendall(SHOW)
        return True
    except (OSError, ValueError):
        return False


def another_copy_starting(data_dir: Path) -> bool:
    """True when another VISION AI holds the data folder (e.g. the shortcut was clicked twice)."""
    try:
        with InstanceLock(data_dir):
            return False
    except AlreadyRunningError:
        return True


def show_running_copy(data_dir: Path, port: int, open_it, browser: bool, wait: float = 90) -> bool:
    """Wait for the copy that is starting, then bring its window forward (or open the dashboard)."""
    deadline = time.time() + wait
    up_since = 0.0
    while time.time() < deadline:
        if not browser and ask_to_show(data_dir):
            return True
        if is_running(port):
            up_since = up_since or time.time()
            # Its own window appears a moment after the server; without one, open the dashboard.
            if browser or time.time() - up_since > 10:
                open_it()
                return True
        time.sleep(0.5)
    return False


def native_window_possible() -> bool:
    """pywebview with Windows' WebView2 (Windows 10/11). Elsewhere the browser window is used."""
    if sys.platform != "win32":
        return False
    try:
        import webview  # type: ignore[import-not-found]  # noqa: F401, PLC0415  # pylint: disable=unused-import
    except ImportError:
        return False
    return True


def tray_icon(open_it, quit_all):
    """The icon next to the clock, running on its own thread; None without pystray."""
    try:
        import pystray  # type: ignore[import-not-found]  # noqa: PLC0415

        menu = pystray.Menu(
            pystray.MenuItem("Open dashboard", lambda *_: open_it(), default=True),
            pystray.MenuItem("Stop VISION AI", lambda *_: quit_all()),
        )
        icon = pystray.Icon("vision_ai", _tray_image(), f"{APP}: running", menu)
        icon.run_detached()
        return icon
    except Exception as exc:  # pylint: disable=broad-exception-caught  # no tray: window only
        print(f"No tray icon ({exc}).")
        return None


def run_window(url: str, data_dir: Path, stop) -> None:
    """Show the dashboard in VISION AI's own window until "Stop VISION AI". Must run on the main
    thread. Raises if the window cannot be made (the caller then uses the browser window)."""
    import webview  # type: ignore[import-not-found]  # noqa: PLC0415

    webview.settings["ALLOW_DOWNLOADS"] = True  # CSV and Excel exports
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    window = webview.create_window(
        APP, url, width=1440, height=900, min_size=(1024, 640), background_color="#0b1220"
    )
    if window is None:
        raise RuntimeError("the window could not be created")
    quitting = threading.Event()
    told = threading.Event()

    def show() -> None:
        window.show()
        window.restore()

    def quit_all() -> None:
        quitting.set()
        stop()
        window.destroy()

    tray = tray_icon(show, quit_all)

    def on_closing() -> bool:
        if quitting.is_set() or tray is None:
            quitting.set()
            stop()
            return True  # no tray to reopen it from: closing ends VISION AI
        window.hide()  # the cameras keep recording
        if not told.is_set():
            told.set()
            with contextlib.suppress(Exception):
                tray.notify("Still recording. Open the dashboard from this icon.", APP)
        return False

    window.events.closing += on_closing
    listener = listen_for_show(data_dir, show)
    try:
        webview.start(
            gui="edgechromium",
            private_mode=False,  # keep the sign-in between starts
            storage_path=str(data_dir / "window"),
            icon=window_icon(data_dir),
        )
    finally:
        listener.close()
        with contextlib.suppress(OSError):
            (data_dir / "window.port").unlink()
        if tray is not None:
            with contextlib.suppress(Exception):
                tray.stop()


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
        if not args.no_browser and (args.browser or not ask_to_show(args.data_dir)):
            open_it()
        return 0

    args.data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.models_dir or default_models_dir()
    log = open(args.data_dir / "vision_ai.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115  # pylint: disable=consider-using-with
    sys.stdout = sys.stderr = log  # pythonw has no console
    from vision_ai import __main__ as cli  # noqa: PLC0415
    from vision_ai import __version__  # noqa: PLC0415

    print(
        f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting {APP} {__version__};"
        f" models: {models_dir}"
    )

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
        if another_copy_starting(args.data_dir):
            # Started twice while the first copy was still loading: show that one, no error.
            print("Another copy is starting; showing its window instead.")
            if args.no_browser or show_running_copy(
                args.data_dir, args.port, open_it, args.browser
            ):
                return 0
        message(
            f"{APP} could not start (code {result.get('code', '?')}).\n\n"
            f"Details are in:\n{args.data_dir / 'vision_ai.log'}\n\n"
            f"If another program uses port {args.port}, close it and try again."
        )
        return 1

    def stop() -> None:
        for server in list(cli.RUNNING):
            server.should_exit = True

    if not args.no_browser and not args.browser and native_window_possible():
        try:
            run_window(url, args.data_dir, stop)
            server_thread.join(timeout=20)
            return result.get("code", 0)
        except Exception as exc:  # pylint: disable=broad-exception-caught  # e.g. no WebView2
            print(f"No program window ({exc}); using a browser window.")
    if not args.no_browser:
        open_it()
    run_tray(open_it, stop)
    stop()
    server_thread.join(timeout=20)
    with contextlib.suppress(Exception):
        log.flush()
    return result.get("code", 0)


if __name__ == "__main__":
    sys.exit(main())
