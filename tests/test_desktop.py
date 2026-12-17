"""The desktop launcher opens the dashboard in its own app window, else in the browser."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

from vision_ai import desktop
from vision_ai.instance import InstanceLock

URL = "http://127.0.0.1:8000"


def test_window_command_is_an_app_window_with_its_own_profile(tmp_path: Path) -> None:
    cmd = desktop.window_command("msedge.exe", URL, tmp_path / "window")
    assert cmd[0] == "msedge.exe"
    assert f"--app={URL}" in cmd  # no address bar or tabs
    assert f"--user-data-dir={tmp_path / 'window'}" in cmd  # own sign-in and taskbar entry


def test_edge_is_found_in_program_files_on_windows(tmp_path: Path, monkeypatch) -> None:
    exe = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    monkeypatch.delenv("PROGRAMFILES", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert desktop.app_browser() == str(exe)
    exe.unlink()
    assert desktop.app_browser() is None


@pytest.fixture(name="calls")
def calls_fixture(monkeypatch):
    seen: dict[str, list] = {"popen": [], "browser": []}
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **_kw: seen["popen"].append(cmd))
    monkeypatch.setattr(desktop.webbrowser, "open", seen["browser"].append)
    return seen


def test_dashboard_opens_in_a_window_when_edge_or_chrome_is_there(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(desktop, "app_browser", lambda: "msedge.exe")
    desktop.open_dashboard(URL, tmp_path)
    assert calls["popen"] and calls["popen"][0][1] == f"--app={URL}" and not calls["browser"]


def test_browser_is_used_without_edge_or_when_asked(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(desktop, "app_browser", lambda: None)
    desktop.open_dashboard(URL, tmp_path)
    monkeypatch.setattr(desktop, "app_browser", lambda: "msedge.exe")
    desktop.open_dashboard(URL, tmp_path, browser=True)
    assert calls["browser"] == [URL, URL] and not calls["popen"]


def test_a_window_that_fails_to_start_falls_back_to_the_browser(tmp_path, monkeypatch, calls):
    def fail(*_a, **_kw):
        raise OSError("blocked")

    monkeypatch.setattr(desktop, "app_browser", lambda: "msedge.exe")
    monkeypatch.setattr(desktop.subprocess, "Popen", fail)
    desktop.open_dashboard(URL, tmp_path)
    assert calls["browser"] == [URL]


# ---- VISION AI's own window -------------------------------------------------------------------
class FakeEvent:
    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, fn):
        self.handlers.append(fn)
        return self

    def fire(self):
        return [h() for h in self.handlers]


class FakeWindow:
    def __init__(self) -> None:
        self.events = types.SimpleNamespace(closing=FakeEvent())
        self.calls: list[str] = []

    def __getattr__(self, name):
        return lambda *_a: self.calls.append(name)


def fake_webview(monkeypatch, on_start):
    win = FakeWindow()
    mod = types.ModuleType("webview")
    settings = {"ALLOW_DOWNLOADS": False, "OPEN_EXTERNAL_LINKS_IN_BROWSER": False}
    mod.settings = settings  # type: ignore[attr-defined]
    made: dict = {}

    def create_window(title, url, **kw):
        made.update(title=title, url=url, **kw)
        return win

    def start(**kw):
        made["start"] = kw
        on_start(win)

    mod.create_window = create_window  # type: ignore[attr-defined]
    mod.start = start  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webview", mod)
    return settings, win, made


def test_program_window_keeps_recording_when_closed(tmp_path, monkeypatch):
    tray = types.SimpleNamespace(notify=lambda *_a: None, stop=lambda: None)
    monkeypatch.setattr(desktop, "tray_icon", lambda *_a: tray)
    stopped: list[bool] = []

    def user_closes(win):
        assert win.events.closing.fire() == [False]  # not closed: hidden
        assert "hide" in win.calls and not stopped
        assert desktop.ask_to_show(tmp_path)  # the shortcut again: the window comes back
        for _ in range(50):
            if "show" in win.calls:
                break
            time.sleep(0.02)
        assert "show" in win.calls

    settings, _, made = fake_webview(monkeypatch, user_closes)
    desktop.run_window(URL, tmp_path, lambda: stopped.append(True))
    assert made["title"] == "VISION AI" and made["url"] == URL
    assert made["start"]["gui"] == "edgechromium"
    assert made["start"]["private_mode"] is False  # stays signed in between starts
    assert made["start"]["storage_path"] == str(tmp_path / "window")
    assert settings["ALLOW_DOWNLOADS"] is True  # CSV and Excel exports
    assert not (tmp_path / "window.port").exists()  # cleaned up


def test_without_a_tray_icon_closing_the_window_stops_vision_ai(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, "tray_icon", lambda *_a: None)
    stopped: list[bool] = []
    fake_webview(monkeypatch, lambda win: win.events.closing.fire())
    desktop.run_window(URL, tmp_path, lambda: stopped.append(True))
    assert stopped == [True]


def test_no_running_window_to_bring_back(tmp_path):
    assert not desktop.ask_to_show(tmp_path)


def test_program_window_only_on_windows(monkeypatch):
    monkeypatch.setattr(desktop.sys, "platform", "linux")
    assert not desktop.native_window_possible()


def test_a_second_start_sees_the_copy_that_is_still_loading(tmp_path):
    assert not desktop.another_copy_starting(tmp_path)
    with InstanceLock(tmp_path):
        assert desktop.another_copy_starting(tmp_path)


def test_a_second_start_brings_the_first_window_forward(tmp_path, monkeypatch):
    asked = iter([False, False, True])
    monkeypatch.setattr(desktop, "ask_to_show", lambda _d: next(asked))
    monkeypatch.setattr(desktop, "is_running", lambda _p: False)
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    opened: list[bool] = []
    assert desktop.show_running_copy(tmp_path, 8000, lambda: opened.append(True), browser=False)
    assert not opened


def test_a_second_start_opens_the_dashboard_when_the_first_has_no_window(tmp_path, monkeypatch):
    clock = iter(range(0, 1000, 5))
    monkeypatch.setattr(desktop.time, "time", lambda: float(next(clock)))
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    monkeypatch.setattr(desktop, "ask_to_show", lambda _d: False)
    monkeypatch.setattr(desktop, "is_running", lambda _p: True)
    opened: list[bool] = []
    assert desktop.show_running_copy(tmp_path, 8000, lambda: opened.append(True), browser=False)
    assert opened == [True]


def test_nothing_comes_up_after_a_second_start(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, "ask_to_show", lambda _d: False)
    monkeypatch.setattr(desktop, "is_running", lambda _p: False)
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    assert not desktop.show_running_copy(tmp_path, 8000, lambda: None, browser=False, wait=0.01)
