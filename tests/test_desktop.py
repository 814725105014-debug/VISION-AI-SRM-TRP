"""The desktop launcher opens the dashboard in its own app window, else in the browser."""

from __future__ import annotations

from pathlib import Path

import pytest

from vision_ai import desktop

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
