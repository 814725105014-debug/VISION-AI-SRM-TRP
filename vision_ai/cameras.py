"""Camera source policy: which addresses may be opened, and how they are shown.

Only administrators can register cameras, and only these sources are accepted:

- a USB camera index 0-9;
- rtsp/rtsps/http/https on a private-network or loopback IP address, or on a hostname the
  administrator has explicitly allowed (Settings -> security.allowed_camera_hosts);
- a video file inside the data directory's `videos/` folder (for repeatable tests);
- `demo`.

Passwords can be kept out of the database with `{env:NAME}` placeholders, e.g.
`rtsp://admin:{env:GATE_CAM_PASSWORD}@192.168.1.20:554/stream1`, expanded only when the camera is
opened. Credentials are never returned to the browser or written to logs: use `redact()`.
"""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from vision_ai.source import DEMO, normalize_source

_ENV = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]{0,63})\}")
_SCHEMES = {"rtsp", "rtsps", "http", "https"}


class CameraSourceError(ValueError):
    pass


def redact(source: str | int) -> str:
    """Address safe to display: user:password@ is removed and query strings are dropped."""
    if isinstance(source, int):
        return f"USB camera {source}"
    text = str(source).strip()
    if text == DEMO:
        return "Demo image"
    if text.isdigit():
        return f"USB camera {text}"
    if "://" in text:
        parts = urlsplit(text)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"
    return f"Video file {Path(text).name}"


def expand_env(source: str) -> str:
    def repl(m: re.Match) -> str:
        value = os.environ.get(m.group(1))
        if value is None:
            raise CameraSourceError(f"environment variable {m.group(1)} is not set")
        return value

    return _ENV.sub(repl, source)


def _host_allowed(host: str, allowed_hosts: list[str]) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host.lower() in allowed_hosts
    return (
        (ip.is_private or ip.is_loopback or ip.is_link_local)
        and not ip.is_multicast
        and not ip.is_unspecified
    )


def _check_url(url: str, allowed_hosts: list[str]) -> None:
    parts = urlsplit(url)
    if parts.scheme.lower() not in _SCHEMES:
        raise CameraSourceError(
            f"Scheme '{parts.scheme}' is not allowed. Use rtsp, rtsps, http or https."
        )
    try:
        _ = parts.port  # "http://192.168.1.7:8080:8080" (a pasted address plus the port)
    except ValueError as exc:
        raise CameraSourceError(
            "The port is not valid. Type only the IP address, e.g. 192.168.1.7."
        ) from exc
    host = parts.hostname or ""
    if not host:
        raise CameraSourceError("The address has no host.")
    if not _host_allowed(host, allowed_hosts):
        raise CameraSourceError(
            f"Host '{host}' is not allowed. Use a private-network IP address, "
            "or ask an administrator "
            "to add the hostname to the allowed camera hosts."
        )


def validate_source(source: str, *, data_dir: Path, allowed_hosts: list[str]) -> str:
    """Check a camera address against the policy above. Returns it normalised for OpenCV
    (placeholders are kept unexpanded). Raises CameraSourceError with a readable message."""
    text = source.strip()
    if not text:
        raise CameraSourceError("Enter a camera address.")
    if any(ord(c) < 32 for c in text):
        raise CameraSourceError("The address contains control characters.")
    if text == DEMO:
        return DEMO
    if text.isdigit():
        if int(text) > 9:
            raise CameraSourceError("USB camera index must be 0-9.")
        return text
    probe = _ENV.sub("x", text)  # validate structure without needing the secret
    normalised = normalize_source(probe)
    if isinstance(normalised, int):
        return text
    if "://" in normalised:
        _check_url(normalised, allowed_hosts)
        # keep the user's placeholders; only shortcut expansion ("192.168.1.7" -> http://…/video)
        return str(normalize_source(text))
    videos = os.path.realpath(data_dir / "videos")
    # Normalise first, then require the result to stay inside the videos folder (also for absolute
    # paths, and after following links), so a camera can never read any other file on the PC.
    candidate = os.path.realpath(os.path.normpath(os.path.join(videos, text)))
    if not os.path.normcase(candidate).startswith(os.path.normcase(videos) + os.sep):
        raise CameraSourceError(f"Video files must be inside {videos}.")
    if not os.path.isfile(candidate):
        raise CameraSourceError(f"Video file not found: {os.path.basename(candidate)}")
    return candidate


def open_address(source: str) -> str | int:
    """What OpenCV should open: placeholders expanded, shortcuts normalised."""
    if source == DEMO:
        return DEMO
    return normalize_source(expand_env(source))
