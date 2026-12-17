#!/usr/bin/env python3
"""VISION AI SRM TRP — Phase 2 gate device uploader (stdlib only, Python 3.9+).

A small client library + CLI that a campus gate PC's sync agent uses to:
  1. activate itself with a one-time activation code (gets key_id + secret, stored locally)
  2. upload evidence (full-frame / vehicle-crop / plate-crop / event-video) and continuous
     recordings directly to the private R2 bucket via short-lived presigned URLs
  3. verify SHA-256 integrity, retry transient failures, and resume multipart uploads
  4. fetch short-lived download URLs for the dashboard / review UI

It NEVER sees R2 credentials or the Supabase service key: all trust flows through the
Worker (vision-ai-api), and file bytes go straight from this machine to R2.

Credentials file (default: ~/.vision_ai/device.json):
    {"api_url": "...", "device_id": "...", "key_id": "vk_...", "secret": "..."}

The credentials file and its parent directory are locked down on every platform:
  * Linux / macOS (POSIX): directory 0700, file 0600 (no group/other access).
  * Windows: NTFS ACLs are replaced (inheritance disabled, broad principals removed) so only the
    current user, SYSTEM and Administrators can read the file; the parent directory is locked to
    the current user, SYSTEM, Administrators and LOCAL SYSTEM (see `secure_credentials_file`).
  `chmod(0600)` is not a security control on Windows, so the result is verified after saving.

Request signing (must match cloud/worker/vision-ai-api/src/deviceauth.js):
    key        = sha256_hex(secret)                      <-- the DB stores this as key_hash
    message    = f"{ts}\\n{nonce}\\n{METHOD}\\n{path}\\n{sha256_hex(body)}"
    signature  = hex(hmac_sha256(key, message))
    headers    = x-device-key, x-device-timestamp, x-device-nonce, x-device-signature

Tested against the Worker with an in-memory mock (cloud/tools/dev_worker_server.mjs).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

DEFAULT_API_URL = "https://vision-ai-api.<your-subdomain>.workers.dev"
DEFAULT_CREDS = Path.home() / ".vision_ai" / "device.json"
PART_SIZE_DEFAULT = 8 * 1024 * 1024
USER_AGENT = "vision-ai-gate-client/0.1.0"

IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
VIDEO_TYPES = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov"}
KIND_EXT = {
    "full-frame": IMAGE_TYPES,
    "vehicle-crop": IMAGE_TYPES,
    "plate-crop": IMAGE_TYPES,
    "event-video": VIDEO_TYPES,
    "continuous-recording": VIDEO_TYPES,
}


# ---- errors ------------------------------------------------------------------------------------
class UploadError(Exception):
    """Non-retryable upload/API error."""

    def __init__(self, status: int, code: str, message: str, body: Any = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.body = body


class RetryableError(Exception):
    """Transient error (5xx, network, 429) — safe to retry."""


class AlreadyActivated(Exception):
    pass


class CredentialProtectionError(OSError):
    """The device credentials could not be stored or loaded with secure permissions/ACLs."""


# ---- low-level HTTP ----------------------------------------------------------------------------
def _http(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    backoff: float = 0.5,
    opener: Optional[Callable[..., Any]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    """HTTP request with retries on 429/5xx/network errors. Returns (status, headers, body)."""
    headers = dict(headers or {})
    headers.setdefault("user-agent", USER_AGENT)
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            if opener is not None:
                resp = opener(req, timeout=timeout)  # test hook
                status = getattr(resp, "status", getattr(resp, "code", 200))
                rh = {k.lower(): v for k, v in dict(resp.headers).items()}
                data = resp.read()
                return status, rh, data
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec - HTTPS only
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as e:
            status = e.code
            data = e.read()
            rh = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
            if status == 429 or 500 <= status < 600:
                last_exc = RetryableError(f"HTTP {status} for {method} {url}: {data[:200]!r}")
            else:
                return status, rh, data
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_exc = RetryableError(f"{type(e).__name__} for {method} {url}: {e}")
        if attempt < max_retries:
            time.sleep(backoff * (2**attempt))
    assert last_exc is not None
    raise last_exc


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            size += len(b)
    return h.hexdigest(), size


def guess_content_type(path: Path, kind: str) -> str:
    allowed = KIND_EXT.get(kind, {})
    ext = path.suffix.lower()
    for ctype, e in allowed.items():
        if e == ext:
            return ctype
    # no useful extension: pick the kind's canonical default
    return "image/jpeg" if kind in ("full-frame", "vehicle-crop", "plate-crop") else "video/mp4"


# ---- credential file protection (POSIX permissions + Windows NTFS ACLs) -------------------------
# Well-known Windows SIDs allowed on the credentials file (language independent).
_SID_SYSTEM = "S-1-5-18"
_SID_ADMINISTRATORS = "S-1-5-32-544"
# SDDL aliases for the same two accounts (a DACL may render them either way).
_SAFE_ALIASES = {"SY", "BA"}


def _is_windows() -> bool:
    return os.name == "nt"


def _is_link_like(path: Path) -> bool:
    """True for symlinks and NTFS junctions (never follow them for credentials)."""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)  # Python 3.12+
        return bool(is_junction and is_junction())
    except OSError:
        return True


def _current_windows_user() -> str:
    """Return the current Windows user as DOMAIN\\user (the format icacls expects)."""
    if not _is_windows():
        raise CredentialProtectionError("current Windows user requested on a non-Windows platform")
    user = ""
    try:
        import ctypes  # Windows-only; stdlib
        import ctypes.wintypes as wt

        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        size = wt.DWORD(0)
        advapi32.GetUserNameW.argtypes = [wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
        advapi32.GetUserNameW.restype = wt.BOOL
        advapi32.GetUserNameW(None, ctypes.byref(size))
        if size.value:
            buf = ctypes.create_unicode_buffer(size.value + 1)
            if advapi32.GetUserNameW(buf, ctypes.byref(size)):
                user = buf.value
    except Exception:  # pragma: no cover - exercised on Windows only
        user = ""
    if not user:
        user = os.environ.get("USERNAME") or os.environ.get("USER", "")
    if not user:
        raise CredentialProtectionError("cannot determine the current Windows user; refusing to store credentials")
    if any(c in user for c in ("\\", "/", "\r", "\n")):
        raise CredentialProtectionError(f"unexpected Windows user name format: {user!r}")
    domain = os.environ.get("USERDOMAIN", "")
    if any(c in domain for c in ("\\", "/", "\r", "\n")):
        domain = ""
    return f"{domain}\\{user}" if domain else user


def _current_windows_sid() -> str:
    """Return the current user's SID (S-1-5-21-...) for locale-independent ACL verification."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        TOKEN_QUERY = 0x0008
        TokenUser = 1
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        advapi32.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
        advapi32.OpenProcessToken.restype = wt.BOOL
        advapi32.GetTokenInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
        advapi32.GetTokenInformation.restype = wt.BOOL
        advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wt.LPWSTR)]
        advapi32.ConvertSidToStringSidW.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        h_token = wt.HANDLE()
        if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(h_token)):
            raise OSError("OpenProcessToken failed")
        try:
            size = wt.DWORD(0)
            advapi32.GetTokenInformation(h_token, TokenUser, None, 0, ctypes.byref(size))
            if not size.value:
                raise OSError("GetTokenInformation returned no size")
            buf = ctypes.create_string_buffer(size.value)
            if not advapi32.GetTokenInformation(h_token, TokenUser, buf, size, ctypes.byref(size)):
                raise OSError("GetTokenInformation failed")
            # TOKEN_USER starts with SID_AND_ATTRIBUTES { PSID Sid; DWORD Attributes; }
            sid_pointer = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
            str_sid = wt.LPWSTR()
            if not advapi32.ConvertSidToStringSidW(ctypes.c_void_p(sid_pointer), ctypes.byref(str_sid)):
                raise OSError("ConvertSidToStringSidW failed")
            try:
                return str_sid.value or ""
            finally:
                kernel32.LocalFree(str_sid)
        finally:
            kernel32.CloseHandle(h_token)
    except Exception:  # pragma: no cover - fallback path exercised on Windows only
        pass
    # Fallback: `whoami /user /fo csv /nh` -> "DOMAIN\\user","S-1-5-21-..."
    try:
        proc = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True)
        if proc.returncode == 0:
            for line in (proc.stdout or "").splitlines():
                for part in line.split(","):
                    part = part.strip().strip('"')
                    if part.upper().startswith("S-1-"):
                        return part
    except OSError:
        pass
    raise CredentialProtectionError("cannot determine the current Windows user SID for ACL verification")


@dataclass(frozen=True)
class _Ace:
    ace_type: str
    flags: str
    rights: str
    sid: str


def _parse_sddl_dacl(sddl: str) -> List[_Ace]:
    """Parse the ACEs of a DACL SDDL string such as ``D:PAI(A;;FA;;;S-1-5-18)(A;ID;...;;;...)``."""
    if not sddl.startswith("D:"):
        raise CredentialProtectionError(f"unexpected security descriptor (no DACL): {sddl[:60]!r}")
    aces: List[_Ace] = []
    for chunk in re.findall(r"\(([^()]*)\)", sddl):
        parts = chunk.split(";")
        if len(parts) != 6:
            # callback / resource-attribute ACEs never belong on a credentials file
            aces.append(_Ace(ace_type="?", flags="?", rights="?", sid=chunk))
            continue
        aces.append(_Ace(parts[0], parts[1], parts[2], parts[5]))
    return aces


def _windows_acl_violations(sddl: str, current_user_sid: str) -> List[str]:
    """Return human-readable problems with a credentials DACL (empty list = safe)."""
    allowed = {_SID_SYSTEM.upper(), _SID_ADMINISTRATORS.upper(), current_user_sid.upper()} | _SAFE_ALIASES
    try:
        aces = _parse_sddl_dacl(sddl)
    except CredentialProtectionError as e:
        return [str(e)]
    problems: List[str] = []
    if not aces:
        problems.append("DACL grants access to nobody in particular (empty DACL)")
    for ace in aces:
        sid = ace.sid.upper()
        if ace.ace_type not in ("A", "D"):
            problems.append(f"unexpected ACE type {ace.ace_type!r} for {ace.sid}")
        if "ID" in ace.flags.upper():
            problems.append(f"inherited ACE present for {ace.sid} (inheritance must be disabled)")
        if sid not in allowed:
            problems.append(
                f"principal {ace.sid} has access (only the current user, SYSTEM and Administrators may)"
            )
    return problems


def _read_windows_dacl_sddl(path: Path) -> str:
    """Read the DACL of *path* as an SDDL string (SID based, independent of Windows language)."""
    import ctypes
    import ctypes.wintypes as wt

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    SE_FILE_OBJECT = 1
    DACL_SECURITY_INFORMATION = 0x00000004
    SDDL_REVISION_1 = 1
    get_named = advapi32.GetNamedSecurityInfoW
    get_named.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    get_named.restype = wt.DWORD
    convert = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    convert.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.POINTER(wt.LPWSTR), ctypes.c_void_p]
    convert.restype = wt.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    p_sd = ctypes.c_void_p()
    p_dacl = ctypes.c_void_p()
    err = get_named(str(path), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, None, None,
                    ctypes.byref(p_dacl), None, ctypes.byref(p_sd))
    if err != 0:
        raise CredentialProtectionError(f"GetNamedSecurityInfoW failed for {path} (Windows error {err})")
    try:
        sddl = wt.LPWSTR()
        if not convert(p_sd, SDDL_REVISION_1, DACL_SECURITY_INFORMATION, ctypes.byref(sddl), None):
            raise CredentialProtectionError(
                f"ConvertSecurityDescriptorToStringSecurityDescriptorW failed for {path} "
                f"(Windows error {ctypes.get_last_error()})"
            )
        try:
            return sddl.value or ""
        finally:
            kernel32.LocalFree(sddl)
    finally:
        if p_sd:
            kernel32.LocalFree(p_sd)


def _verify_windows_acl(path: Path) -> None:
    """Raise CredentialProtectionError unless *path* is accessible only to the allowed principals."""
    sddl = _read_windows_dacl_sddl(path)
    problems = _windows_acl_violations(sddl, _current_windows_sid())
    if problems:
        raise CredentialProtectionError(f"insecure NTFS ACL on {path}: " + "; ".join(problems))


def _icacls(*args: str) -> "subprocess.CompletedProcess[str]":
    exe = os.environ.get("VISION_AI_ICACLS", "icacls")
    return subprocess.run([exe, *args], capture_output=True, text=True)


def _lock_windows_acl(path: Path) -> None:
    """Apply a minimal NTFS ACL to *path* and verify it.

    Only SYSTEM (S-1-5-18), Administrators (S-1-5-32-544) and the current user keep access;
    inheritance is disabled and any other principal is explicitly removed. Grants use SIDs for
    the well-known accounts so the result does not depend on the Windows display language.
    """
    target = str(path)
    user = _current_windows_user()
    # Directories get (OI)(CI) so files created inside inherit the same three principals;
    # files get simple full-control ACEs.
    rights = "(OI)(CI)(F)" if path.is_dir() else "(F)"
    proc = _icacls(target, "/inheritance:r")
    if proc.returncode != 0:
        out = ((proc.stdout or "") + (proc.stderr or "")).strip().replace("\n", " ")
        raise CredentialProtectionError(f"icacls /inheritance:r failed for {target}: {out[:300]}")
    proc = _icacls(
        target,
        "/grant:r",
        f"{user}:{rights}",
        f"*{_SID_SYSTEM}:{rights}",
        f"*{_SID_ADMINISTRATORS}:{rights}",
    )
    if proc.returncode != 0:
        out = ((proc.stdout or "") + (proc.stderr or "")).strip().replace("\n", " ")
        raise CredentialProtectionError(f"icacls /grant:r failed for {target}: {out[:300]}")
    # Verify; strip any leftover foreign principal by SID and re-check once.
    sddl = _read_windows_dacl_sddl(path)
    problems = _windows_acl_violations(sddl, _current_windows_sid())
    if problems:
        for ace in _parse_sddl_dacl(sddl):
            if "ID" in ace.flags.upper():
                _icacls(target, "/inheritance:r")
            elif ace.sid.upper() not in (
                {_SID_SYSTEM.upper(), _SID_ADMINISTRATORS.upper(), _current_windows_sid().upper()}
                | _SAFE_ALIASES
            ):
                _icacls(target, "/remove", f"*{ace.sid}")
        _verify_windows_acl(path)


def secure_credentials_file(path: Path) -> None:
    """Enforce owner-only protection on an EXISTING credentials file (POSIX or Windows)."""
    path = Path(path)
    if not path.exists():
        raise CredentialProtectionError(f"credentials file does not exist: {path}")
    if _is_link_like(path) or path.is_dir():
        raise CredentialProtectionError(f"refusing to protect a symlink, junction or directory: {path}")
    if _is_windows():
        _lock_windows_acl(path)
        return
    try:
        os.chmod(path, 0o600)
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError as e:
        raise CredentialProtectionError(f"cannot restrict credentials file {path}: {e}") from e
    if mode & 0o077:
        raise CredentialProtectionError(f"credentials file {path} allows group/other access (mode {mode:o})")


def secure_credentials_dir(directory: Path) -> None:
    """Enforce owner-only protection on the credentials directory."""
    directory = Path(directory)
    if _is_windows():
        _lock_windows_acl(directory)
        return
    try:
        os.chmod(directory, 0o700)
        mode = stat.S_IMODE(os.stat(directory).st_mode)
    except OSError as e:
        raise CredentialProtectionError(f"cannot restrict credentials directory {directory}: {e}") from e
    if mode & 0o077:
        raise CredentialProtectionError(
            f"credentials directory {directory} allows group/other access (mode {mode:o})"
        )


def credentials_are_protected(path: Path) -> bool:
    """True when the credentials file is owner-only protected on this platform."""
    path = Path(path)
    if not path.exists() or _is_link_like(path) or path.is_dir():
        return False
    if _is_windows():
        try:
            _verify_windows_acl(path)
            return True
        except (CredentialProtectionError, OSError):
            return False
    try:
        return stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0
    except OSError:
        return False


# ---- device credentials + signing --------------------------------------------------------------
def derive_signing_key(secret: str) -> str:
    """The Worker HMACs with the stored key_hash = sha256(secret). The client must do the same."""
    return sha256_hex(secret.encode("utf-8"))


def device_message(timestamp: int, nonce: str, method: str, path: str, body_sha256_hex: str) -> str:
    return "\n".join([str(timestamp), nonce, method.upper(), path, body_sha256_hex])


def sign_device_request(
    signing_key: str, timestamp: int, nonce: str, method: str, path: str, body: bytes = b""
) -> str:
    msg = device_message(timestamp, nonce, method, path, sha256_hex(body))
    return hmac.new(signing_key.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass
class DeviceCredentials:
    api_url: str
    device_id: str
    key_id: str
    secret: str

    def __repr__(self) -> str:
        # Never let the device secret reach logs, tracebacks or error reports.
        return (
            f"DeviceCredentials(api_url={self.api_url!r}, device_id={self.device_id!r}, "
            f"key_id={self.key_id!r}, secret='***')"
        )

    __str__ = __repr__

    @property
    def signing_key(self) -> str:
        return derive_signing_key(self.secret)

    def save(self, path: Path = DEFAULT_CREDS) -> None:
        """Atomically write the credentials with owner-only protection (POSIX mode / NTFS ACL)."""
        path = Path(path)
        directory = path.parent
        if _is_windows():
            directory.mkdir(parents=True, exist_ok=True)
            secure_credentials_dir(directory)
        else:
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            secure_credentials_dir(directory)
        tmp = path.with_suffix(".tmp")
        payload = json.dumps(
            {
                "api_url": self.api_url,
                "device_id": self.device_id,
                "key_id": self.key_id,
                "secret": self.secret,
            },
            indent=2,
        )
        if _is_windows():
            tmp.write_text(payload, encoding="utf-8")
            secure_credentials_file(tmp)
            os.replace(tmp, path)  # same-dir rename keeps the ACLs of the secure temp file
            secure_credentials_file(path)
        else:
            # O_CREAT with mode 0600: the file is never group/other readable, even briefly.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
            os.chmod(path, 0o600)

    @classmethod
    def load(cls, path: Path = DEFAULT_CREDS) -> "DeviceCredentials":
        path = Path(path)
        if _is_link_like(path) or path.is_dir():
            raise CredentialProtectionError(
                f"refusing to load credentials from a symlink, junction or directory: {path}"
            )
        # Check protection BEFORE reading the secret into memory.
        if _is_windows():
            _verify_windows_acl(path)
        else:
            try:
                mode = stat.S_IMODE(os.stat(path).st_mode)
            except OSError as e:
                raise CredentialProtectionError(f"cannot stat credentials file {path}: {e}") from e
            if mode & 0o077:
                raise CredentialProtectionError(
                    f"credentials file {path} is accessible to group/other (mode {mode:o}); "
                    "run `gate_uploader.py protect --creds ...` or re-activate the device"
                )
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            api_url=data["api_url"].rstrip("/"),
            device_id=data["device_id"],
            key_id=data["key_id"],
            secret=data["secret"],
        )

    @classmethod
    def is_protected(cls, path: Path = DEFAULT_CREDS) -> bool:
        """True when the stored credentials file is protected on this platform."""
        return credentials_are_protected(Path(path))


# ---- the client --------------------------------------------------------------------------------
@dataclass
class UploadResult:
    media_id: str
    status: str
    storage_key: str
    bucket: str
    bytes_uploaded: int
    sha256_uploaded: str
    verified: bool
    content_verified: bool = False
    mode: str = "single"
    attempts: int = 1
    already_ready: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)


class GateClient:
    """Talks to the vision-ai-api Worker as a registered gate device."""

    def __init__(self, creds: DeviceCredentials, timeout: float = 120.0, max_retries: int = 3, opener=None):
        self.creds = creds
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = opener

    # -- signing + signed calls ---------------------------------------------------------------
    def _device_headers(self, method: str, path: str, body: bytes) -> Dict[str, str]:
        ts = int(time.time())
        nonce = secrets.token_urlsafe(18)  # [A-Za-z0-9_-]{24}
        sig = sign_device_request(self.creds.signing_key, ts, nonce, method, path, body)
        h = {
            "x-device-key": self.creds.key_id,
            "x-device-timestamp": str(ts),
            "x-device-nonce": nonce,
            "x-device-signature": sig,
        }
        if body:
            h["content-type"] = "application/json"
        return h

    def _call(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        signed: bool = True,
        bearer: Optional[str] = None,
    ) -> Tuple[int, Any]:
        """Call the Worker. Returns (status, parsed_json). Never retries non-idempotent calls
        with a fresh nonce more than max_retries times (the Worker rejects replayed nonces)."""
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        if payload is not None:
            payload_bytes: Optional[bytes] = body
        else:
            payload_bytes = None
        base_headers: Dict[str, str] = {}
        if bearer:
            base_headers["authorization"] = f"Bearer {bearer}"
        if payload is not None:
            base_headers["content-type"] = "application/json"
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            headers = dict(base_headers)
            if signed:
                # Re-sign on every attempt: the Worker rejects a reused nonce.
                headers.update(self._device_headers(method, path, body))
            try:
                status, _rh, data = _http(
                    method,
                    self.creds.api_url + path,
                    headers=headers,
                    body=payload_bytes,
                    timeout=self.timeout,
                    max_retries=0,  # retries happen here so they get a fresh signature
                    opener=self._opener,
                )
                break
            except RetryableError as e:
                last_exc = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
        else:
            assert last_exc is not None
            raise last_exc
        try:
            parsed = json.loads(data) if data else None
        except json.JSONDecodeError:
            parsed = data.decode("utf-8", "replace")
        return status, parsed

    # -- activation ---------------------------------------------------------------------------
    @classmethod
    def activate(
        cls,
        api_url: str,
        device_id: str,
        activation_code: str,
        creds_path: Path = DEFAULT_CREDS,
        platform: str = "",
        agent_version: str = USER_AGENT,
        max_retries: int = 3,
        opener=None,
    ) -> "GateClient":
        api_url = api_url.rstrip("/")
        status, _rh, data = _http(
            "POST",
            api_url + "/v1/devices/activate",
            headers={"content-type": "application/json"},
            body=json.dumps(
                {"device_id": device_id, "activation_code": activation_code, "platform": platform, "agent_version": agent_version}
            ).encode(),
            max_retries=max_retries,
            opener=opener,
        )
        parsed = json.loads(data) if data else {}
        if status == 409:
            raise AlreadyActivated("device is already activated; use the saved credentials file")
        if status != 200:
            err = (parsed.get("error") or {}) if isinstance(parsed, dict) else {}
            raise UploadError(status, err.get("code", "activation_failed"), err.get("message", "activation failed"), parsed)
        creds = DeviceCredentials(
            api_url=api_url,
            device_id=parsed.get("device_id", device_id),
            key_id=parsed["key_id"],
            secret=parsed["secret"],
        )
        creds.save(creds_path)
        return cls(creds, opener=opener)

    # -- gate events --------------------------------------------------------------------------
    def register_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Report one gate event (event_id, occurred_at, plate, status, ...) so its evidence can
        be uploaded. The campus and gate are taken from this device by the Worker."""
        status, parsed = self._call("POST", "/v1/events", event)
        if status != 200:
            err = (parsed.get("error") or {}) if isinstance(parsed, dict) else {}
            raise UploadError(status, err.get("code", "event_failed"), err.get("message", "event registration failed"), parsed)
        return parsed

    # -- uploads ------------------------------------------------------------------------------
    def upload_event_media(
        self,
        file_path: Path,
        event_id: str,
        kind: str,
        *,
        camera_id: Optional[str] = None,
        content_type: Optional[str] = None,
        file_name: Optional[str] = None,
        retries: Optional[int] = None,
    ) -> UploadResult:
        file_path = Path(file_path)
        content_type = content_type or guess_content_type(file_path, kind)
        return self._upload(
            file_path,
            {
                "event_id": event_id,
                "kind": kind,
                "content_type": content_type,
                "file_name": file_name or file_path.name,
                "camera_id": camera_id or self.creds.device_id,
            },
            retries=retries,
        )

    def upload_continuous_recording(
        self,
        file_path: Path,
        recording_date: str,
        *,
        camera_id: str,
        content_type: Optional[str] = None,
        file_name: Optional[str] = None,
        demo: bool = False,
        retries: Optional[int] = None,
    ) -> UploadResult:
        file_path = Path(file_path)
        content_type = content_type or guess_content_type(file_path, "continuous-recording")
        return self._upload(
            file_path,
            {
                "kind": "continuous-recording",
                "recording_date": recording_date,
                "camera_id": camera_id,
                "content_type": content_type,
                "file_name": file_name or file_path.name,
                "demo": bool(demo),
            },
            retries=retries,
        )

    def _upload(self, file_path: Path, payload: Dict[str, Any], retries: Optional[int] = None) -> UploadResult:
        sha, size = sha256_file(file_path)
        payload = {**payload, "bytes": size, "sha256": sha}
        retries = self.max_retries if retries is None else retries
        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                return self._upload_once(file_path, payload, sha, size)
            except RetryableError as e:
                last_err = e
                if attempt < retries:
                    time.sleep(0.5 * (2**attempt))
            except UploadError as e:
                # 409 already_ready is a success in disguise — confirm and return the media.
                if e.code == "already_ready" and isinstance(e.body, dict):
                    return self._already_ready_result(e.body, sha, size)
                raise
        assert last_err is not None
        raise last_err

    @staticmethod
    def _already_ready_result(body: Dict[str, Any], sha: str, size: int) -> UploadResult:
        """Build a result from an idempotent `already_ready` response (200 or 409 body)."""
        media = body.get("media") or {}
        return UploadResult(
            media_id=str(media.get("id", "")),
            status=str(media.get("status", "ready")),
            storage_key=str(media.get("storage_key", "")),
            bucket=str(media.get("bucket", "vision-ai-evidence")),
            bytes_uploaded=int(media.get("bytes_uploaded") or media.get("bytes_expected") or size),
            sha256_uploaded=str(media.get("sha256_uploaded") or sha),
            verified=True,
            already_ready=True,
            raw=body,
        )

    def _upload_once(self, file_path: Path, payload: Dict[str, Any], sha: str, size: int) -> UploadResult:
        status, body = self._call("POST", "/v1/uploads", payload)
        if status == 409 and isinstance(body, dict) and body.get("already_ready"):
            return self._already_ready_result(body, sha, size)
        if isinstance(body, dict) and body.get("already_ready"):
            return self._already_ready_result(body, sha, size)
        if status not in (200, 201) or not isinstance(body, dict):
            err = (body or {}).get("error") if isinstance(body, dict) else {}
            err = err or {}
            raise UploadError(status, err.get("code", "upload_init_failed"), err.get("message", str(body)[:200]), body)
        media = body["media"]
        media_id = media["id"]
        plan = body["upload"]

        if plan["mode"] == "single":
            put = plan["upload"]
            self._put_bytes(put["url"], put.get("headers") or {}, file_path)
        else:
            self._upload_multipart(file_path, size, media_id, plan)

        return self._complete(media_id, plan, sha, size, media, retries_left=2)

    def _put_bytes(self, url: str, headers: Dict[str, str], file_path: Path) -> str:
        data = file_path.read_bytes()
        status, rh, rbody = _http("PUT", url, headers=headers, body=data, timeout=self.timeout, max_retries=self.max_retries, opener=self._opener)
        if status not in (200, 204):
            raise RetryableError(f"R2 PUT failed ({status}): {rbody[:200]!r}")
        return rh.get("etag", "")

    def _upload_multipart(self, file_path: Path, size: int, media_id: str, plan: Dict[str, Any]) -> None:
        part_size = int(plan.get("part_size") or PART_SIZE_DEFAULT)
        parts_count = int(plan.get("parts_count") or ((size + part_size - 1) // part_size))
        part_urls: Dict[int, Dict[str, Any]] = {int(p["part_number"]): p for p in plan.get("part_urls", [])}

        def ensure_urls(numbers: List[int]) -> None:
            missing = [n for n in numbers if n not in part_urls]
            if not missing:
                return
            status, body = self._call("POST", f"/v1/uploads/{media_id}/parts", {"part_numbers": missing})
            if status != 200 or not isinstance(body, dict):
                err = (body or {}).get("error") if isinstance(body, dict) else {}
                err = err or {}
                raise UploadError(status, err.get("code", "parts_failed"), err.get("message", "could not get part URLs"), body)
            for p in body.get("part_urls", []):
                part_urls[int(p["part_number"])] = p

        results: Dict[int, str] = {}
        with open(file_path, "rb") as f:
            offset = 0
            for n in range(1, parts_count + 1):
                ensure_urls([n])
                chunk = f.read(part_size)
                if not chunk:
                    break
                p = part_urls[n]
                etag = ""
                for attempt in range(self.max_retries + 1):
                    try:
                        st, rh, rb = _http("PUT", p["url"], headers=p.get("headers") or {}, body=chunk, timeout=self.timeout, max_retries=0, opener=self._opener)
                        if st in (200, 204):
                            etag = rh.get("etag", "")
                            break
                        raise RetryableError(f"part {n} PUT failed ({st}): {rb[:120]!r}")
                    except RetryableError:
                        if attempt == self.max_retries:
                            raise
                        time.sleep(0.5 * (2**attempt))
                results[n] = etag.strip('"')
                offset += len(chunk)
        plan["_parts"] = [{"part_number": n, "etag": e} for n, e in sorted(results.items())]

    def _complete(self, media_id: str, plan: Dict[str, Any], sha: str, size: int, media: Dict[str, Any], retries_left: int = 2) -> UploadResult:
        payload: Dict[str, Any] = {}
        if plan.get("mode") == "multipart":
            payload["parts"] = plan.get("_parts", [])
        status, body = self._call("POST", f"/v1/uploads/{media_id}/complete", payload)
        if status == 200 and isinstance(body, dict) and body.get("verified"):
            m = body.get("media") or {}
            return UploadResult(
                media_id=media_id,
                status=str(m.get("status", "ready")),
                storage_key=str(m.get("storage_key", "")),
                bucket=str(m.get("bucket", "vision-ai-evidence")),
                bytes_uploaded=int(m.get("bytes_uploaded") or size),
                sha256_uploaded=str(m.get("sha256_uploaded") or sha),
                verified=True,
                content_verified=bool(body.get("content_verified")),
                mode=plan.get("mode", "single"),
                raw=body,
            )
        err = (body or {}).get("error") if isinstance(body, dict) else {}
        err = err or {}
        code = err.get("code", "complete_failed")
        raise UploadError(status, code, err.get("message", "upload verification failed"), body)

    # -- downloads / metadata -----------------------------------------------------------------
    def media_for_event(self, event_id: str) -> Dict[str, Any]:
        status, body = self._call("GET", f"/v1/media/{event_id}")
        if status != 200:
            err = (body or {}).get("error") if isinstance(body, dict) else {}
            err = err or {}
            raise UploadError(status, err.get("code", "list_failed"), err.get("message", "could not list media"), body)
        return body

    def download_url(self, event_id: str, kind: str) -> Dict[str, Any]:
        # No request body: the Worker verifies the device signature against empty bytes here.
        status, body = self._call("POST", f"/v1/media/{event_id}/{kind}/download-url", None)
        if status != 200:
            err = (body or {}).get("error") if isinstance(body, dict) else {}
            err = err or {}
            raise UploadError(status, err.get("code", "download_failed"), err.get("message", "could not get download url"), body)
        return body

    def download_to(self, event_id: str, kind: str, dest: Path) -> Path:
        info = self.download_url(event_id, kind)
        url = info["download"]["url"]
        status, _rh, data = _http("GET", url, timeout=self.timeout, max_retries=self.max_retries, opener=self._opener)
        if status != 200:
            raise UploadError(status, "download_failed", f"R2 GET failed ({status})")
        expected = info.get("sha256")
        if expected and sha256_hex(data) != expected:
            raise UploadError(500, "integrity", "downloaded file does not match the recorded sha256")
        dest.write_bytes(data)
        return dest


def list_media_for_user(api_url: str, jwt: str, event_id: str, opener=None) -> Dict[str, Any]:
    """Dashboard/user helper: list verified media for an event using a Supabase Auth JWT."""
    status, _rh, data = _http(
        "GET",
        api_url.rstrip("/") + f"/v1/events/{event_id}/media",
        headers={"authorization": f"Bearer {jwt}"},
        opener=opener,
    )
    parsed = json.loads(data) if data else {}
    if status != 200:
        err = parsed.get("error", {}) if isinstance(parsed, dict) else {}
        raise UploadError(status, err.get("code", "list_failed"), err.get("message", "could not list media"), parsed)
    return parsed


# ---- CLI ---------------------------------------------------------------------------------------
def _cmd_activate(args: argparse.Namespace) -> int:
    client = GateClient.activate(
        api_url=args.api_url,
        device_id=args.device_id,
        activation_code=args.code,
        creds_path=Path(args.creds),
        platform=args.platform,
    )
    print(f"activated device {client.creds.device_id} (key_id {client.creds.key_id}); credentials saved to {args.creds}")
    return 0


def _cmd_upload(args: argparse.Namespace) -> int:
    creds = DeviceCredentials.load(Path(args.creds))
    client = GateClient(creds)
    if args.recording_date:
        res = client.upload_continuous_recording(
            Path(args.file), args.recording_date, camera_id=args.camera_id or creds.device_id, demo=args.demo
        )
    else:
        res = client.upload_event_media(Path(args.file), args.event_id, args.kind, camera_id=args.camera_id)
    print(json.dumps({"media_id": res.media_id, "status": res.status, "verified": res.verified, "bytes": res.bytes_uploaded, "sha256": res.sha256_uploaded, "storage_key": res.storage_key}, indent=2))
    return 0


def _cmd_protect(args: argparse.Namespace) -> int:
    path = Path(args.creds)
    if not path.exists():
        raise CredentialProtectionError(f"credentials file does not exist: {path}")
    secure_credentials_dir(path.parent)
    secure_credentials_file(path)
    # Prove the protection took effect and that the file still parses, without printing secrets.
    creds = DeviceCredentials.load(path)  # load() re-verifies the ACL/permissions
    if not DeviceCredentials.is_protected(path):
        raise CredentialProtectionError(f"credentials file {path} is still not protected after fix")
    print(f"credentials for device {creds.device_id} are protected ({path})")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    creds = DeviceCredentials.load(Path(args.creds))
    client = GateClient(creds)
    info = client.download_url(args.event_id, args.kind)
    if args.out:
        client.download_to(args.event_id, args.kind, Path(args.out))
        print(f"saved {args.out}")
    else:
        print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VISION AI SRM TRP gate device uploader (Phase 2)")
    p.add_argument("--creds", default=str(DEFAULT_CREDS), help="path to device credentials JSON")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("activate", help="activate this device with a one-time code")
    a.add_argument("--api-url", required=True)
    a.add_argument("--device-id", required=True)
    a.add_argument("--code", required=True)
    a.add_argument("--platform", default="")
    a.set_defaults(func=_cmd_activate)

    u = sub.add_parser("upload", help="upload an evidence file or continuous recording")
    u.add_argument("--file", required=True)
    u.add_argument("--event-id", default="")
    u.add_argument("--kind", default="plate-crop", choices=["full-frame", "vehicle-crop", "plate-crop", "event-video"])
    u.add_argument("--camera-id", default="")
    u.add_argument("--recording-date", default="", help="YYYY-MM-DD; switches to continuous-recording mode")
    u.add_argument("--demo", action="store_true")
    u.set_defaults(func=_cmd_upload)

    d = sub.add_parser("download", help="get a short-lived download URL (or save the file)")
    d.add_argument("--event-id", required=True)
    d.add_argument("--kind", required=True, choices=["full-frame", "vehicle-crop", "plate-crop", "event-video"])
    d.add_argument("--out", default="")
    d.set_defaults(func=_cmd_download)

    pr = sub.add_parser("protect", help="apply/verify owner-only permissions or NTFS ACLs on the credentials file")
    pr.set_defaults(func=_cmd_protect)
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return args.func(args)
    except CredentialProtectionError as e:
        print(f"credentials protection error: {e}", file=sys.stderr)
        return 3
    except UploadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except RetryableError as e:
        print(f"network error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
