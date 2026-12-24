"""Access controls shared by the local UI, LAN and HTTPS relay.

The relay is a transport, never proof of who the browser belongs to. No
credential for inference grants permission to update the host or issue keys.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Callable
from urllib.parse import urlsplit

from .config import BUILTIN_RELAY_ORIGINS

REMOTE_COOKIE = "cvllm_remote_session"
SESSION_MAX_AGE = 8 * 3600
IDLE_LIMIT = 30 * 60
MAX_SESSIONS = 64
ROUNDS = 600_000
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PREFIX = re.compile(r"/vllm-tunnel/[A-Za-z0-9_-]{1,100}")
DASHBOARD_CONFIG = {"channel_owner", "channel_label", "channel_epoch", "dashboard_pin", "dashboard_pin_version", "dashboard_password_hash"}
HOST_ONLY = frozenset({
    "/api/account/dashboard-pin", "/api/account/dashboard-password", "/api/account/logout",
    "/api/account/switch-site", "/api/account/bind-channel", "/api/account/unbind-channel",
    "/api/account/oauth/start", "/api/account/oauth/status", "/api/account/oauth/cancel",
    "/api/tunnel/start", "/api/tunnel/stop", "/api/tunnel/regenerate-key",
    "/api/addons/install", "/api/plugins/companion-install", "/api/system/env-action", "/api/integrations/cosmic-bot/import",
})


def hash_password(password: str) -> str:
    if not 12 <= len(password) <= 128 or len(password.strip()) < 12 or password.isdecimal():
        raise ValueError("请用 12–128 位的管理员密码，避免纯数字。")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ROUNDS)
    return f"pbkdf2-sha256${ROUNDS}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    if not stored or not password or len(password) > 128:
        return False
    try:
        algo, iterations, salt, expected = stored.split("$")
        if algo != "pbkdf2-sha256" or iterations != str(ROUNDS) or len(salt) != 32 or len(expected) != 64:
            return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), ROUNDS)
        return hmac.compare_digest(actual, bytes.fromhex(expected))
    except (TypeError, ValueError, AttributeError):
        return False


def valid_pin(pin: str, expected: str) -> bool:
    return bool(re.fullmatch(r"[0-9]{4,6}", pin) and hmac.compare_digest(pin.encode(), expected.encode()))


def _prefix(request) -> str:
    return request.headers.get("x-cosmic-tunnel-prefix", "").rstrip("/")


def is_remote(request) -> bool:
    if request.headers.get("x-cosmic-tunnel-prefix") or request.headers.get("x-cosmic-request-source") == "tunnel":
        return True
    if not request.client or request.client.host not in LOOPBACK:
        return True
    # A loopback proxy must not implicitly sign a remote user in.
    return any(request.headers.get(k) for k in ("forwarded", "x-forwarded-for", "x-real-ip", "x-forwarded-host"))


def valid_transport(request, cfg) -> bool:
    prefix = _prefix(request)
    h = request.headers
    source = h.get("x-cosmic-request-source")
    if prefix and not PREFIX.fullmatch(prefix):
        return False
    if (source == "tunnel" or h.get("x-cosmic-tunnel-prefix")) and not prefix:
        return False
    # No ambiguous transport metadata, irrespective of how a proxy joined it.
    if any(len(h.getlist(k)) > 1 for k in ("origin", "host", "x-cosmic-tunnel-prefix",
                                             "sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest")):
        return False
    try:
        host = request.url.hostname
        # testserver is the ASGI TestClient host. It is not trusted by a live TCP request.
        fake_client = host == "testserver" and (request.scope.get("server") or ("",))[0] == host
    except (ValueError, TypeError):
        return False
    if not is_remote(request) and host not in LOOPBACK and not fake_client:
        return False
    marker = os.environ.get("COSMICVLLM_DESKTOP_HEADER", "")
    supplied = h.getlist("sec-cosmic-desktop")
    # A new desktop verifies the main frame twice: a per-launch value for
    # all requests, and Chromium fetch metadata when the Origin is missing.
    verified = bool(re.fullmatch("[a-f0-9]{64}", marker) and len(supplied) == 1
                    and re.fullmatch("[a-f0-9]{64}", supplied[0]) and hmac.compare_digest(marker, supplied[0]))
    desktop = verified or (not marker and supplied == ["1"])
    origin = h.get("origin")
    if origin == "":
        return False
    if origin is None:
        # Electron 45 on Linux can omit Origin for file:// fetches, including POST.
        if (verified and request.method in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"}
                and h.get("sec-fetch-site") == "cross-site" and h.get("sec-fetch-mode") == "cors"
                and h.get("sec-fetch-dest") == "empty" and host in LOOPBACK
                and not is_remote(request) and not prefix):
            return True
        if h.get("sec-fetch-site") != "cross-site":
            return True
        if request.method in {"GET", "HEAD"} and request.url.path == "/":
            return True
        # The identity provider sends the browser to the local callback by a
        # top-level GET. Allow that navigation only. Code and pending state are
        # validated once under the login lock before the PKCE exchange.
        return (
            request.method == "GET" and request.url.path == "/callback"
            and host in LOOPBACK and not is_remote(request)
            and h.get("sec-fetch-mode") == "navigate" and h.get("sec-fetch-dest") == "document"
        )
    if prefix:
        allowed = BUILTIN_RELAY_ORIGINS | {"https://cosmicapi.online"}
        configured = str(cfg.tunnel_public_origin or "").rstrip("/")
        if configured.startswith("https://"):
            allowed = allowed | {configured}
        return origin in allowed
    if origin == "null":
        # Added only by the Electron main process for requests from the bundled main frame.
        return not is_remote(request) and (request.method == "OPTIONS" or desktop)
    if origin == f"{request.url.scheme}://{h.get('host')}":
        return True
    if not is_remote(request) and desktop:
        try:
            return urlsplit(origin).hostname in LOOPBACK
        except ValueError:
            return False
    return False


def local_only(path: str, method: str) -> bool:
    path = path.rstrip("/")
    if path in HOST_ONLY or path.startswith(("/api/gateway/keys", "/api/companion", "/api/app/",
                                             "/api/system/", "/api/integrations/", "/api/addons/tasks",
                                             "/api/finetune/", "/finetune-ui", "/api/account/profile",
                                             "/api/account/usage", "/api/account/roi-settings")):
        return True
    if method in ("GET", "HEAD"):
        return False
    # A browser session can run a local model. Package management, code execution,
    # credentials, library mutations and future endpoints default to the host.
    return path not in {
        "/api/account/remote-unlock", "/api/account/remote-lock", "/api/account/login-password", "/api/account/login-token",
        "/api/runtime/plan", "/api/runtime/load", "/api/runtime/start", "/api/runtime/eject",
        "/api/runtime/set-primary", "/api/runtime/benchmark", "/api/calculator/estimate",
        "/api/addons/check-driver", "/api/plugins/turboquant/calc", "/api/chat/extract-file",
    }


def audience(cfg, request) -> tuple:
    a = cfg.cosmic_account or {}
    return (cfg.device_id, cfg.tunnel_id, cfg.dashboard_pin_version, a.get("site"),
            str(a.get("account_id") or a.get("username") or ""), _prefix(request),
            "tunnel" if _prefix(request) else request.headers.get("host", ""))


class RemoteAccess:
    """Short-lived, separately revocable browser grants. A restart locks all browsers."""
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._sessions = OrderedDict()
        self._lock = threading.Lock()
        self.change = threading.RLock()
        self._failures = OrderedDict()
        self._all_failures = []

    @staticmethod
    def _key(token: str) -> bytes:
        return hashlib.sha256(token.encode("utf-8")).digest()

    def issue(self, scope: tuple, old_cookie: str = "") -> str:
        value = secrets.token_urlsafe(32)
        now = self.clock()
        with self._lock:
            self._sessions.pop(self._key(old_cookie), None)
            self._sessions[self._key(value)] = (scope, now, now)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return value

    def check(self, token: str, scope: tuple, *, touch: bool = True) -> bool:
        if not token or len(token) != 43:
            return False
        key, now = self._key(token), self.clock()
        with self._lock:
            found = self._sessions.get(key)
            if not found:
                return False
            granted, start, seen = found
            if now - start >= SESSION_MAX_AGE or now - seen >= IDLE_LIMIT:
                del self._sessions[key]
                return False
            if granted != scope:
                return False
            if touch:
                self._sessions[key] = (granted, start, now)
                self._sessions.move_to_end(key)
            return True

    def revoke(self, token: str) -> None:
        with self._lock:
            self._sessions.pop(self._key(token), None)

    def reset(self) -> None:
        with self.change, self._lock:
            self._sessions.clear()
            self._failures.clear()
            self._all_failures.clear()

    def attempt(self, client: str, check: Callable[[], bool]) -> int:
        # Don't trust user-supplied X-Forwarded-For. One shared limit also protects
        # a relay that presents requests from several IP addresses.
        with self.change:
            now = self.clock()
            floor = now - 600
            self._all_failures = [t for t in self._all_failures if t > floor]
            failures = [t for t in self._failures.get(client, ()) if t > floor]
            if len(failures) >= 5 or len(self._all_failures) >= 20:
                return 429
            if check():
                self._failures.pop(client, None)
                return 200
            failures.append(now)
            self._all_failures.append(now)
            self._failures[client] = failures
            while len(self._failures) > 256:
                self._failures.popitem(last=False)
            return 429 if len(failures) >= 5 or len(self._all_failures) >= 20 else 400
