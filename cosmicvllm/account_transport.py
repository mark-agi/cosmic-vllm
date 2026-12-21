"""Short-lived TLS connection pools for the two regional AGI session issuers.

Cookie state stays with the explicit account, never with the HTTP connection.
An exchange, renewal, or authenticated write is sent at most once per call.
"""
from __future__ import annotations

import atexit
import http.cookiejar
import http.client
import io
import ssl
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
import urllib.response

import httpx

_ORIGINS = frozenset({"https://cosmicapi.online", "https://xn--api-o99fw79b.com"})
_clients: dict[str, httpx.Client] = {}
_lock = threading.Lock()


class _NoCookieStorage(http.cookiejar.DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False

    def return_ok(self, cookie, request):
        return False


def _http2_available() -> bool:
    try:
        import h2.connection  # noqa: F401
    except ImportError:
        return False
    return True


def _origin(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    issuer = f"{parts.scheme}://{parts.netloc}"
    if issuer not in _ORIGINS or parts.fragment or not (
        parts.path.startswith("/api/") or parts.path == "/v1/models"
    ):
        raise ValueError("登录请求的目标站点无效。")
    return issuer


def _client(issuer: str) -> httpx.Client:
    with _lock:
        current = _clients.get(issuer)
        if current is None or current.is_closed:
            current = httpx.Client(
                cookies=http.cookiejar.CookieJar(policy=_NoCookieStorage()),
                follow_redirects=False,
                http2=_http2_available(),
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=3, keepalive_expiry=40),
            )
            _clients[issuer] = current
        return current


@atexit.register
def close_clients():
    with _lock:
        clients = list(_clients.values())
        _clients.clear()
    for client in clients:
        client.close()


def _certificate_failure(exc: BaseException) -> bool:
    # A TLS verification failure is final, even when a client wraps it.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLCertVerificationError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def post_login(url: str, *, json, headers, timeout, follow_redirects=False) -> httpx.Response:
    issuer = _origin(url)
    if follow_redirects or url not in (issuer + "/api/desktop-auth/start", issuer + "/api/desktop-auth/exchange"):
        raise ValueError("无效的登录操作。")
    client = _client(issuer)
    if url.endswith("/start"):
        # A closed TCP/TLS handshake never reached the issuer. Limit the
        # second dial to the original deadline, without changing proxy/site.
        deadline = time.monotonic() + timeout
        try:
            return client.post(url, json=json, headers=headers,
                               timeout=httpx.Timeout(timeout, connect=min(15.0, timeout)), follow_redirects=False)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if _certificate_failure(exc):
                raise
            timeout = deadline - time.monotonic()
            if timeout < 1:
                raise
    return client.post(url, json=json, headers=headers, timeout=timeout, follow_redirects=False)


def open_account(req: urllib.request.Request, timeout: float = 12):
    """urllib-compatible response for existing account readers, without proxy fallback on HTTP errors."""
    url = req.full_url
    issuer = _origin(url)
    method = req.get_method()
    client = _client(issuer)
    deadline = time.monotonic() + timeout
    for attempt in range(2):
        try:
            response = client.request(
                method, url, headers=dict(req.header_items()), content=req.data,
                follow_redirects=False, timeout=timeout,
            )
            break
        except httpx.HTTPError as exc:
            timeout = deadline - time.monotonic()
            if (not attempt and method == "GET" and timeout >= 1 and not _certificate_failure(exc)
                    and isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError))):
                continue
            raise urllib.error.URLError("连接账号服务失败") from exc
    fields = http.client.HTTPMessage()
    for key, value in response.headers.multi_items():
        if key.lower() not in ("content-encoding", "transfer-encoding", "content-length"):
            fields[key] = value
    fields["Content-Length"] = str(len(response.content))
    stream = io.BytesIO(response.content)
    if not response.is_success:
        raise urllib.error.HTTPError(url, response.status_code, response.reason_phrase, fields, stream)
    return urllib.response.addinfourl(stream, fields, url, response.status_code)
