from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import BUILTIN_RELAY_ORIGINS, resolve_relay_origins, resolve_tunnel_ws_candidates
from .downloads import open_url_resilient

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("223.5.5.5", 80))
        ip = s.getsockname()[0]
        s.close()
        if (
            ip
            and not ip.startswith("127.")
            and not ip.startswith("169.254.")
            and not ip.startswith("198.18.")
            and not ip.startswith("198.19.")
        ):
            ips.append(ip)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and not ip.startswith("198.18.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


class _MinimalWSSClient:
    """Zero-dependency stdlib RFC 6455 WSS client (works on Windows/Linux/macOS with no extra pip deps)."""

    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._send_lock = asyncio.Lock()

    async def connect(self, timeout: float = 15.0) -> None:
        parsed = urllib.parse.urlparse(self.ws_url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "cosmicagi.online"
        port = parsed.port or (443 if use_tls else 80)
        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        ssl_ctx = ssl.create_default_context() if use_tls else None
        self.reader, self.writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None, limit=32 * 1024 * 1024),
            timeout=timeout,
        )
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = host if (port in (80, 443)) else f"{host}:{port}"
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"User-Agent: CosmicVLLM/3.1.0\r\n"
            f"\r\n"
        )
        self.writer.write(handshake.encode("ascii"))
        await self.writer.drain()
        raw_hdr = await asyncio.wait_for(self.reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        first_line = raw_hdr.split(b"\r\n", 1)[0].decode("latin1")
        if "101" not in first_line:
            raise RuntimeError(f"WebSocket handshake failed: {first_line}")

    async def send_frame(self, opcode: int, payload: bytes) -> None:
        if not self.writer:
            raise RuntimeError("WebSocket not connected")
        async with self._send_lock:
            mask = os.urandom(4)
            length = len(payload)
            header = bytearray([0x80 | (opcode & 0x0F)])
            if length < 126:
                header.append(0x80 | length)
            elif length < 65536:
                header.append(0x80 | 126)
                header.extend(struct.pack("!H", length))
            else:
                header.append(0x80 | 127)
                header.extend(struct.pack("!Q", length))
            header.extend(mask)
            masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            self.writer.write(bytes(header) + masked)
            await self.writer.drain()

    async def send_json(self, obj: dict[str, Any]) -> None:
        await self.send_frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    async def recv_text(self) -> str | None:
        assert self.reader is not None
        chunks: list[bytes] = []
        while True:
            hdr = await self.reader.readexactly(2)
            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self.reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self.reader.readexactly(8))[0]
            mask = await self.reader.readexactly(4) if masked else None
            payload = await self.reader.readexactly(length) if length else b""
            if mask:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                return None
            if opcode == 0x9:  # Ping -> reply Pong
                await self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            chunks.append(payload)
            if fin:
                return b"".join(chunks).decode("utf-8", errors="replace")

    async def close(self) -> None:
        if self.writer:
            try:
                await self.send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self.writer.close()
            except Exception:
                pass
            self.writer = None


class CosmicTunnelManager:
    """Zero-login built-in reverse tunnel exposing BOTH full Dashboard UI and OpenAI/Anthropic API."""

    def __init__(
        self,
        get_config: Callable[[], Any],
        on_config_patch: Callable[[dict[str, Any]], Any],
        on_registered: Callable[[dict[str, Any]], Any] | None = None,
        *,
        gateway_host: str = "127.0.0.1",
    ):
        self._get_config = get_config
        self._gateway_host = gateway_host
        self._patch_config = on_config_patch
        self._on_registered = on_registered
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state: dict[str, Any] = {
            "enabled": False,
            "connected": False,
            "status": "stopped",
            "tunnel_id": "",
            "dashboard_url": "",
            "api_url": "",
            "anthropic_url": "",
            "relay_origin": "",
            "error": "",
            "connected_at": None,
            "requests_proxied": 0,
        }

    def status(self) -> dict[str, Any]:
        cfg = self._get_config()
        # Report the actual listener, never a stale value from a saved profile.
        host = self._gateway_host
        lan_ips = get_lan_ips() if host == "0.0.0.0" else []
        if host == "::":
            lan_ips = get_lan_ips()
        elif host not in ("127.0.0.1", "::1", "localhost", "0.0.0.0") and host in get_lan_ips():
            lan_ips = [host]
        port = cfg.gateway_port
        with self._lock:
            st = dict(self._state)
        st["tunnel_id"] = st.get("tunnel_id") or cfg.tunnel_id
        st["lan_ips"] = lan_ips
        st["lan_dashboard_url"] = f"http://{lan_ips[0]}:{port}/" if lan_ips else f"http://127.0.0.1:{port}/"
        st["lan_api_url"] = f"http://{lan_ips[0]}:{port}/v1" if lan_ips else f"http://127.0.0.1:{port}/v1"
        st["local_dashboard_url"] = f"http://127.0.0.1:{port}/"
        st["local_api_url"] = f"http://127.0.0.1:{port}/v1"
        st["api_key"] = cfg.api_key
        acc = getattr(cfg, "cosmic_account", None) or {}
        acc_site = str(acc.get("site") or "").strip().lower()
        default_origin = resolve_relay_origins(acc_site or None, getattr(cfg, "tunnel_public_origin", ""))[0]
        st["relay_origin"] = st.get("relay_origin") or default_origin
        return st

    def ensure_api_key(self) -> str:
        cfg = self._get_config()
        if (cfg.api_key or "").strip():
            return cfg.api_key.strip()
        new_key = "sk-cvllm-" + secrets.token_hex(12)
        self._patch_config({"api_key": new_key})
        return new_key

    def regenerate_api_key(self) -> str:
        new_key = "sk-cvllm-" + secrets.token_hex(12)
        self._patch_config({"api_key": new_key})
        return new_key

    def start(self) -> dict[str, Any]:
        self.ensure_api_key()
        self._patch_config({"tunnel_enabled": True})
        already_running = False
        with self._lock:
            if self._thread and self._thread.is_alive():
                already_running = True
            else:
                self._stop_event.clear()
                self._state["enabled"] = True
                self._state["status"] = "connecting"
                self._state["error"] = ""
                self._thread = threading.Thread(target=self._run_loop, name="cosmic-tunnel", daemon=True)
                self._thread.start()
        if already_running:
            return self.status()
        # Wait briefly (up to 4s) for initial handshake so caller gets live URL immediately
        deadline = time.time() + 4.0
        while time.time() < deadline:
            with self._lock:
                if self._state.get("connected") or self._state.get("error"):
                    break
            time.sleep(0.15)
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._patch_config({"tunnel_enabled": False})
        self._stop_event.set()
        with self._lock:
            self._state["enabled"] = False
            self._state["connected"] = False
            self._state["status"] = "stopped"
            self._state["error"] = ""
        return self.status()

    def restart(self) -> dict[str, Any]:
        """Stop active relay worker cleanly and reconnect using the latest site/origin routing."""
        self._stop_event.set()
        with self._lock:
            prev_thread = self._thread
            self._state["connected"] = False
            self._state["status"] = "reconnecting"
            self._state["relay_origin"] = ""
            self._state["error"] = ""
        if prev_thread and prev_thread.is_alive():
            prev_thread.join(timeout=3.0)
        return self.start()

    @staticmethod
    def _rewrite_builtin_origin(url: str, active_origin: str) -> str:
        clean_url = (url or "").strip()
        clean_origin = (active_origin or "").strip().rstrip("/")
        if not clean_url or not clean_origin:
            return clean_url
        for builtin in BUILTIN_RELAY_ORIGINS:
            if clean_url == builtin or clean_url.startswith(builtin + "/"):
                return clean_origin + clean_url[len(builtin):]
        return clean_url

    def _run_loop(self) -> None:
        asyncio.run(self._async_worker())

    async def _async_worker(self) -> None:
        local_hc = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=30.0),
            verify=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        )
        try:
            while not self._stop_event.is_set():
                cfg = self._get_config()
                qs = urllib.parse.urlencode({
                    "id": cfg.tunnel_id,
                    "secret": cfg.tunnel_secret,
                    "name": platform.node() or "CosmicVLLM",
                })
                acc = getattr(cfg, "cosmic_account", None) or {}
                site = str(acc.get("site") or "").strip().lower()
                if site not in ("cn", "global"):
                    site = detect_preferred_site()
                candidates = resolve_tunnel_ws_candidates(
                    site=site,
                    configured_ws=getattr(cfg, "tunnel_relay_ws", ""),
                    configured_origin=getattr(cfg, "tunnel_public_origin", ""),
                )

                connected_once = False
                for ws_base, active_origin in candidates:
                    if self._stop_event.is_set():
                        break
                    ws_url = f"{ws_base}{'&' if '?' in ws_base else '?'}{qs}"
                    client = _MinimalWSSClient(ws_url)
                    ping_task: asyncio.Task | None = None
                    try:
                        await client.connect(timeout=15.0)
                        connected_once = True

                        async def _heartbeat():
                            while not self._stop_event.is_set():
                                await asyncio.sleep(25)
                                await client.send_json({"type": "ping", "ts": int(time.time() * 1000)})

                        ping_task = asyncio.create_task(_heartbeat())

                        while not self._stop_event.is_set():
                            try:
                                raw = await asyncio.wait_for(client.recv_text(), timeout=2.0)
                            except asyncio.TimeoutError:
                                continue
                            if raw is None:
                                break
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "registered":
                                tid = str(msg.get("tunnel_id") or cfg.tunnel_id)
                                if tid != cfg.tunnel_id:
                                    self._patch_config({"tunnel_id": tid})
                                raw_dash = str(msg.get("dashboard_url") or "") or f"{active_origin}/vllm-tunnel/{tid}/"
                                raw_api = str(msg.get("api_url") or "") or f"{active_origin}/vllm-tunnel/{tid}/v1"
                                raw_anth = str(msg.get("anthropic_url") or "") or f"{active_origin}/vllm-tunnel/{tid}"
                                with self._lock:
                                    self._state["connected"] = True
                                    self._state["status"] = "online"
                                    self._state["tunnel_id"] = tid
                                    self._state["relay_origin"] = active_origin
                                    self._state["dashboard_url"] = self._rewrite_builtin_origin(raw_dash, active_origin)
                                    self._state["api_url"] = self._rewrite_builtin_origin(raw_api, active_origin)
                                    self._state["anthropic_url"] = self._rewrite_builtin_origin(raw_anth, active_origin)
                                    self._state["connected_at"] = time.time()
                                    self._state["error"] = ""
                                if self._on_registered:
                                    snap = self.status()
                                    threading.Thread(target=self._safe_on_registered, args=(snap,), daemon=True).start()
                            elif mtype == "http_request":
                                asyncio.create_task(self._proxy_request(client, local_hc, msg))
                    except Exception as e:
                        with self._lock:
                            self._state["connected"] = False
                            self._state["status"] = "reconnecting" if not self._stop_event.is_set() else "stopped"
                            self._state["error"] = str(e)[:200]
                    finally:
                        if ping_task:
                            ping_task.cancel()
                        await client.close()

                    if connected_once:
                        # Re-evaluate primary endpoint from the top on next reconnect cycle
                        break

                if not self._stop_event.is_set():
                    await asyncio.sleep(3.0)
        finally:
            await local_hc.aclose()

        with self._lock:
            self._state["connected"] = False
            self._state["status"] = "stopped"

    def _safe_on_registered(self, snap: dict[str, Any]) -> None:
        try:
            if self._on_registered:
                self._on_registered(snap)
        except Exception:
            pass

    async def _proxy_request(self, client: _MinimalWSSClient, hc: httpx.AsyncClient, msg: dict[str, Any]) -> None:
        req_id = str(msg.get("id") or "")
        method = str(msg.get("method") or "GET").upper()
        path = str(msg.get("path") or "/")
        prefix = str(msg.get("prefix") or "")
        headers = dict(msg.get("headers") or {})
        if prefix:
            headers["x-cosmic-tunnel-prefix"] = prefix
        headers["x-cosmic-request-source"] = "tunnel"
        body_b64 = msg.get("body_b64") or ""
        body_bytes = base64.b64decode(body_b64) if body_b64 else b""

        cfg = self._get_config()
        local_url = f"http://127.0.0.1:{cfg.gateway_port}{path}"
        with self._lock:
            self._state["requests_proxied"] = int(self._state.get("requests_proxied") or 0) + 1

        stream_started = False
        try:
            async with hc.stream(method, local_url, headers=headers, content=body_bytes) as resp:
                ct = (resp.headers.get("content-type") or "").lower()
                resp_headers = {k.lower(): v for k, v in resp.headers.items() if k.lower() not in ("transfer-encoding", "content-encoding", "connection")}
                if "text/event-stream" in ct:
                    stream_started = True
                    await client.send_json({
                        "type": "http_stream_start",
                        "id": req_id,
                        "status": resp.status_code,
                        "headers": resp_headers,
                    })
                    async for chunk in resp.aiter_bytes():
                        if chunk:
                            await client.send_json({
                                "type": "http_stream_chunk",
                                "id": req_id,
                                "chunk_b64": base64.b64encode(chunk).decode("ascii"),
                            })
                    await client.send_json({"type": "http_stream_end", "id": req_id})
                else:
                    data = await resp.aread()
                    await client.send_json({
                        "type": "http_response",
                        "id": req_id,
                        "status": resp.status_code,
                        "headers": resp_headers,
                        "body_b64": base64.b64encode(data).decode("ascii"),
                    })
        except Exception as e:
            try:
                if stream_started:
                    err_sse = f"data: {json.dumps({'error': {'message': f'Local gateway stream interrupted: {e}', 'type': 'proxy_error'}}, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8")
                    await client.send_json({
                        "type": "http_stream_chunk",
                        "id": req_id,
                        "chunk_b64": base64.b64encode(err_sse).decode("ascii"),
                    })
                    await client.send_json({"type": "http_stream_end", "id": req_id})
                else:
                    err = json.dumps({"error": {"message": f"Local gateway proxy error: {e}", "type": "proxy_error"}}).encode("utf-8")
                    await client.send_json({
                        "type": "http_response",
                        "id": req_id,
                        "status": 502,
                        "headers": {"content-type": "application/json; charset=utf-8"},
                        "body_b64": base64.b64encode(err).decode("ascii"),
                    })
            except Exception:
                # WebSocket already closed/reconnecting; swallow safely to prevent unhandled task exceptions
                pass


# ---------------- Local Cosmic Bot One-Click Import ----------------

def find_cosmic_bots_dir() -> Path:
    return Path.home() / ".cosmic-bots"


def import_to_local_cosmic_bot(
    base_url: str,
    api_key: str,
    models: list[str],
    active_model: str | None = None,
    tunnel_url: str = "",
    account: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cb_dir = find_cosmic_bots_dir()
    existed = cb_dir.is_dir()
    providers_dir = cb_dir / "providers"
    engine_models_dir = providers_dir / "engine-models"
    providers_dir.mkdir(parents=True, exist_ok=True)
    engine_models_dir.mkdir(parents=True, exist_ok=True)

    clean_models = [m for m in models if m]
    if active_model and active_model not in clean_models:
        clean_models.insert(0, active_model)
    if not clean_models:
        clean_models = ["cosmicvllm-local"]

    acc = account or {}
    site = str(acc.get("site") or detect_preferred_site())
    site_origin = COSMIC_API_SITES.get(site, COSMIC_API_SITES["cn"])["origin"]
    site_cn = "牛来 API" if site == "cn" else "CosmicAPI"

    provider_file = providers_dir / "cosmicvllm.json"
    if provider_file.is_file():
        bak = providers_dir / f"cosmicvllm.json.bak.{int(time.time())}"
        shutil.copy2(provider_file, bak)

    host_label = platform.node() or "CosmicVLLM"
    provider_payload = {
        "id": "cosmicvllm",
        "name": host_label,
        "driver": "openai-compat",
        "baseUrl": base_url,
        "remoteBaseUrl": tunnel_url or base_url,
        "apiKey": api_key or "cosmic-local",
        "defaultModel": active_model or clean_models[0],
        "models": clean_models,
        "site": site,
        "siteOrigin": site_origin,
        "accountId": str(acc.get("account_id") or ""),
        "username": str(acc.get("username") or ""),
        "importedBy": "CosmicVLLM/4.0.3",
        "updatedAt": int(time.time() * 1000),
    }
    provider_file.write_text(json.dumps(provider_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    models_file = engine_models_dir / "cosmicvllm.json"
    models_payload = {
        "default": active_model or clean_models[0],
        "options": [{"id": m, "label": m} for m in clean_models],
        "site": site,
        "accountId": str(acc.get("account_id") or ""),
        "checkedAt": int(time.time() * 1000),
        "source": "cosmicvllm-local",
    }
    models_file.write_text(json.dumps(models_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also register as a native OpenAI-compatible instance in Cosmic Bots config.json
    # so Cosmic Bots immediately recognizes this CosmicVLLM endpoint in its provider/model picker.
    cb_config_file = cb_dir / "config.json"
    instance_id = "openai-compat-cosmicvllm-local"
    config_synced = False
    try:
        cb_cfg: dict[str, Any] = {}
        if cb_config_file.is_file():
            raw_txt = cb_config_file.read_text(encoding="utf-8")
            parsed_cfg = json.loads(raw_txt)
            if isinstance(parsed_cfg, dict):
                cb_cfg = parsed_cfg
            shutil.copy2(cb_config_file, cb_dir / f"config.json.bak.cvllm.{int(time.time())}")
        instances = cb_cfg.get("instances")
        if not isinstance(instances, dict):
            instances = {}
        clean_url = base_url.strip().rstrip("/")
        instances[instance_id] = {
            "driver": "openai-compat",
            "displayName": host_label,
            "access": "api",
            "config": {
                "key": (api_key or "cosmic-local").strip(),
                "url": clean_url,
                "managedModels": clean_models[:64],
            },
        }
        cb_cfg["instances"] = instances
        tmp_cfg = cb_dir / f".config.json.cvllm.{os.getpid()}.tmp"
        tmp_cfg.write_text(json.dumps(cb_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(tmp_cfg, 0o600)
            except Exception:
                pass
        os.replace(tmp_cfg, cb_config_file)
        config_synced = True
    except Exception:
        config_synced = False

    return {
        "ok": True,
        "cosmic_bots_detected": existed,
        "config_synced": config_synced,
        "instance_id": instance_id,
        "provider_file": str(provider_file),
        "models_file": str(models_file),
        "base_url": base_url,
        "remote_url": tunnel_url or base_url,
        "site": site,
        "model_count": len(clean_models),
        "default_model": active_model or clean_models[0],
        "message": (
            f"已一键导入本机 Cosmic Bot（{site_cn}，写入 {len(clean_models)} 个模型与密钥，已同步至 Cosmic Bots 实例配置），打开或刷新 Cosmic Bot 即可直接选用！"
            if existed
            else f"已预写入 Cosmic Bot 配置目录（{site_cn} · {cb_config_file}）；安装并打开 Cosmic Bot 后将自动识别本机 CosmicVLLM 算力！"
        ),
    }


# ---------------- CosmicAPI Account OAuth & Cloud Compute Channel Binding ----------------

COSMIC_API_SITES = {
    "global": {"label": "CosmicAPI", "origin": "https://cosmicapi.online"},
    "cn": {"label": "牛来 API", "origin": "https://xn--api-o99fw79b.com"},
}

_PENDING_OAUTH: dict[str, dict[str, Any]] = {}
_PREFERRED_SITE_CACHE: dict[str, Any] = {"ts": 0.0, "site": "cn"}


def _probe_site_status(site_key: str, timeout: int = 4) -> tuple[bool, float]:
    origin = COSMIC_API_SITES[site_key]["origin"]
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            f"{origin}/api/status",
            headers={"User-Agent": "CosmicVLLM/3.1.0", "Accept": "application/json"},
        )
        with open_url_resilient(req, timeout=timeout) as resp:
            ct = (resp.headers.get("content-type") or "").lower() if getattr(resp, "headers", None) else ""
            if getattr(resp, "status", 0) == 200 and "json" in ct:
                return True, time.monotonic() - t0
    except Exception:
        pass
    return False, float("inf")


def detect_preferred_site(force: bool = False) -> str:
    """Probe both Niulai CN and CosmicAPI Global status endpoints to recommend the best default site.

    - Only CN reachable -> "cn"
    - Only Global reachable -> "global"
    - Both reachable (e.g. CN user on VPN or overseas user) -> pick lower-latency endpoint (direct CN usually wins in China; Tokyo Global wins overseas)
    - Neither reachable -> default "cn"
    """
    now = time.time()
    if not force and (now - _PREFERRED_SITE_CACHE["ts"]) < 120:
        return str(_PREFERRED_SITE_CACHE["site"])

    cn_ok, cn_lat = False, float("inf")
    gl_ok, gl_lat = False, float("inf")
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_cn = pool.submit(_probe_site_status, "cn", 4)
        f_gl = pool.submit(_probe_site_status, "global", 4)
        try:
            cn_ok, cn_lat = f_cn.result(timeout=6)
        except Exception:
            cn_ok, cn_lat = False, float("inf")
        try:
            gl_ok, gl_lat = f_gl.result(timeout=6)
        except Exception:
            gl_ok, gl_lat = False, float("inf")

    if cn_ok and not gl_ok:
        site = "cn"
    elif gl_ok and not cn_ok:
        site = "global"
    elif cn_ok and gl_ok:
        site = "cn" if cn_lat <= gl_lat else "global"
    else:
        site = "cn"

    _PREFERRED_SITE_CACHE["ts"] = now
    _PREFERRED_SITE_CACHE["site"] = site
    return site


def _friendly_upstream_error(raw_text: str, status_code: int, site_key: str) -> str:
    txt = (raw_text or "").strip()
    low = txt.lower()
    if "地区暂不支持访问" in txt:
        return "当前网络暂时无法连接登录服务，请检查网络后重试。"
    if low.startswith("<") or "unexpected endpoint" in low:
        return "登录服务返回了异常页面，请稍后重试。"
    if "username or password is incorrect" in low or "invalid phone or password" in low:
        return "账号或密码错误。"
    return txt or f"认证服务请求失败 (HTTP {status_code})"


_OAUTH_LOCK = threading.Lock()
_OAUTH_TTL = 300
_FLOW_VALUE = re.compile(r"[A-Za-z0-9_-]{43}")


def _verified_login_url(site: str, data: dict[str, Any], redirect_uri: str) -> str:
    """Validate the server's redirect chain before constructing the canonical login URL."""
    origin = COSMIC_API_SITES[site]["origin"]
    state = data.get("state")
    raw = data.get("auth_url")
    invalid = ValueError("授权链接校验失败，请重新登录。")
    if (not isinstance(state, str) or not _FLOW_VALUE.fullmatch(state)
            or not isinstance(raw, str) or len(raw) > 2048
            or data.get("redirect_uri") != redirect_uri):
        raise invalid
    parsed = urllib.parse.urlsplit(raw)
    allowed_hosts = {urllib.parse.urlsplit(origin).netloc}
    if site == "global":
        # The international API still emits the old canonical origin in /start.
        # Accept it only as metadata, never as a navigation or token destination.
        allowed_hosts.add("cosmicapi.cn")
    if parsed.scheme != "https" or parsed.netloc not in allowed_hosts or parsed.fragment:
        raise invalid
    if parsed.path == "/sign-in":
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
        if set(params) - {"mode", "redirect"} or params.get("mode", ["login"]) not in (["login"], ["register"]):
            raise invalid
        redirects = params.get("redirect", [])
        if len(redirects) != 1:
            raise invalid
        target = redirects[0]
    else:
        target = parsed.path + "?" + parsed.query
    nested = "/desktop-auth/complete?state=" + state
    if target not in {nested, "/api" + nested}:
        raise invalid
    return origin + "/sign-in?" + urllib.parse.urlencode({"mode": "login", "redirect": nested})


def _auth_post(origin: str, action: str, payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Do not follow redirects or replay one-use authorization codes on transport failures."""
    try:
        response = httpx.post(
            f"{origin}/api/desktop-auth/{action}", json=payload,
            headers={"Accept": "application/json", "User-Agent": "CosmicVLLM/4"},
            timeout=15.0, follow_redirects=False,
        )
    except httpx.HTTPError as exc:
        raise RuntimeError("无法连接登录服务，请检查网络后重试。") from exc
    if response.status_code in (401, 403):
        raise RuntimeError("授权未通过，请重新登录。")
    if response.status_code != 200 or "application/json" not in response.headers.get("content-type", "").lower():
        raise RuntimeError("登录服务暂时不可用，请稍后重试。")
    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("登录服务没有返回有效的授权信息，请稍后重试。") from exc
    if not isinstance(result, dict) or result.get("success") is not True or not isinstance(result.get("data"), dict):
        raise RuntimeError("授权未完成，请重新登录。")
    cookies = "; ".join(f"{c.name}={c.value}" for c in response.cookies.jar if c.name and c.value)
    return result["data"], cookies


def start_cosmicapi_oauth(site: str, gateway_port: int) -> dict[str, Any]:
    if site not in COSMIC_API_SITES or not 0 < gateway_port <= 65535:
        raise ValueError("登录站点或回调端口无效。")
    origin = COSMIC_API_SITES[site]["origin"]
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    redirect_uri = f"http://127.0.0.1:{gateway_port}/callback"
    data, _ = _auth_post(origin, "start", {
        "redirect_uri": redirect_uri,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    auth_url = _verified_login_url(site, data, redirect_uri)
    state = data["state"]
    now = time.time()
    expires_at = min(now + _OAUTH_TTL, float(data.get("expires_at") or now + _OAUTH_TTL))
    if expires_at <= now:
        raise RuntimeError("登录授权已过期，请检查系统时间后重试。")
    with _OAUTH_LOCK:
        # A second login must not leave an older browser tab able to replace the account.
        _PENDING_OAUTH.clear()
        _PENDING_OAUTH[state] = {
            "site": site, "origin": origin, "verifier": verifier,
            "redirect_uri": redirect_uri, "expires_at": expires_at,
        }
    return {"auth_url": auth_url, "state": state, "site": site, "origin": origin, "expires_at": expires_at}


def cancel_cosmicapi_oauth() -> None:
    with _OAUTH_LOCK:
        _PENDING_OAUTH.clear()


def _extract_set_cookies(resp: Any, existing: str = "") -> str:
    """Merge Set-Cookie headers from an HTTP response into a semicolon-separated Cookie header string."""
    jar: dict[str, str] = {}
    for part in (existing or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip():
                jar[k.strip()] = v.strip()
    hdrs = getattr(resp, "headers", None)
    if hdrs is not None and hasattr(hdrs, "get_all"):
        for sc in hdrs.get_all("Set-Cookie") or []:
            kv = sc.split(";", 1)[0].strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k.strip():
                    jar[k.strip()] = v.strip()
    return "; ".join(f"{k}={v}" for k, v in jar.items() if k and v)


def exchange_cosmicapi_oauth(code: str, state: str) -> dict[str, Any]:
    if not _FLOW_VALUE.fullmatch(code) or not _FLOW_VALUE.fullmatch(state):
        raise RuntimeError("授权参数无效，请重新登录。")
    with _OAUTH_LOCK:
        flow = _PENDING_OAUTH.pop(state, None)
    if not flow or flow["expires_at"] <= time.time():
        raise RuntimeError("登录授权已过期，请重新登录。")
    origin = flow["origin"]
    d, session_cookie = _auth_post(origin, "exchange", {
        "code": code, "state": state, "redirect_uri": flow["redirect_uri"],
        "code_verifier": flow["verifier"],
    })
    user = d.get("user")
    if not isinstance(user, dict) or not user.get("id") or not str(d.get("access_token") or "").strip():
        raise RuntimeError("登录服务没有返回有效的账号凭据，请重新登录。")
    sess = d.get("session") if isinstance(d.get("session"), dict) else {}
    return {
        "logged_in": True,
        "auth_method": "oauth",
        "site": flow["site"],
        "origin": origin,
        "account_id": str(user.get("id") or user.get("username") or "cosmic-user"),
        "username": str(user.get("username") or user.get("display_name") or user.get("email") or "Cosmic 用户"),
        "display_name": str(user.get("display_name") or user.get("username") or "Cosmic 用户"),
        "email": str(user.get("email") or ""),
        "phone": str(user.get("phone") or ""),
        "avatar_url": str(user.get("avatar_url") or ""),
        "group": str(user.get("group") or ""),
        "access_token": str(d.get("access_token") or d.get("token") or ""),
        "session_cookie": session_cookie,
        "session_id": str(sess.get("id") or sess.get("sid") or ""),
        "cached_quota": user.get("quota"),
        "cached_used_quota": user.get("used_quota"),
        "logged_in_at": time.time(),
    }


def _fetch_site_terms_version(origin: str, site_key: str) -> str:
    fallback = "cn-2026-11-10-v1" if site_key == "cn" else "2026-11-03-v1"
    try:
        req = urllib.request.Request(
            f"{origin}/api/status",
            headers={"User-Agent": "CosmicVLLM/3.1.0"},
        )
        with open_url_resilient(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        d = data.get("data") or {}
        ver = str(d.get("service_terms_version") or d.get("terms_version") or "").strip()
        if ver:
            return ver
    except Exception:
        pass
    return fallback


def login_cosmicapi_with_password(
    site: str,
    identifier: str,
    password: str,
    terms_accepted: bool = False,
    totp_code: str = "",
    flow_token: str = "",
) -> dict[str, Any]:
    s_key = "cn" if site == "cn" else "global"
    origin = COSMIC_API_SITES[s_key]["origin"]
    ident = identifier.strip()
    pwd = password or ""
    if not terms_accepted:
        raise RuntimeError("请先勾选同意 Cosmic 服务协议与隐私政策")
    if not flow_token and (not ident or not pwd):
        raise RuntimeError("请填写 Cosmic 账号（用户名/手机号）与密码")

    terms_ver = _fetch_site_terms_version(origin, s_key)
    is_phone = False
    session_cookie = ""

    def _post_json(path: str, body_dict: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        nonlocal session_cookie
        raw = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(
            f"{origin}{path}",
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.1.0"},
        )
        try:
            with open_url_resilient(req, timeout=15) as resp:
                session_cookie = _extract_set_cookies(resp, session_cookie)
                txt = resp.read().decode("utf-8", errors="replace")
                if txt.lstrip().startswith("<"):
                    return resp.status, {"success": False, "message": _friendly_upstream_error(txt, resp.status, s_key)}
                return resp.status, json.loads(txt)
        except urllib.error.HTTPError as he:
            txt = he.read().decode("utf-8", errors="replace")
            if txt.lstrip().startswith("<"):
                return he.code, {"success": False, "message": _friendly_upstream_error(txt, he.code, s_key)}
            try:
                return he.code, json.loads(txt)
            except Exception:
                return he.code, {"success": False, "message": _friendly_upstream_error(txt, he.code, s_key)}

    if flow_token.strip():
        code_clean = totp_code.strip()
        if not code_clean:
            raise RuntimeError("请输入 6 位两步验证动态码")
        body: dict[str, Any] = {
            "flow_token": flow_token.strip(),
            "code": code_clean,
            "terms_accepted": True,
            "terms_version": terms_ver,
        }
        status, data = _post_json("/api/user/login/2fa", body)
    else:
        digits = ident.replace("+", "").replace("-", "").replace(" ", "")
        is_phone = digits.isdigit() and 7 <= len(digits) <= 15
        body = {
            "password": pwd,
            "terms_accepted": True,
            "terms_version": terms_ver,
        }
        if is_phone:
            body["phone"] = ident
        else:
            body["username"] = ident
        status, data = _post_json("/api/user/login", body)
        if not data.get("success") and data.get("code") == "terms_acceptance_required" and data.get("terms_version"):
            body["terms_version"] = str(data["terms_version"])
            status, data = _post_json("/api/user/login", body)

    d = data.get("data") or {}
    if isinstance(d, dict) and (d.get("two_fa_required") or d.get("require_2fa") or d.get("flow_token")):
        ft = str(d.get("flow_token") or "")
        if ft:
            return {
                "two_fa_required": True,
                "flow_token": ft,
                "site": s_key,
                "message": "该账号已开启两步验证（2FA），请输入 6 位验证码完成登录。",
            }

    if status >= 400 or not data.get("success"):
        msg = _friendly_upstream_error(str(data.get("message") or data.get("error") or ""), status, s_key)
        raise RuntimeError(msg)

    user = d.get("user") if isinstance(d, dict) and isinstance(d.get("user"), dict) else (d if isinstance(d, dict) else {})
    sess = d.get("session") if isinstance(d, dict) and isinstance(d.get("session"), dict) else {}
    session_id = str(sess.get("id") or sess.get("sid") or (d.get("session_id") if isinstance(d, dict) else "") or "")
    uid = str(user.get("id") or user.get("username") or ident)
    uname = str(user.get("username") or user.get("display_name") or user.get("email") or ident)
    display = str(user.get("display_name") or uname)
    return {
        "logged_in": True,
        "auth_method": "password",
        "site": s_key,
        "origin": origin,
        "account_id": uid,
        "username": uname,
        "display_name": display,
        "login_identifier": ident,
        "email": str(user.get("email") or ""),
        "phone": str(user.get("phone") or (ident if is_phone else "")),
        "avatar_url": str(user.get("avatar_url") or ""),
        "group": str(user.get("group") or ""),
        "access_token": str(d.get("access_token") or d.get("token") or "") if isinstance(d, dict) else "",
        "session_cookie": session_cookie,
        "session_id": session_id,
        "cached_quota": user.get("quota"),
        "cached_used_quota": user.get("used_quota"),
        "token_verified": True,
        "logged_in_at": time.time(),
    }


def login_cosmicapi_with_token(site: str, username: str, api_token: str) -> dict[str, Any]:
    s_key = "cn" if site == "cn" else "global"
    origin = COSMIC_API_SITES[s_key]["origin"]
    uname = username.strip()
    tok = api_token.strip()
    if not tok.startswith("sk-") or len(tok) < 16:
        raise RuntimeError("请填写有效的 CosmicAPI 密钥（需以 sk- 开头）")
    verified = False
    err_detail = ""
    try:
        req = urllib.request.Request(
            f"{origin}/v1/models",
            headers={"Authorization": f"Bearer {tok}", "User-Agent": "CosmicVLLM/3.1.0"},
        )
        with open_url_resilient(req, timeout=10) as r:
            verified = r.status == 200
    except urllib.error.HTTPError as he:
        body_txt = ""
        try:
            body_txt = he.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if he.code == 451 or "地区暂不支持访问" in body_txt:
            raise RuntimeError(_friendly_upstream_error(body_txt, he.code, s_key))
        err_detail = f"HTTP {he.code}"
        verified = False
    except Exception as e:
        err_detail = str(e)
        verified = False

    if not verified:
        raise RuntimeError(f"CosmicAPI 密钥验证失败（{err_detail or '无效密钥或站点不匹配'}），请确认站点与 sk- 密钥正确。")

    verified_name = uname or f"cosmic-{hashlib.sha256(tok.encode()).hexdigest()[:6]}"
    return {
        "logged_in": True,
        "auth_method": "api_key",
        "site": s_key,
        "origin": origin,
        "account_id": verified_name.lower(),
        "username": verified_name,
        "display_name": verified_name,
        "token_verified": True,
        "access_token_masked": (tok[:6] + "..." + tok[-4:]) if len(tok) > 12 else "已验证",
        "logged_in_at": time.time(),
    }


def _auth_headers_for_account(account: dict[str, Any]) -> dict[str, str]:
    headers = {"User-Agent": "CosmicVLLM/3.1.0", "Accept": "application/json"}
    tok = str(account.get("access_token") or "").strip()
    cookie = str(account.get("session_cookie") or "").strip()
    uid = str(account.get("account_id") or "").strip()
    sid = str(account.get("session_id") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if cookie:
        headers["Cookie"] = cookie
    if uid.isdigit():
        headers["New-Api-User"] = uid
    if sid:
        headers["X-Auth-Session"] = sid
    return headers


def refresh_cosmic_session(account: dict[str, Any]) -> bool:
    """Refresh an expired 15-minute CosmicAPI access_token using the stored 30-day refresh cookie."""
    cookie = str(account.get("session_cookie") or "").strip()
    if not cookie:
        return False
    site = "cn" if account.get("site") == "cn" else "global"
    origin = COSMIC_API_SITES[site]["origin"]
    hdrs = {
        "User-Agent": "CosmicVLLM/3.1.0",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Cookie": cookie,
        "Origin": origin,
        "Referer": f"{origin}/",
    }
    sid = str(account.get("session_id") or "").strip()
    if sid:
        hdrs["X-Auth-Session"] = sid
    req = urllib.request.Request(f"{origin}/api/user/auth/refresh", data=b"{}", method="POST", headers=hdrs)
    try:
        with open_url_resilient(req, timeout=10) as resp:
            new_cookie = _extract_set_cookies(resp, cookie)
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict) or not data.get("success"):
            return False
        d = data.get("data") or {}
        new_tok = str(d.get("access_token") or d.get("token") or "").strip()
        if not new_tok:
            return False
        account["access_token"] = new_tok
        if new_cookie:
            account["session_cookie"] = new_cookie
        sess = d.get("session") if isinstance(d.get("session"), dict) else {}
        if sess.get("id") or sess.get("sid"):
            account["session_id"] = str(sess.get("id") or sess.get("sid"))
        account["_token_refreshed"] = True
        return True
    except Exception:
        return False


def _open_with_auto_refresh(
    account: dict[str, Any],
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Execute an authenticated CosmicAPI JSON request, transparently refreshing expired JWT tokens once."""
    for attempt in range(2):
        hdrs = _auth_headers_for_account(account)
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
        try:
            with open_url_resilient(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as he:
            if he.code == 401 and attempt == 0 and refresh_cosmic_session(account):
                continue
            raise
    raise RuntimeError("HTTP 401: Unauthorized")


def fetch_cosmic_profile(account: dict[str, Any]) -> dict[str, Any]:
    """Fetch live Cosmic account profile, wallet balance/quota, cloud/local tokens, and Coding Plan subscription."""
    site = "cn" if account.get("site") == "cn" else "global"
    origin = COSMIC_API_SITES[site]["origin"]
    quota_per_unit = 500000.0
    quota_display_type = "CNY" if site == "cn" else "USD"
    parsed_exchange_rate: float | None = None
    explicit_symbol = ""
    wallet_url = f"{origin}/wallet"

    # 1. Fetch site status for quota_per_unit / quota_display_type / usd_exchange_rate
    try:
        st_req = urllib.request.Request(f"{origin}/api/status", headers={"User-Agent": "CosmicVLLM/3.1.0"})
        with open_url_resilient(st_req, timeout=6) as r:
            st_json = json.loads(r.read().decode("utf-8", errors="replace"))
        st_d = st_json.get("data") if isinstance(st_json, dict) else {}
        if isinstance(st_d, dict):
            if float(st_d.get("quota_per_unit") or 0) > 0:
                quota_per_unit = float(st_d["quota_per_unit"])
            raw_disp = str(st_d.get("quota_display_type") or "").strip().upper()
            if raw_disp:
                quota_display_type = raw_disp
            raw_rate = st_d.get("usd_exchange_rate")
            try:
                if raw_rate is not None and float(raw_rate) > 0:
                    parsed_exchange_rate = float(raw_rate)
            except (TypeError, ValueError):
                pass
            if st_d.get("currency_symbol"):
                explicit_symbol = str(st_d["currency_symbol"])
    except Exception:
        pass

    is_cny = (quota_display_type == "CNY") or (site == "cn")
    if is_cny:
        usd_exchange_rate = parsed_exchange_rate if (parsed_exchange_rate is not None and parsed_exchange_rate > 0) else 7.0
        currency = "¥"
        currency_code = "CNY"
        display_multiplier = usd_exchange_rate
    else:
        usd_exchange_rate = parsed_exchange_rate if (parsed_exchange_rate is not None and parsed_exchange_rate > 0) else 1.0
        currency = explicit_symbol or "$"
        currency_code = quota_display_type or "USD"
        display_multiplier = 1.0

    cached_q = account.get("cached_quota")
    cached_uq = account.get("cached_used_quota")
    result: dict[str, Any] = {
        "site": site,
        "site_label": COSMIC_API_SITES[site]["label"],
        "origin": origin,
        "wallet_url": wallet_url,
        "currency": currency,
        "currency_code": currency_code,
        "usd_exchange_rate": usd_exchange_rate,
        "quota_per_unit": quota_per_unit,
        "account_id": str(account.get("account_id") or ""),
        "username": str(account.get("username") or "Cosmic 用户"),
        "display_name": str(account.get("display_name") or account.get("username") or "Cosmic 用户"),
        "email": str(account.get("email") or ""),
        "phone": str(account.get("phone") or ""),
        "group": str(account.get("group") or "default"),
        "avatar_url": str(account.get("avatar_url") or ""),
        "auth_method": str(account.get("auth_method") or "oauth"),
        "balance_live": False,
        "needs_reauth": False,
        "quota": int(float(cached_q)) if cached_q is not None else None,
        "used_quota": int(float(cached_uq)) if cached_uq is not None else None,
        "balance_amount": round((float(cached_q) / quota_per_unit) * display_multiplier, 2) if cached_q is not None else None,
        "used_amount": round((float(cached_uq) / quota_per_unit) * display_multiplier, 2) if cached_uq is not None else None,
        "cloud_request_count": int(account.get("cached_request_count") or 0),
        "cloud_total_tokens": int(account.get("cached_cloud_total_tokens") or 0),
        "cloud_local_vllm_tokens": int(account.get("cached_cloud_local_vllm_tokens") or 0),
        "cloud_local_vllm_saved_cny": float(account.get("cached_cloud_local_vllm_saved_cny") or 0.0),
        "combined_total_tokens": int(account.get("cached_combined_total_tokens") or 0),
        "subscription": None,
        "sync_note": "",
    }

    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    if not has_session:
        result["sync_note"] = "当前使用 API Key 登录，如需实时同步钱包余额与云端总消耗，请使用「一键登录 Cosmic」授权。"
        return result

    # 2. Fetch live /api/user/self (with automatic 401 refresh via refresh cookie!)
    try:
        u_json = _open_with_auto_refresh(account, f"{origin}/api/user/self", method="GET", timeout=8)
        u_d = u_json.get("data") if isinstance(u_json, dict) else None
        if isinstance(u_d, dict):
            result["balance_live"] = True
            if u_d.get("id") is not None:
                result["account_id"] = str(u_d["id"])
            if u_d.get("username"):
                result["username"] = str(u_d["username"])
            if u_d.get("display_name"):
                result["display_name"] = str(u_d["display_name"])
            if u_d.get("email"):
                result["email"] = str(u_d["email"])
            if u_d.get("phone"):
                result["phone"] = str(u_d["phone"])
            if u_d.get("group"):
                result["group"] = str(u_d["group"])
            if u_d.get("avatar_url"):
                av = str(u_d["avatar_url"])
                result["avatar_url"] = f"{origin}{av}" if av.startswith("/") else av
            if u_d.get("quota") is not None:
                q_val = float(u_d["quota"])
                result["quota"] = int(q_val)
                result["balance_amount"] = round((q_val / quota_per_unit) * display_multiplier, 2)
                account["cached_quota"] = int(q_val)
            if u_d.get("used_quota") is not None:
                uq_val = float(u_d["used_quota"])
                result["used_quota"] = int(uq_val)
                result["used_amount"] = round((uq_val / quota_per_unit) * display_multiplier, 2)
                account["cached_used_quota"] = int(uq_val)
            if u_d.get("request_count") is not None:
                result["cloud_request_count"] = int(u_d["request_count"])
                account["cached_request_count"] = result["cloud_request_count"]
            if u_d.get("cloud_total_tokens") is not None:
                result["cloud_total_tokens"] = int(u_d["cloud_total_tokens"])
                account["cached_cloud_total_tokens"] = result["cloud_total_tokens"]
            if u_d.get("local_vllm_tokens") is not None:
                result["cloud_local_vllm_tokens"] = int(u_d["local_vllm_tokens"])
                account["cached_cloud_local_vllm_tokens"] = result["cloud_local_vllm_tokens"]
            if u_d.get("local_vllm_saved_cny") is not None:
                result["cloud_local_vllm_saved_cny"] = round(float(u_d["local_vllm_saved_cny"]), 2)
                account["cached_cloud_local_vllm_saved_cny"] = result["cloud_local_vllm_saved_cny"]
            if u_d.get("combined_total_tokens") is not None:
                result["combined_total_tokens"] = int(u_d["combined_total_tokens"])
                account["cached_combined_total_tokens"] = result["combined_total_tokens"]
    except urllib.error.HTTPError as he:
        if he.code == 401:
            result["needs_reauth"] = True
            result["sync_note"] = "旧版登录会话已过期，点击右侧「重新授权同步」一次后将自动长期保活同步余额与额度。"
        else:
            result["sync_note"] = f"云端余额暂未同步（HTTP {he.code}），已展示本地缓存信息。"
    except Exception as e:
        result["sync_note"] = f"云端余额暂未同步（{str(e)[:80]}），已展示本地缓存信息。"

    # 3. Fetch live /api/subscription/self (Coding Plan / Membership)
    try:
        sub_json = _open_with_auto_refresh(account, f"{origin}/api/subscription/self", method="GET", timeout=6)
        sub_d = sub_json.get("data") if isinstance(sub_json, dict) else None
        if isinstance(sub_d, list) and sub_d:
            sub_d = sub_d[0]
        if isinstance(sub_d, dict) and sub_d:
            result["subscription"] = {
                "active": bool(sub_d.get("active", True) and str(sub_d.get("status") or "active").lower() in ("active", "ok", "running", "1", "true", "")),
                "plan_name": str(sub_d.get("plan_name") or sub_d.get("name") or sub_d.get("tier") or "Coding Plan"),
                "expires_at": sub_d.get("expires_at") or sub_d.get("end_time") or sub_d.get("expired_at") or "",
                "remaining_quota": sub_d.get("remaining_quota") or sub_d.get("quota_remaining"),
                "raw_status": str(sub_d.get("status") or ""),
            }
    except Exception:
        pass

    return result


def sync_local_vllm_usage_to_cloud(
    account: dict[str, Any],
    device_id: str,
    machine_name: str,
    gpu_summary: str,
    usage_summary: dict[str, Any],
) -> dict[str, Any] | None:
    """Push this machine's cumulative Cosmic vLLM token usage & CNY savings to CosmicAPI."""
    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    if not has_session or not device_id:
        return None
    site = "cn" if account.get("site") == "cn" else "global"
    origin = COSMIC_API_SITES[site]["origin"]
    payload = {
        "device_id": str(device_id),
        "machine_name": str(machine_name or platform.node() or "Cosmic vLLM"),
        "gpu_summary": str(gpu_summary or ""),
        "prompt_tokens": int(usage_summary.get("total_prompt_tokens") or 0),
        "completion_tokens": int(usage_summary.get("total_completion_tokens") or 0),
        "total_tokens": int(usage_summary.get("total_tokens") or 0),
        "request_count": int(usage_summary.get("total_requests") or 0),
        "estimated_saved_cny": round(float(usage_summary.get("estimated_saved_cny_precise") or usage_summary.get("estimated_saved_cny") or 0.0), 4),
        "models": (usage_summary.get("models") or [])[:40],
    }
    try:
        resp = _open_with_auto_refresh(
            account,
            f"{origin}/api/user/self/vllm-usage",
            method="POST",
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            extra_headers={"Content-Type": "application/json"},
            timeout=8,
        )
        if isinstance(resp, dict) and resp.get("success") and isinstance(resp.get("data"), dict):
            return resp["data"]
    except Exception:
        pass
    return None


def update_cosmic_display_name(account: dict[str, Any], display_name: str) -> dict[str, Any]:
    """Update display_name upstream when session/token exists; always return structured result."""
    clean = display_name.strip()
    if not clean or len(clean) > 40:
        raise RuntimeError("昵称长度需在 1–40 个字符之间")
    site = "cn" if account.get("site") == "cn" else "global"
    origin = COSMIC_API_SITES[site]["origin"]
    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    synced = False
    note = "已更新本地显示昵称"
    if has_session:
        body = json.dumps({"display_name": clean}).encode("utf-8")
        try:
            resp_data = _open_with_auto_refresh(
                account,
                f"{origin}/api/user/self",
                method="PUT",
                body=body,
                extra_headers={"Content-Type": "application/json"},
                timeout=10,
            )
            if isinstance(resp_data, dict) and resp_data.get("success", True):
                synced = True
                note = "已同步修改 Cosmic 云端昵称"
            else:
                msg = resp_data.get("message") if isinstance(resp_data, dict) else None
                note = f"本地已保存，云端返回：{msg or '未同步'}"
        except Exception as e:
            note = f"本地已保存，云端暂未同步（{str(e)[:60]}）"
    return {"ok": True, "display_name": clean, "cloud_synced": synced, "message": note}


def upload_cosmic_avatar(account: dict[str, Any], img_bytes: bytes, content_type: str = "image/png", filename: str = "avatar.png") -> dict[str, Any]:
    """Best-effort upstream avatar upload to /api/user/avatar with transparent 401 JWT auto-refresh."""
    site = "cn" if account.get("site") == "cn" else "global"
    origin = COSMIC_API_SITES[site]["origin"]
    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    if not has_session:
        return {"cloud_synced": False, "avatar_url": "", "message": "已保存本地头像（一键登录授权后可同步云端）"}
    boundary = f"----CosmicVLLMAvatar{secrets.token_hex(8)}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    try:
        resp_data = _open_with_auto_refresh(
            account,
            f"{origin}/api/user/avatar",
            method="POST",
            body=body,
            extra_headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=15,
        )
        d = resp_data.get("data") if isinstance(resp_data, dict) else {}
        av = str((d or {}).get("avatar_url") or "") if isinstance(d, dict) else ""
        if av.startswith("/"):
            av = f"{origin}{av}"
        return {"cloud_synced": bool(isinstance(resp_data, dict) and resp_data.get("success", True)), "avatar_url": av, "message": "已上传并同步 Cosmic 云端头像"}
    except Exception as e:
        return {"cloud_synced": False, "avatar_url": "", "message": f"已保存本地头像（云端同步稍后重试：{str(e)[:60]}）"}


def bind_cloud_compute_channel(
    relay_origin: str,
    account: dict[str, Any],
    device_id: str,
    machine_name: str,
    dashboard_url: str,
    base_url: str,
    api_key: str,
    models: list[str],
    active_model: str,
    tunnel_id: str,
    gpu_summary: str,
    tunnel_secret: str = "",
    os_info: str = "",
    vram_gb: float = 0.0,
) -> dict[str, Any]:
    site = "cn" if account.get("site") == "cn" else "global"
    body = json.dumps({
        "account_id": account.get("account_id") or account.get("username"),
        "username": account.get("username") or account.get("display_name"),
        "site": site,
        "device_id": device_id,
        "machine_name": machine_name,
        "channel_name": machine_name,
        "dashboard_url": dashboard_url,
        "base_url": base_url,
        "api_key": api_key,
        "models": models,
        "active_model": active_model,
        "tunnel_id": tunnel_id,
        "tunnel_secret": tunnel_secret,
        "gpu_summary": gpu_summary,
        "os_info": os_info,
        "vram_gb": round(float(vram_gb or 0.0), 1),
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.1.0"}
    if tunnel_secret:
        headers["X-Cosmic-Tunnel-Secret"] = tunnel_secret
    origins = resolve_relay_origins(site, relay_origin)
    last_err: Exception | None = None
    for origin in origins:
        req = urllib.request.Request(
            f"{origin.rstrip('/')}/vllm-cloud/bind",
            data=body,
            method="POST",
            headers=headers,
        )
        try:
            with open_url_resilient(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            last_err = e
            continue
    assert last_err is not None
    raise last_err


def unbind_cloud_compute_channel(
    relay_origin: str,
    account_id: str,
    device_id: str,
    tunnel_secret: str = "",
    site: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "account_id": account_id,
        "device_id": device_id,
        "tunnel_secret": tunnel_secret,
    }
    s_key = (site or "").strip().lower()
    if s_key in ("cn", "global"):
        payload["site"] = s_key
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.1.0"}
    if tunnel_secret:
        headers["X-Cosmic-Tunnel-Secret"] = tunnel_secret
    origins = resolve_relay_origins(s_key or None, relay_origin)
    last_err: Exception | None = None
    for origin in origins:
        req = urllib.request.Request(
            f"{origin.rstrip('/')}/vllm-cloud/unbind",
            data=body,
            method="POST",
            headers=headers,
        )
        try:
            with open_url_resilient(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            last_err = e
            continue
    assert last_err is not None
    raise last_err


def fetch_cloud_compute_channels(relay_origin: str, account_id: str, site: str | None = None) -> list[dict[str, Any]]:
    params: dict[str, str] = {"account_id": account_id}
    s_key = (site or "").strip().lower()
    if s_key in ("cn", "global"):
        params["site"] = s_key
    origins = resolve_relay_origins(s_key or None, relay_origin)
    last_err: Exception | None = None
    for origin in origins:
        url = f"{origin.rstrip('/')}/vllm-cloud/channels?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "CosmicVLLM/3.1.0"})
        try:
            with open_url_resilient(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return list(data.get("channels") or [])
        except Exception as e:
            last_err = e
            continue
    assert last_err is not None
    raise last_err
