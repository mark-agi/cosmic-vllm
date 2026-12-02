from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import platform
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
from pathlib import Path
from typing import Any, Callable

import httpx

from .downloads import open_url_resilient

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("223.5.5.5", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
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
            f"User-Agent: CosmicVLLM/3.0.0\r\n"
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
    ):
        self._get_config = get_config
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
            "error": "",
            "connected_at": None,
            "requests_proxied": 0,
        }

    def status(self) -> dict[str, Any]:
        cfg = self._get_config()
        lan_ips = get_lan_ips()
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
        st["relay_origin"] = cfg.tunnel_public_origin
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
                ws_url = f"{cfg.tunnel_relay_ws}?{qs}"
                client = _MinimalWSSClient(ws_url)
                ping_task: asyncio.Task | None = None
                try:
                    await client.connect(timeout=15.0)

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
                            with self._lock:
                                self._state["connected"] = True
                                self._state["status"] = "online"
                                self._state["tunnel_id"] = tid
                                self._state["dashboard_url"] = str(msg.get("dashboard_url") or "")
                                self._state["api_url"] = str(msg.get("api_url") or "")
                                self._state["anthropic_url"] = str(msg.get("anthropic_url") or "")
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
    site_origin = str(acc.get("origin") or COSMIC_API_SITES.get(site, COSMIC_API_SITES["cn"])["origin"])
    site_cn = "中国站 · 牛来API" if site == "cn" else "国际站 · cosmicapi.cn"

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
        "importedBy": "CosmicVLLM/3.0.0",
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
    "global": {"label": "东京国际站 (cosmicapi.cn)", "origin": "https://cosmicapi.cn"},
    "cn": {"label": "中国广州站 (牛来API)", "origin": "https://xn--api-o99fw79b.com"},
}

_PENDING_OAUTH: dict[str, dict[str, Any]] = {}
_PREFERRED_SITE_CACHE: dict[str, Any] = {"ts": 0.0, "site": "cn"}


def detect_preferred_site(force: bool = False) -> str:
    """Detect whether the host can reach cosmicapi.cn directly; fallback cleanly to CN site when geo-restricted."""
    now = time.time()
    if not force and (now - _PREFERRED_SITE_CACHE["ts"]) < 120:
        return str(_PREFERRED_SITE_CACHE["site"])
    site = "cn"
    try:
        req = urllib.request.Request(
            f"{COSMIC_API_SITES['global']['origin']}/api/status",
            headers={"User-Agent": "CosmicVLLM/3.0.0"},
        )
        with open_url_resilient(req, timeout=4) as resp:
            ct = (resp.headers.get("content-type") or "").lower()
            if resp.status == 200 and "json" in ct:
                site = "global"
    except Exception:
        site = "cn"
    _PREFERRED_SITE_CACHE["ts"] = now
    _PREFERRED_SITE_CACHE["site"] = site
    return site


def _friendly_upstream_error(raw_text: str, status_code: int, site_key: str) -> str:
    txt = (raw_text or "").strip()
    low = txt.lower()
    if "地区暂不支持访问" in txt or (low.startswith("<!doctype") or low.startswith("<html")):
        if site_key == "global":
            return "当前主机所在地区暂不支持直连国际站 (cosmicapi.cn)，请点击上方切换至「🇨🇳 中国站 (牛来API)」登录。"
        return f"Cosmic 认证服务暂时返回异常页面 (HTTP {status_code})，请稍后重试。"
    if "username or password is incorrect" in low or "invalid phone or password" in low:
        return "Cosmic 账号或密码错误，请检查站点选择（中国站 / 国际站）与凭据后重试。"
    return txt or f"认证服务请求失败 (HTTP {status_code})"


def start_cosmicapi_oauth(site: str, gateway_port: int) -> dict[str, Any]:
    s_key = "cn" if site == "cn" else "global"
    origin = COSMIC_API_SITES[s_key]["origin"]
    verifier = base64.urlsafe_b64encode(os.urandom(48)).decode("ascii").rstrip("=")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    redirect_uri = f"http://127.0.0.1:{gateway_port}/callback"

    payload = json.dumps({
        "redirect_uri": redirect_uri,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{origin}/api/desktop-auth/start",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.0.0"},
    )
    try:
        with open_url_resilient(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if raw.lstrip().startswith("<"):
                raise RuntimeError(_friendly_upstream_error(raw, resp.status, s_key))
            data = json.loads(raw)
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        raise RuntimeError(_friendly_upstream_error(raw, he.code, s_key))
    if not data.get("success") or not (data.get("data") or {}).get("auth_url"):
        raise RuntimeError(_friendly_upstream_error(str(data.get("message") or ""), 400, s_key))
    d = data["data"]
    state = str(d["state"])
    _PENDING_OAUTH[state] = {
        "site": s_key,
        "origin": origin,
        "verifier": verifier,
        "redirect_uri": redirect_uri,
        "created_at": time.time(),
    }
    return {"auth_url": d["auth_url"], "state": state, "site": s_key, "origin": origin}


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
    flow = _PENDING_OAUTH.pop(state, None)
    if not flow:
        raise RuntimeError("授权会话已过期，请重新点击登录 CosmicAPI。")
    origin = flow["origin"]
    payload = json.dumps({
        "code": code,
        "state": state,
        "redirect_uri": flow["redirect_uri"],
        "code_verifier": flow["verifier"],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{origin}/api/desktop-auth/exchange",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.0.0"},
    )
    with open_url_resilient(req, timeout=15) as resp:
        session_cookie = _extract_set_cookies(resp)
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not data.get("success"):
        raise RuntimeError(data.get("message") or "CosmicAPI 授权码兑换失败")
    d = data.get("data") or {}
    user = d.get("user") or d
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
            headers={"User-Agent": "CosmicVLLM/3.0.0"},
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
    captured_cookies: list[str] = []

    def _post_json(path: str, body_dict: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(
            f"{origin}{path}",
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.0.0"},
        )
        try:
            with open_url_resilient(req, timeout=15) as resp:
                hdrs = getattr(resp, "headers", None)
                if hdrs is not None and hasattr(hdrs, "get_all"):
                    for sc in hdrs.get_all("Set-Cookie") or []:
                        kv = sc.split(";", 1)[0].strip()
                        if kv:
                            captured_cookies.append(kv)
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
        "session_cookie": "; ".join(captured_cookies),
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
            headers={"Authorization": f"Bearer {tok}", "User-Agent": "CosmicVLLM/3.0.0"},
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
    headers = {"User-Agent": "CosmicVLLM/3.0.0", "Accept": "application/json"}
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
    origin = str(account.get("origin") or COSMIC_API_SITES[site]["origin"]).rstrip("/")
    hdrs = {
        "User-Agent": "CosmicVLLM/3.0.0",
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
    origin = str(account.get("origin") or COSMIC_API_SITES[site]["origin"]).rstrip("/")
    currency = "¥" if site == "cn" else "$"
    quota_per_unit = 500000.0
    wallet_url = f"{origin}/wallet"

    # 1. Fetch site status for quota_per_unit / currency
    try:
        st_req = urllib.request.Request(f"{origin}/api/status", headers={"User-Agent": "CosmicVLLM/3.0.0"})
        with open_url_resilient(st_req, timeout=6) as r:
            st_json = json.loads(r.read().decode("utf-8", errors="replace"))
        st_d = st_json.get("data") if isinstance(st_json, dict) else {}
        if isinstance(st_d, dict):
            if float(st_d.get("quota_per_unit") or 0) > 0:
                quota_per_unit = float(st_d["quota_per_unit"])
            if st_d.get("currency_symbol"):
                currency = str(st_d["currency_symbol"])
    except Exception:
        pass

    cached_q = account.get("cached_quota")
    cached_uq = account.get("cached_used_quota")
    result: dict[str, Any] = {
        "site": site,
        "site_label": COSMIC_API_SITES[site]["label"],
        "origin": origin,
        "wallet_url": wallet_url,
        "currency": currency,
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
        "balance_amount": round(float(cached_q) / quota_per_unit, 2) if cached_q is not None else None,
        "used_amount": round(float(cached_uq) / quota_per_unit, 2) if cached_uq is not None else None,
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
                result["balance_amount"] = round(q_val / quota_per_unit, 2)
                account["cached_quota"] = int(q_val)
            if u_d.get("used_quota") is not None:
                uq_val = float(u_d["used_quota"])
                result["used_quota"] = int(uq_val)
                result["used_amount"] = round(uq_val / quota_per_unit, 2)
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
    origin = str(account.get("origin") or COSMIC_API_SITES[site]["origin"]).rstrip("/")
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
    origin = str(account.get("origin") or COSMIC_API_SITES[site]["origin"]).rstrip("/")
    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    synced = False
    note = "已更新本地显示昵称"
    if has_session:
        hdrs = _auth_headers_for_account(account)
        hdrs["Content-Type"] = "application/json"
        body = json.dumps({"display_name": clean}).encode("utf-8")
        try:
            req = urllib.request.Request(f"{origin}/api/user/self", data=body, method="PUT", headers=hdrs)
            with open_url_resilient(req, timeout=10) as r:
                resp_data = json.loads(r.read().decode("utf-8", errors="replace"))
            if resp_data.get("success", True):
                synced = True
                note = "已同步修改 Cosmic 云端昵称"
            else:
                note = f"本地已保存，云端返回：{resp_data.get('message') or '未同步'}"
        except Exception as e:
            note = f"本地已保存，云端暂未同步（{str(e)[:60]}）"
    return {"ok": True, "display_name": clean, "cloud_synced": synced, "message": note}


def upload_cosmic_avatar(account: dict[str, Any], img_bytes: bytes, content_type: str = "image/png", filename: str = "avatar.png") -> dict[str, Any]:
    """Best-effort upstream avatar upload to /api/user/avatar."""
    site = "cn" if account.get("site") == "cn" else "global"
    origin = str(account.get("origin") or COSMIC_API_SITES[site]["origin"]).rstrip("/")
    has_session = bool(str(account.get("access_token") or "").strip() or str(account.get("session_cookie") or "").strip())
    if not has_session:
        return {"cloud_synced": False, "avatar_url": "", "message": "已保存本地头像（一键登录授权后可同步云端）"}
    boundary = f"----CosmicVLLMAvatar{secrets.token_hex(8)}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    hdrs = _auth_headers_for_account(account)
    hdrs["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    try:
        req = urllib.request.Request(f"{origin}/api/user/avatar", data=body, method="POST", headers=hdrs)
        with open_url_resilient(req, timeout=15) as r:
            resp_data = json.loads(r.read().decode("utf-8", errors="replace"))
        d = resp_data.get("data") if isinstance(resp_data, dict) else {}
        av = str((d or {}).get("avatar_url") or "") if isinstance(d, dict) else ""
        if av.startswith("/"):
            av = f"{origin}{av}"
        return {"cloud_synced": bool(resp_data.get("success", True)), "avatar_url": av, "message": "已上传并同步 Cosmic 云端头像"}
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
    body = json.dumps({
        "account_id": account.get("account_id") or account.get("username"),
        "username": account.get("username") or account.get("display_name"),
        "site": account.get("site") or "global",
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
    headers = {"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.0.0"}
    if tunnel_secret:
        headers["X-Cosmic-Tunnel-Secret"] = tunnel_secret
    req = urllib.request.Request(
        f"{relay_origin.rstrip('/')}/vllm-cloud/bind",
        data=body,
        method="POST",
        headers=headers,
    )
    with open_url_resilient(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def unbind_cloud_compute_channel(
    relay_origin: str,
    account_id: str,
    device_id: str,
    tunnel_secret: str = "",
) -> dict[str, Any]:
    body = json.dumps({
        "account_id": account_id,
        "device_id": device_id,
        "tunnel_secret": tunnel_secret,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "CosmicVLLM/3.0.0"}
    if tunnel_secret:
        headers["X-Cosmic-Tunnel-Secret"] = tunnel_secret
    req = urllib.request.Request(
        f"{relay_origin.rstrip('/')}/vllm-cloud/unbind",
        data=body,
        method="POST",
        headers=headers,
    )
    with open_url_resilient(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_cloud_compute_channels(relay_origin: str, account_id: str, site: str | None = None) -> list[dict[str, Any]]:
    params: dict[str, str] = {"account_id": account_id}
    if site in ("cn", "global"):
        params["site"] = site
    url = f"{relay_origin.rstrip('/')}/vllm-cloud/channels?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "CosmicVLLM/3.0.0"})
    with open_url_resilient(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return list(data.get("channels") or [])
