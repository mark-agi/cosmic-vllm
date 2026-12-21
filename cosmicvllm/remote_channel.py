"""Opt-in, outbound, same-account control. The relay never receives gateway credentials."""
from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import re
import time
from collections import OrderedDict
from typing import Any

import httpx

from .remote_access import RemoteAccess, check_password

ORIGINS = {"cn": "https://xn--api-o99fw79b.com", "global": "https://cosmicapi.online"}
MODES = {"max_speed": "fast", "balanced": "balanced", "memory_tier": "max"}
OPS = ("summary", "unlock", "lock", "presets", "start", "stop", "ask")
ID = re.compile(r"[0-9a-f]{48}")
CLIENT = re.compile(r"[0-9a-f]{36}")
SLOT = re.compile(r"slot-[0-9a-f]{6}")
CHOICE = re.compile(r"[0-9a-f]{24}")


def identity(cfg) -> str:
    a = cfg.cosmic_account or {}
    user, site = str(a.get("account_id") or ""), a.get("site")
    if not a.get("logged_in") or site not in ORIGINS or not user or not a.get("access_token"):
        return ""
    # A different account or login on this computer must never inherit consent.
    parts = (cfg.device_id, site, user, a.get("session_id"), a.get("logged_in_at"))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def enrollment(cfg) -> tuple | None:
    owner = identity(cfg)
    if not (owner and owner == cfg.channel_owner and cfg.dashboard_password_hash):
        return None
    return owner, cfg.dashboard_pin_version, cfg.channel_epoch


def _multiplex() -> bool:
    """Allow older desktop runtimes to continue with HTTP/1.1."""
    try:
        import h2.connection  # noqa: F401
    except ImportError:
        return False
    return True


class DeviceChannel:
    def __init__(self, store, auth: RemoteAccess, app, renew, *, transport=None):
        self.store, self.auth, self.app, self.renew = store, auth, app, renew
        self.transport = transport
        self.active = None
        self.online_id = ""
        self.reason = ""
        self._sessions: OrderedDict[str, str] = OrderedDict()
        self._worker: asyncio.Task | None = None
        self._retiring: set[asyncio.Task] = set()
        self._unconfirmed_until = 0.0
        self._seen: OrderedDict[str, None] = OrderedDict()

    def status(self) -> dict:
        cfg = self.store.config
        scope = enrollment(cfg)
        site = (cfg.cosmic_account or {}).get("site")
        return {"enabled": scope is not None,
                "disconnecting": bool(self._retiring),
                "disconnect_unconfirmed": time.monotonic() < self._unconfirmed_until,
                "ready": bool(identity(cfg) and cfg.dashboard_password_hash),
                "online": bool(self.online_id and scope and self.active == scope),
                "reason": self.reason if scope else "",
                "url": ORIGINS.get(site, "") + "/channel/" if site in ORIGINS else ""}

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="factory-owner-channel")

    def revoke(self):
        # This also runs in FastAPI's worker pool during password/owner changes.
        with self.auth.change:
            self.active = None
            self.online_id = ""
            self.reason = ""
            for token in self._sessions.values():
                self.auth.revoke(token)
            self._sessions.clear()

    def _retired(self, task):
        self._retiring.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._unconfirmed_until = time.monotonic() + 55

    async def close(self, *, grace: float | None = None):
        # Local access ends before the first await. Cancelling a long poll
        # can discard the only TLS connection, so a slow close acknowledgement
        # must not keep the settings UI or the next sign-in waiting.
        self.revoke()
        worker, self._worker = self._worker, None
        if worker is not None:
            self._retiring.add(worker)
            worker.add_done_callback(self._retired)
            worker.cancel()
        pending = set(self._retiring)
        if pending:
            await asyncio.wait(pending, timeout=grace)

    async def _withdraw(self, client, scope, before, reg):
        # A refresh may have replaced the access token during the session.
        # Never borrow credentials from another account, login or site.
        cfg = self.store.config
        account = dict(cfg.cosmic_account or {})
        same_login = all(account.get(k) == before.get(k)
                         for k in ("site", "account_id", "session_id", "logged_in_at"))
        original = account.get("logged_in") and same_login and identity(cfg) == scope[0]
        token = (account.get("access_token") if original else None) or before["access_token"]
        # A connect failure happens before the request can be transmitted.
        # Permit a single new connection only for this registration's removal.
        # Never re-submit a model operation or replay a credential challenge.
        cutoff = time.monotonic() + 35
        try:
            for attempt in range(2):
                try:
                    response = await asyncio.wait_for(client.post(
                        ORIGINS[before["site"]] + "/api/remote/v1/close", json=reg,
                        headers={"Authorization": "Bearer " + token},
                        timeout=httpx.Timeout(8, connect=28, write=5, pool=3)),
                        max(0.01, cutoff-time.monotonic()))
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if attempt or time.monotonic()+1 >= cutoff:
                        raise
                    await asyncio.sleep(0.2)
                    continue
                if response.status_code == 200 and isinstance(response.json(), dict):
                    return
                break
        except (httpx.HTTPError, OSError, TimeoutError, ValueError):
            pass
        except asyncio.CancelledError:
            self._unconfirmed_until = time.monotonic() + 55
            raise
        # A disconnected worker cannot execute commands. A stale list entry
        # may still be visible until the relay's presence lease expires.
        self._unconfirmed_until = time.monotonic() + 55

    def _current(self, scope) -> bool:
        return bool(scope and enrollment(self.store.config) == scope and self.active == scope)

    async def _post(self, client, scope, op, payload):
        if not self._current(scope):
            raise PermissionError
        account = dict(self.store.config.cosmic_account or {})
        url = ORIGINS[account["site"]] + "/api/remote/v1/" + op
        for attempt in range(2):
            if not self._current(scope):
                raise PermissionError
            # A fresh connection may require a slow TLS handshake. Registration
            # precedes the dispatch window. Keep commands on the shorter budget,
            # never retry a timed-out mutation and cancel immediately on logout.
            budget = httpx.Timeout(30, connect=30 if op == "open" else 8, write=8, pool=6)
            reply = await client.post(url, json=payload, timeout=budget,
                headers={"Authorization": "Bearer " + account["access_token"]})
            if reply.status_code == 401 and attempt == 0:
                if not self._current(scope):
                    raise PermissionError
                if not await asyncio.to_thread(self.renew, account) or not self._current(scope):
                    raise PermissionError
                account = dict(self.store.config.cosmic_account or {})
                continue
            reply.raise_for_status()
            if not self._current(scope) or len(reply.content) > 65536:
                raise PermissionError
            data = reply.json()
            if not isinstance(data, dict):
                raise ValueError
            return data
        raise PermissionError

    async def _run(self):
        limits = httpx.Limits(max_connections=2, max_keepalive_connections=1, keepalive_expiry=45)
        # Closing a single HTTP/2 stream does not require another TLS handshake.
        # A relay or runtime without HTTP/2 support continues over HTTP/1.1.
        async with httpx.AsyncClient(limits=limits, trust_env=False, http2=_multiplex(),
                                     follow_redirects=False, transport=self.transport) as client:
            pause = 1
            while self._worker is asyncio.current_task():
                scope = enrollment(self.store.config)
                if not scope:
                    self.revoke()
                    await asyncio.sleep(1)
                    continue
                self.active = scope
                cfg = self.store.config
                reg = {}
                before = dict(cfg.cosmic_account or {})
                try:
                    opened = await self._post(client, scope, "open", {
                        "kind": "factory", "name": cfg.channel_label or "Cosmic Factory",
                        "os": {"Darwin": "mac", "Windows": "windows"}.get(platform.system(), "linux"),
                        "ops": list(OPS)})
                    if not all(ID.fullmatch(str(opened.get(key, ""))) for key in ("id", "key")):
                        raise ValueError
                    reg = {k: opened[k] for k in ("id", "key")}
                    self.online_id, self.reason = reg["id"], ""
                    while self._current(scope):
                        doc = await self._post(client, scope, "next", reg)
                        pause = 1
                        work = doc["work"]
                        if work is None:
                            continue
                        if not isinstance(work, dict) or not ID.fullmatch(str(work.get("id", ""))):
                            raise ValueError
                        status, data = await self.handle(scope, work)
                        if self._current(scope):
                            await self._post(client, scope, "complete",
                                {**reg, "job": work["id"], "status": status, "result": data})
                        del work, doc
                except PermissionError:
                    self.reason = "sign_in"
                except httpx.HTTPStatusError as exc:
                    self.reason = "unavailable" if exc.response.status_code in (404, 410) else "connection"
                except Exception:
                    # Never log auth headers, server text, model output or unlock input.
                    self.reason = "connection"
                finally:
                    if self._worker is asyncio.current_task():
                        reason = self.reason
                        self.revoke()
                        if enrollment(self.store.config) == scope:
                            self.reason = reason
                    if reg:
                        await self._withdraw(client, scope, before, reg)
                if self._worker is asyncio.current_task() and enrollment(self.store.config) == scope:
                    await asyncio.sleep(pause)
                    pause = min(60, pause * 2)

    def _grant(self, scope, actor: str, password: str) -> str:
        with self.auth.change:
            if not self._current(scope):
                return "denied"
            digest = self.store.config.dashboard_password_hash
            code = self.auth.attempt("channel:"+actor, lambda: check_password(password, digest))
            if code != 200:
                return "busy" if code == 429 else "denied"
            if not self._current(scope):
                return "denied"
            key = self.auth.issue(("channel", scope, actor), self._sessions.get(actor, ""))
            self._sessions[actor] = key
            while len(self._sessions) > 64:
                self.auth.revoke(self._sessions.popitem(last=False)[1])
            return "done"

    async def handle(self, scope, item: dict) -> tuple[str, dict]:
        actor, op = str(item.get("client", "")), item.get("op")
        job, deadline = str(item.get("id", "")), item.get("deadline")
        if (not self._current(scope) or op not in OPS or not CLIENT.fullmatch(actor)
                or not ID.fullmatch(job) or job in self._seen or type(deadline) is not int
                or not 0 < deadline - time.time() <= 780):
            return "denied", {}
        self._seen[job] = None
        while len(self._seen) > 4096:
            self._seen.popitem(last=False)
        params = item.pop("args", None)
        if not isinstance(params, dict) or not all(isinstance(v,str) for v in params.values()):
            return "denied", {}
        if op == "lock":
            if params:
                return "denied", {}
            with self.auth.change:
                self.auth.revoke(self._sessions.pop(actor, ""))
            return "done", {}
        if op == "unlock":
            password = params.pop("password", "")
            if params or not 12 <= len(password) <= 128:
                return "denied", {}
            return await asyncio.to_thread(self._grant, scope, actor, password), {}
        with self.auth.change:
            token = self._sessions.get(actor, "")
            binding = ("channel", scope, actor)
            if not self._current(scope) or not self.auth.check(token, binding, touch=op not in {"summary", "presets"}):
                return "locked", {}
        try:
            result = await asyncio.wait_for(self.invoke(op, params), min(675, max(1, deadline-time.time()-1)))
            if not self._current(scope):
                return "denied", {}
            if not self.auth.check(token, binding, touch=False):
                return "locked", {}
            return "done", result
        except (ValueError, KeyError, TypeError):
            return "denied", {}
        except httpx.HTTPStatusError as exc:
            return ("busy" if exc.response.status_code == 409 else "failed"), {}
        except Exception:
            return "failed", {}

    async def invoke(self, op: str, args: dict) -> dict:
        # In-process, fixed endpoints only. No proxy, arbitrary headers, file paths,
        # external URLs, or generic pass-through of requests or responses.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url="http://127.0.0.1", trust_env=False) as c:
            async def read(route):
                return (await c.get(route)).raise_for_status().json()
            if op == "summary" and not args:
                return await read("/api/dashboard/summary")
            if op == "presets" and not args:
                choices = (await read("/api/runtime/presets"))["choices"]
                return {"choices": [{**{k: v.get(k) for k in ("choice_id","label","name","params",
                         "size_gib","device","context_length","cpu","compatibility")}, "mode": MODES[v["mode"]]}
                        for v in choices if v["mode"] in MODES]}
            if op == "start" and set(args) == {"mode", "choice_id", "confirm_cpu"}:
                if not CHOICE.fullmatch(args["choice_id"]) or args["confirm_cpu"] not in ("yes","no"):
                    raise ValueError
                choices = (await read("/api/runtime/presets"))["choices"]
                if not any(v["choice_id"] == args["choice_id"] and MODES.get(v["mode"]) == args["mode"] for v in choices):
                    raise ValueError
                (await c.post("/api/runtime/start",json={"choice_id":args["choice_id"],
                                "confirm_cpu": args["confirm_cpu"]=="yes"})).raise_for_status()
                return await read("/api/dashboard/summary")
            if op == "stop" and set(args) == {"slot"} and SLOT.fullmatch(args["slot"]):
                # Shared validation with the authenticated remote dashboard.
                (await c.post("/api/companion/eject",json={"slot_id":args["slot"]})).raise_for_status()
                return await read("/api/dashboard/summary")
            if op == "ask" and set(args) == {"text"} and 0 < len(args["text"].strip()) <= 8192:
                snapshot = await read("/api/dashboard/summary")
                slots = snapshot["runtime"].get("slots", [])
                slot = next((x for x in slots if x["status"]=="ready" and x.get("is_primary")),None)
                if not slot or not slot.get("served_model_id"):
                    raise ValueError
                auth = self.store.config.api_key or ""
                headers = {"x-cosmic-slot":slot["slot_id"]}
                if auth:
                    headers["authorization"] = "Bearer " + auth
                response = (await c.post("/v1/chat/completions",headers=headers,json={
                    "model":slot["served_model_id"],"max_tokens":1024,"stream":False,
                    "messages":[{"role":"user","content":args["text"]}]
                })).raise_for_status().json()
                reply = response["choices"][0]["message"]["content"]
                if not isinstance(reply,str) or not reply.strip():
                    raise ValueError
                return {"text":reply[:32000]}
        raise ValueError
