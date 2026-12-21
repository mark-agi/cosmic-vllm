"""Local import transaction. Do not touch the live Bot until all files validate."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.parse
from contextlib import suppress
from pathlib import Path
from typing import Any

from . import __version__

LOCK = threading.Lock()
INSTANCE = "openai-compat-cosmicvllm-local"


class ImportConflict(Exception):
    """Do not expose config paths, contents or credentials through an API error."""


def verified_remote(status: dict, trusted_origins: list[str]) -> str:
    origin = str(status.get("relay_origin") or "").rstrip("/")
    try:
        url = urllib.parse.urlsplit(origin)
        if (not status.get("connected") or origin not in trusted_origins
                or url.scheme != "https" or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment or url.path
                or "\\" in origin or any(c.isspace() for c in origin)):
            return ""
        _ = url.port
    except ValueError:
        return ""
    tid = str(status.get("tunnel_id") or "")
    if not (tid and len(tid) <= 100 and tid.isascii() and all(c.isalnum() or c in "_-" for c in tid)):
        return ""
    expected = f"{origin}/vllm-tunnel/{tid}/v1"
    return expected if status.get("api_url") in (expected, expected + "/") else ""


def _reject_link(path: Path) -> None:
    if (path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())):
        raise ImportConflict("配置使用链接，请在奇点中手动设置连接。")


def _read(path: Path) -> bytes | None:
    _reject_link(path)
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _object(raw: bytes | None) -> dict:
    if raw is None:
        return {}
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise ImportConflict("奇点配置无法解析，已停止导入。") from exc
    if not isinstance(obj, dict):
        raise ImportConflict("奇点配置格式异常，已停止导入。")
    return obj


def _stage(path: Path, raw: bytes) -> Path:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".factory-import-")
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def _publish(files: dict[Path, dict], before: dict[Path, bytes | None]) -> None:
    staged: dict[Path, Path] = {}
    replaced: list[Path] = []
    pending: dict[Path, bytes] = {}
    try:
        for path, payload in files.items():
            data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode()
            pending[path] = data
            staged[path] = _stage(path, data)
        for path in files:
            if _read(path) != before[path]:
                raise ImportConflict("奇点正在保存配置，请稍后重试。")
            original = before[path]
            if original is not None and original != pending[path]:
                # Private, uniquely named backups even with multiple updates per second.
                backup = _stage(path, original)
                try:
                    os.replace(backup, path.with_name(f"{path.name}.bak.cvllm.{time.time_ns()}"))
                finally:
                    backup.unlink(missing_ok=True)
            if _read(path) != original:
                raise ImportConflict("奇点配置刚刚发生变化，请刷新后重试。")
            os.replace(staged[path], path)
            replaced.append(path)
        if any(_read(path) != pending[path] for path in files):
            raise ImportConflict("奇点配置在导入期间发生变化，请刷新后检查。")
    except BaseException:
        for path in reversed(replaced):
            # Never roll back someone else's newer version.
            with suppress(OSError, ImportConflict):
                if _read(path) == pending[path]:
                    old = before[path]
                    if old is None:
                        path.unlink()
                    else:
                        tmp = _stage(path, old)
                        try:
                            os.replace(tmp, path)
                        finally:
                            tmp.unlink(missing_ok=True)
        raise
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)


def write_bot_config(root: Path, *, base_url: str, api_key: str, models: list[str],
                     active_model: str | None, tunnel_url: str, account: dict[str, Any],
                     site: str, origin: str, host: str) -> dict:
    if not api_key.strip():
        raise ImportConflict("没有可用的连接密钥。")
    ordered = list(dict.fromkeys(m for m in [active_model, *models] if m)) or ["cosmicvllm-local"]
    provider_dir = root / "providers"
    model_dir = provider_dir / "engine-models"
    with LOCK:
        existed = root.is_dir()
        for folder in (root, provider_dir, model_dir):
            _reject_link(folder)
            folder.mkdir(mode=0o700, exist_ok=True)
        provider = provider_dir / "cosmicvllm.json"
        catalog = model_dir / "cosmicvllm.json"
        config = root / "config.json"
        before = {path: _read(path) for path in (provider, catalog, config)}
        cfg = _object(before[config])
        instances = cfg.setdefault("instances", {})
        if not isinstance(instances, dict):
            raise ImportConflict("奇点的连接清单格式异常，已停止导入。")
        instance = instances.get(INSTANCE, {})
        if (not isinstance(instance, dict) or instance.get("driver", "openai-compat") != "openai-compat"
                or not isinstance(instance.get("config", {}), dict)):
            raise ImportConflict("同名连接的类型不同，已保留原配置。")
        if before[provider] is not None:
            owner = _object(before[provider])
            old_actor, new_actor = owner.get("accountId"), account.get("account_id")
            if old_actor and new_actor and (str(old_actor) != str(new_actor) or owner.get("site", site) != site):
                raise ImportConflict("现有连接属于另一个账号或站点，请先在奇点检查原绑定。")
        # Keep non-credential preferences, but never inherit a second key source.
        opts = dict(instance.get("config", {}))
        opts.pop("apiKeyEnv", None)
        managed = ordered[:64]
        opts.update(key=api_key, url=base_url, managedModels=managed)
        instances[INSTANCE] = {
            **instance, "driver": "openai-compat", "displayName": instance.get("displayName") or host,
            "access": "api", "config": opts,
        }
        ident = {"site": site, "accountId": str(account.get("account_id") or "")}
        now_ms = int(time.time() * 1000)
        files = {
            provider: {
                "id": "cosmicvllm", "name": host, "driver": "openai-compat",
                "baseUrl": base_url, "remoteBaseUrl": tunnel_url or base_url,
                "apiKey": api_key, "defaultModel": ordered[0], "models": ordered,
                "siteOrigin": origin, "username": str(account.get("username") or ""),
                "importedBy": f"Cosmic Factory/{__version__}", "updatedAt": now_ms, **ident,
            },
            catalog: {
                "default": ordered[0], "options": [{"id": m, "label": m} for m in ordered],
                "checkedAt": now_ms, "source": "cosmicvllm-local", **ident,
            },
            config: cfg,
        }
        _publish(files, before)
    summary = "已写入奇点配置" if existed else "已为本机奇点创建配置"
    return {
        "ok": True, "cosmic_bots_detected": existed, "config_synced": True, "instance_id": INSTANCE,
        "provider_file": str(provider), "models_file": str(catalog),
        "base_url": base_url, "remote_url": tunnel_url or base_url, "site": site,
        "model_count": len(ordered), "managed_count": len(managed), "default_model": ordered[0],
        "message": f"{summary}，模型列表已登记 {len(managed)} 项。请刷新奇点查看连接。",
    }
