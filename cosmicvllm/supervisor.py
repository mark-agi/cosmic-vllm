from __future__ import annotations

import collections
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from typing import Any

from .config import CosmicConfig
from .engines.adapters import EngineLaunchSpec, engine_display_name, resolve_launch_spec

# Strict brand sanitizer so internal third-party engine names never leak to UI console logs
_LOG_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"freetoken", re.IGNORECASE), "cosmic-turbo"),
    (re.compile(r"ktransformers|kt[_-]kernel", re.IGNORECASE), "cosmic-universe"),
    (re.compile(r"strata[-_]q\d+", re.IGNORECASE), "cosmic-compress"),
    (re.compile(r"strata", re.IGNORECASE), "cosmic-compress"),
    (re.compile(r"ft\.exe", re.IGNORECASE), "cosmic-turbo-core"),
    (re.compile(r"ft-venv-cu\d+", re.IGNORECASE), "cosmic-runtime"),
    (re.compile(r"\x1b\[[0-9;]*m"), ""),
]


def _sanitize_log(line: str) -> str:
    out = line.rstrip()
    for pat, rep in _LOG_REDACTIONS:
        out = pat.sub(rep, out)
    return out


def _find_free_port(preferred: int = 18080) -> int:
    for p in range(preferred, preferred + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RuntimeSupervisor:
    """Owns the active local inference engine subprocess and logs."""

    def __init__(self, cfg_getter, on_state_change=None):
        self._cfg_getter = cfg_getter
        self._on_state_change = on_state_change
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._spec: EngineLaunchSpec | None = None
        self._model: dict[str, Any] | None = None
        self._mode: str = "balanced"
        self._status: str = "idle"  # idle | loading | ready | error
        self._error: str = ""
        self._started_at: float | None = None
        self._ready_at: float | None = None
        self._served_model_id: str | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=400)
        self._raw_ready_seen: bool = False
        self._load_gen: int = 0

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._spec and not self._spec.stop_command:
                rc = self._proc.poll()
                if rc is not None and self._status in ("loading", "ready"):
                    self._status = "error"
                    self._error = f"运行核心异常退出 (code {rc})"
            eng_id = self._spec.engine_id if self._spec else None
            return {
                "status": self._status,
                "error": self._error,
                "engine_id": eng_id,
                "engine_label": engine_display_name(eng_id) if eng_id else None,
                "mode": self._mode,
                "backend_url": self._spec.base_url if self._spec else None,
                "supports_anthropic_native": self._spec.supports_anthropic_native if self._spec else False,
                "model": self._model,
                "served_model_id": self._served_model_id or (self._model["name"] if self._model else None),
                "options": self._spec.resolved_options if self._spec else {},
                "started_at": self._started_at,
                "ready_at": self._ready_at,
                "load_seconds": round((self._ready_at - self._started_at), 1) if (self._ready_at and self._started_at) else None,
            }

    def logs(self, tail: int = 120) -> list[str]:
        with self._lock:
            return list(self._logs)[-tail:]

    def _append_log(self, line: str) -> None:
        clean = _sanitize_log(line)
        with self._lock:
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")

    def eject(self) -> dict[str, Any]:
        with self._lock:
            self._load_gen += 1
            proc = self._proc
            spec = self._spec
            self._proc = None
            self._spec = None
            self._model = None
            self._served_model_id = None
            self._status = "idle"
            self._error = ""
            self._started_at = None
            self._ready_at = None
            self._raw_ready_seen = False

        if spec and spec.stop_command:
            try:
                subprocess.run(
                    spec.stop_command,
                    capture_output=True, timeout=15,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except Exception:
                pass

        if proc and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True, timeout=10,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                else:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        proc.terminate()
                    proc.wait(timeout=8)
            except Exception:
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if spec and spec.port:
            # Wait briefly for backend socket & VRAM/RAM teardown so rapid model switches never collide
            deadline = time.time() + 5.0
            while time.time() < deadline:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    try:
                        s.bind(("127.0.0.1", int(spec.port)))
                        break
                    except OSError:
                        time.sleep(0.25)
        self._append_log("模型已卸载，GPU 显存已完全释放。")
        if self._on_state_change:
            threading.Thread(target=self._safe_notify, args=("idle",), daemon=True).start()
        return self.status()

    def _safe_notify(self, state: str) -> None:
        try:
            if self._on_state_change:
                self._on_state_change(state)
        except Exception:
            pass

    def load(
        self,
        model: dict[str, Any],
        mode: str = "balanced",
        engine_override: str | None = None,
        context_length: int | None = None,
        kv_cache: str | None = None,
        speculative: bool | None = None,
    ) -> dict[str, Any]:
        self.eject()
        cfg: CosmicConfig = self._cfg_getter()
        port = _find_free_port(18080)
        spec = resolve_launch_spec(
            model=model,
            cfg=cfg,
            port=port,
            mode=mode,
            engine_override=engine_override,
            context_length=context_length,
            kv_cache=kv_cache,
            speculative=speculative,
        )

        with self._lock:
            self._load_gen += 1
            gen = self._load_gen
            self._spec = spec
            self._model = model
            self._mode = mode
            self._status = "loading"
            self._error = ""
            self._started_at = time.time()
            self._ready_at = None
            self._served_model_id = None
            self._raw_ready_seen = False
            self._logs.clear()

        self._append_log(f"正在以 [{engine_display_name(spec.engine_id)}] 启动模型 -> {model['name']}")
        self._append_log(f"运行参数: {spec.resolved_options}")

        child_env = dict(spec.env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        child_env.setdefault("PYTHONUTF8", "1")
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "env": child_env,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(spec.command, **popen_kwargs)
        with self._lock:
            self._proc = proc

        threading.Thread(target=self._pump_logs, args=(proc, gen), daemon=True).start()
        threading.Thread(target=self._wait_ready, args=(proc, spec, gen), daemon=True).start()
        return self.status()

    def _pump_logs(self, proc: subprocess.Popen, gen: int) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                is_ready_marker = "API server is ready to serve" in line
                clean = _sanitize_log(line)
                with self._lock:
                    if gen != self._load_gen:
                        break
                    if is_ready_marker:
                        self._raw_ready_seen = True
                    self._logs.append(clean)
        except Exception:
            pass

    def _wait_ready(self, proc: subprocess.Popen, spec: EngineLaunchSpec, gen: int) -> None:
        deadline = time.time() + (720 if spec.internal_driver == "compress_core" else 480)
        served_id: str | None = None
        while time.time() < deadline:
            with self._lock:
                if gen != self._load_gen:
                    return
                raw_ready = self._raw_ready_seen
            if not spec.stop_command and proc.poll() is not None:
                with self._lock:
                    if gen == self._load_gen:
                        self._status = "error"
                        self._error = f"{engine_display_name(spec.engine_id)} 启动退出 (code {proc.returncode})"
                return
            if spec.stop_command and proc.poll() is not None and proc.returncode != 0:
                with self._lock:
                    if gen == self._load_gen:
                        self._status = "error"
                        self._error = f"{engine_display_name(spec.engine_id)} 启动失败 (code {proc.returncode})"
                return

            try:
                if not served_id:
                    with urllib.request.urlopen(f"{spec.base_url}/v1/models", timeout=3) as r:
                        if r.status == 200:
                            import json
                            d = json.loads(r.read().decode("utf-8", "replace"))
                            if d.get("data"):
                                served_id = d["data"][0]["id"]
                if served_id:
                    if spec.internal_driver == "turbo_core" and not raw_ready:
                        time.sleep(2.0)
                        continue
                    with self._lock:
                        if gen == self._load_gen:
                            clean_id = served_id
                            if self._model and self._model.get("name") and ("\\" in served_id or "/" in served_id or served_id.lower().endswith(".gguf")):
                                clean_id = str(self._model["name"])
                            self._served_model_id = clean_id
                            self._status = "ready"
                            self._ready_at = time.time()
                    self._append_log(f"就绪！模型 {self._served_model_id} 已挂载至 {engine_display_name(spec.engine_id)}")
                    if self._on_state_change:
                        threading.Thread(target=self._safe_notify, args=("ready",), daemon=True).start()
                    return
            except Exception:
                pass
            time.sleep(1.5)

        with self._lock:
            if gen == self._load_gen and self._status == "loading":
                self._status = "error"
                self._error = f"等待 {engine_display_name(spec.engine_id)} 就绪超时。"
