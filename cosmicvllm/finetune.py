from __future__ import annotations

import os
import platform
import signal
import subprocess
import threading
import time
import venv
from pathlib import Path
from typing import Any

from .config import IS_WINDOWS, default_data_dir
from .hardware import get_hardware_snapshot, parse_driver_num

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"


class LlamaFactoryManager:
    """Manages an isolated LLaMA-Factory installation and local Gradio WebUI subprocess."""

    def __init__(self, data_dir: Path | None = None):
        self.base_dir = data_dir or default_data_dir()
        self.venv_dir = self.base_dir / "runtimes" / "llamafactory"
        self.work_dir = self.base_dir / "finetune"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._port: int = 7860
        self._installing: bool = False
        self._install_progress: int = 0
        self._status: str = "idle"  # idle | installing | starting | running | error
        self._error: str = ""
        self._install_logs: list[str] = []
        self._runtime_logs: list[str] = []

    def _py_bin(self) -> Path:
        if IS_WINDOWS:
            return self.venv_dir / "Scripts" / "python.exe"
        p3 = self.venv_dir / "bin" / "python3"
        return p3 if p3.exists() else (self.venv_dir / "bin" / "python")

    def _cli_bin(self) -> Path:
        if IS_WINDOWS:
            return self.venv_dir / "Scripts" / "llamafactory-cli.exe"
        return self.venv_dir / "bin" / "llamafactory-cli"

    def is_installed(self) -> bool:
        return self._py_bin().is_file() and (
            self._cli_bin().is_file() or (self.venv_dir / ("Lib" if IS_WINDOWS else "lib")).exists()
        ) and self._has_module()

    def _has_module(self) -> bool:
        py = self._py_bin()
        if not py.is_file():
            return False
        site_roots = [
            self.venv_dir / "Lib" / "site-packages" / "llamafactory",
            *(self.venv_dir / "lib").glob("python*/site-packages/llamafactory"),
        ]
        return any(p.is_dir() for p in site_roots)

    def _append_install_log(self, msg: str) -> None:
        with self._lock:
            self._install_logs.append(f"[{time.strftime('%H:%M:%S')}] {msg.rstrip()}")
            self._install_logs = self._install_logs[-120:]

    def _append_runtime_log(self, msg: str) -> None:
        with self._lock:
            self._runtime_logs.append(f"[{time.strftime('%H:%M:%S')}] {msg.rstrip()}")
            self._runtime_logs = self._runtime_logs[-120:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            installed = self.is_installed()
            running = False
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is None:
                    running = self._status == "running"
                else:
                    if self._status in ("starting", "running"):
                        self._status = "error"
                        self._error = f"LLaMA-Factory 进程已退出 (code {rc})"
                    self._proc = None
            return {
                "installed": installed,
                "installing": self._installing,
                "install_progress": self._install_progress,
                "running": running,
                "status": "installing" if self._installing else self._status,
                "port": self._port,
                "url_path": "/finetune-ui/",
                "error": self._error,
                "venv_dir": str(self.venv_dir),
                "work_dir": str(self.work_dir),
                "install_logs": list(self._install_logs[-40:]),
                "runtime_logs": list(self._runtime_logs[-40:]),
            }

    def install(self) -> dict[str, Any]:
        with self._lock:
            if self._installing:
                return {"ok": True, "already_running": True, "status": self.status()}
            self._installing = True
            self._install_progress = 5
            self._status = "installing"
            self._error = ""
            self._install_logs.clear()

        threading.Thread(target=self._install_worker, name="llamafactory-install", daemon=True).start()
        return {"ok": True, "status": self.status()}

    def _run_step(self, cmd: list[str], label: str) -> None:
        self._append_install_log(f"执行: {label}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                self._append_install_log(s[:220])
        rc = proc.wait(timeout=1800)
        if rc != 0:
            raise RuntimeError(f"{label} 失败 (exit {rc})")

    def _install_worker(self) -> None:
        try:
            self.venv_dir.parent.mkdir(parents=True, exist_ok=True)
            if not self._py_bin().is_file():
                self._append_install_log(f"创建独立 Python 微调环境: {self.venv_dir}")
                venv.create(str(self.venv_dir), with_pip=True)
            py = str(self._py_bin())
            self._install_progress = 18

            self._run_step([py, "-m", "pip", "install", "--upgrade", "pip", "-i", TSINGHUA_PYPI], "升级 pip")
            self._install_progress = 32

            hw = get_hardware_snapshot()
            drv = parse_driver_num(hw.get("driver_version"))
            # Match CUDA 12.1 wheel for Driver 535.x on Ubuntu; CUDA 12.4 for newer drivers
            if drv > 0 and drv < 550.0:
                torch_idx = "https://download.pytorch.org/whl/cu121"
                cuda_note = "CUDA 12.1 (适配 Driver 535+)"
            elif drv >= 550.0:
                torch_idx = "https://download.pytorch.org/whl/cu124"
                cuda_note = "CUDA 12.4 (适配 Driver 550+)"
            else:
                torch_idx = TSINGHUA_PYPI
                cuda_note = "CPU / 通用 PyTorch"

            self._append_install_log(f"安装 PyTorch ({cuda_note}) ...")
            self._run_step(
                [py, "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", torch_idx],
                f"安装 PyTorch {cuda_note}",
            )
            self._install_progress = 68

            self._append_install_log("正在从清华镜像源安装 LLaMA-Factory WebUI 组件...")
            self._run_step(
                [py, "-m", "pip", "install", "llamafactory>=0.9.2,<0.10", "-i", TSINGHUA_PYPI],
                "安装微调训练引擎",
            )
            with self._lock:
                self._install_progress = 100
                self._installing = False
                self._status = "idle"
                self._append_install_log("LLaMA-Factory 安装完成，可以点击「启动微调 WebUI」立即开始微调！")
        except Exception as e:
            with self._lock:
                self._installing = False
                self._install_progress = 0
                self._status = "error"
                self._error = str(e)
                self._append_install_log(f"安装中断: {e}")

    def start(self, port: int = 7860) -> dict[str, Any]:
        with self._lock:
            if not self.is_installed():
                raise RuntimeError("LLaMA-Factory 尚未安装，请先点击「一键安装 LLaMA-Factory」。")
            if self._proc is not None and self._proc.poll() is None and self._status == "running":
                return self.status()
            self._port = int(port)
            self._status = "starting"
            self._error = ""
            self._runtime_logs.clear()

        py = str(self._py_bin())
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["GRADIO_SERVER_NAME"] = "127.0.0.1"
        env["GRADIO_SERVER_PORT"] = str(self._port)
        env["USE_MODELSCOPE_HUB"] = "1"
        env["GRADIO_ANALYTICS_ENABLED"] = "False"

        cmd = [py, "-m", "llamafactory.cli", "webui"]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.work_dir),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
        }
        if IS_WINDOWS:
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        self._append_runtime_log(f"正在端口 {self._port} 启动 LLaMA-Factory WebUI ...")
        proc = subprocess.Popen(cmd, **popen_kwargs)
        with self._lock:
            self._proc = proc

        threading.Thread(target=self._pump_runtime_logs, args=(proc,), daemon=True).start()
        threading.Thread(target=self._wait_webui, args=(proc, self._port), daemon=True).start()
        return self.status()

    def _pump_runtime_logs(self, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                self._append_runtime_log(line[:240])
        except Exception:
            pass

    def _wait_webui(self, proc: subprocess.Popen, port: int) -> None:
        import urllib.request

        deadline = time.time() + 90
        while time.time() < deadline:
            if proc.poll() is not None:
                with self._lock:
                    if self._proc is proc:
                        self._status = "error"
                        self._error = f"LLaMA-Factory 启动失败 (exit {proc.returncode})"
                return
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    if r.status < 500:
                        with self._lock:
                            if self._proc is proc:
                                self._status = "running"
                        self._append_runtime_log("LLaMA-Factory WebUI 已就绪，可以直接在工作台使用！")
                        return
            except Exception:
                pass
            time.sleep(1.0)
        with self._lock:
            if self._proc is proc and self._status == "starting":
                self._status = "error"
                self._error = "等待 LLaMA-Factory WebUI 响应超时"

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._status = "idle"
            self._error = ""
        if proc and proc.poll() is None:
            try:
                if IS_WINDOWS:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._append_runtime_log("LLaMA-Factory WebUI 已停止。")
        return self.status()
