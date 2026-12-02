from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import venv
from pathlib import Path
from typing import Any

from .config import IS_WINDOWS, default_data_dir
from .hardware import get_hardware_snapshot, parse_driver_num

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"


def _pick_venv_dir(base_dir: Path) -> Path:
    default_dir = base_dir / "runtimes" / "llamafactory"
    if (default_dir / ("Scripts" if IS_WINDOWS else "bin")).exists():
        return default_dir
    if IS_WINDOWS:
        # Check if already placed on another drive
        for letter in "DEFGHIJK":
            alt = Path(f"{letter}:\\cosmicvllm-runtimes\\llamafactory")
            if (alt / "Scripts" / "python.exe").is_file():
                return alt
        # If default drive has < 10 GiB free, pick largest fixed drive with >= 15 GiB free
        try:
            free_gb = shutil.disk_usage(str(base_dir)).free / (1024 ** 3)
            if free_gb < 10.0:
                best: tuple[float, Path] | None = None
                for letter in "DEFGHIJK":
                    root = Path(f"{letter}:\\")
                    if root.exists():
                        try:
                            fg = shutil.disk_usage(str(root)).free / (1024 ** 3)
                            if fg >= 15.0 and (best is None or fg > best[0]):
                                best = (fg, root / "cosmicvllm-runtimes" / "llamafactory")
                        except OSError:
                            continue
                if best is not None:
                    return best[1]
        except OSError:
            pass
    return default_dir


def _is_transient_appimage_python(path_str: str) -> bool:
    low = (path_str or "").replace("\\", "/").lower()
    return "/.mount_" in low or "/tmp/.mount" in low


def _find_compatible_python() -> list[str] | None:
    """Return a persistent Python 3.10-3.12 command list suitable for PyTorch CUDA wheels & LLaMA-Factory."""
    if (3, 10) <= sys.version_info[:2] <= (3, 12) and not _is_transient_appimage_python(sys.executable):
        return [sys.executable]
    candidates: list[list[str]] = []
    if IS_WINDOWS:
        for ver in ("-3.12", "-3.11", "-3.10"):
            if shutil.which("py"):
                candidates.append(["py", ver])
        for cfg_p in (Path(r"F:\ft-venv-cu130\pyvenv.cfg"),):
            if cfg_p.is_file():
                try:
                    for line in cfg_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.lower().startswith("home"):
                            home_dir = Path(line.split("=", 1)[1].strip())
                            exe = home_dir / "python.exe"
                            if exe.is_file():
                                candidates.append([str(exe)])
                except Exception:
                    pass
        for root in (
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Python",
            Path(r"C:\Program Files"),
            Path(r"C:\\"),
        ):
            if root.is_dir():
                for tag in ("Python312", "Python311", "Python310", "pythoncore-3.12-64", "pythoncore-3.11-64"):
                    exe = root / tag / "python.exe"
                    if exe.is_file():
                        candidates.append([str(exe)])
    else:
        for name in ("python3.12", "python3.11", "python3.10", "/usr/bin/python3"):
            p = name if os.path.isfile(name) else shutil.which(name)
            if p and not _is_transient_appimage_python(p):
                candidates.append([p])

    for cmd in candidates:
        try:
            out = subprocess.check_output(
                [*cmd, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            ).strip()
            parts = out.split()
            if len(parts) == 2 and (3, 10) <= (int(parts[0]), int(parts[1])) <= (3, 12):
                return cmd
        except Exception:
            continue
    return None


class LlamaFactoryManager:
    """Manages an isolated LLaMA-Factory installation and local Gradio WebUI subprocess."""

    def __init__(self, data_dir: Path | None = None):
        self.base_dir = data_dir or default_data_dir()
        self.venv_dir = _pick_venv_dir(self.base_dir)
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
                        self._error = f"Cosmic 模型微调工坊进程已退出 (code {rc})"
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
        tmp_dir = self.venv_dir.parent / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PIP_DEFAULT_TIMEOUT"] = "120"
        env["PIP_NO_CACHE_DIR"] = "1"
        # Redirect pip download/extract temp away from C: on tight-system-drive PCs
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["PIP_CACHE_DIR"] = str(tmp_dir / "pip-cache")
        proc = subprocess.Popen(
            cmd,
            env=env,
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
                compat_py = _find_compatible_python()
                if compat_py and compat_py == [sys.executable]:
                    try:
                        venv.create(str(self.venv_dir), with_pip=True)
                    except Exception:
                        venv.create(str(self.venv_dir), with_pip=False, symlinks=False)
                elif compat_py:
                    self._run_step([*compat_py, "-m", "venv", str(self.venv_dir)], f"使用 {' '.join(compat_py)} 创建虚拟环境")
                elif shutil.which("uv"):
                    self._run_step(["uv", "venv", "--python", "3.12", "--seed", str(self.venv_dir)], "使用 uv 创建 Python 3.12 微调环境")
                else:
                    venv.create(str(self.venv_dir), with_pip=True, symlinks=False)
            py = str(self._py_bin())
            self._install_progress = 18

            self._run_step(
                [py, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "pip", "-i", TSINGHUA_PYPI],
                "升级 pip",
            )
            self._install_progress = 32

            hw = get_hardware_snapshot()
            drv = parse_driver_num(hw.get("driver_version"))
            # Match CUDA 12.1 wheel for Driver 535.x on Ubuntu; CUDA 12.4 for newer drivers; MPS on macOS
            if platform.system().lower() == "darwin":
                torch_idx = TSINGHUA_PYPI
                cuda_note = "Apple Silicon MPS / Metal 加速 PyTorch"
            elif drv > 0 and drv < 550.0:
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
                [py, "-m", "pip", "install", "--no-cache-dir", "torch", "torchvision", "torchaudio", "--index-url", torch_idx],
                f"安装 PyTorch {cuda_note}",
            )
            self._install_progress = 68

            self._append_install_log("正在从高速镜像源安装 Cosmic 模型微调工坊组件...")
            self._run_step(
                [py, "-m", "pip", "install", "--no-cache-dir", "llamafactory>=0.9.2", "-i", TSINGHUA_PYPI],
                "安装 Cosmic 微调训练核心",
            )
            shutil.rmtree(self.venv_dir.parent / ".tmp", ignore_errors=True)
            with self._lock:
                self._install_progress = 100
                self._installing = False
                self._status = "idle"
                self._append_install_log("Cosmic 模型微调工坊安装完成，可以点击「启动微调工坊」立即开始微调！")
        except Exception as e:
            shutil.rmtree(self.venv_dir.parent / ".tmp", ignore_errors=True)
            with self._lock:
                self._installing = False
                self._install_progress = 0
                self._status = "error"
                self._error = str(e)
                self._append_install_log(f"安装中断: {e}")

    def start(self, port: int = 7860) -> dict[str, Any]:
        with self._lock:
            if not self.is_installed():
                raise RuntimeError("Cosmic 模型微调工坊尚未安装，请先点击「一键安装微调工坊」。")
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
        env["GRADIO_LAUNCH_BROWSER"] = "False"
        env["NO_BROWSER"] = "1"

        # Suppress Gradio's default webbrowser.open() popup so WebUI renders cleanly embedded inside CosmicVLLM
        launcher = (
            "import sys, webbrowser; "
            "webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = (lambda *a, **k: False); "
            "from llamafactory.cli import main; "
            "sys.argv = ['llamafactory-cli', 'webui']; "
            "main()"
        )
        cmd = [py, "-c", launcher]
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

        self._append_runtime_log(f"正在端口 {self._port} 启动 Cosmic 模型微调工坊 ...")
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
                        self._error = f"Cosmic 模型微调工坊启动失败 (exit {proc.returncode})"
                return
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    if r.status < 500:
                        with self._lock:
                            if self._proc is proc:
                                self._status = "running"
                        self._append_runtime_log("Cosmic 模型微调工坊已就绪，可以直接在工作台使用！")
                        return
            except Exception:
                pass
            time.sleep(1.0)
        with self._lock:
            if self._proc is proc and self._status == "starting":
                self._status = "error"
                self._error = "等待 Cosmic 模型微调工坊响应超时"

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
        self._append_runtime_log("Cosmic 模型微调工坊已停止。")
        return self.status()
