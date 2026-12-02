from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import venv
from pathlib import Path
from typing import Any, Callable

from .config import IS_MACOS, IS_WINDOWS, default_data_dir
from .hardware import get_hardware_snapshot, parse_driver_num

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

_APPLE_FT_SCRUB_RE = re.compile(
    r"rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|mlx[-_]?lm|llama[-_]?factory",
    re.IGNORECASE,
)
_ITER_TRAIN_RE = re.compile(r"Iter\s+(\d+):\s*Train loss\s+([0-9.]+)", re.IGNORECASE)
_ITER_VAL_RE = re.compile(r"Iter\s+(\d+):\s*Val loss\s+([0-9.]+)", re.IGNORECASE)


def _scrub_ft_log(msg: str) -> str:
    return _APPLE_FT_SCRUB_RE.sub("cosmic-apple-finetune", str(msg or ""))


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


class AppleMlxFinetuneManager:
    """Native Apple Silicon LoRA / DoRA fine-tuning & weight fusing manager (100% white-labeled)."""

    def __init__(self, data_dir: Path | None = None, download_dir_getter: Callable[[], str] | None = None):
        self.base_dir = data_dir or default_data_dir()
        self._download_dir_getter = download_dir_getter
        self.venv_dir = self.base_dir / "runtimes" / "cosmic-mlx-venv"
        self.work_dir = self.base_dir / "finetune"
        self.datasets_dir = self.work_dir / "datasets"
        self.adapters_dir = self.work_dir / "adapters"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._installing: bool = False
        self._install_progress: int = 0
        self._fusing: bool = False
        self._status: str = "idle"  # idle | installing | running | completed | fusing | error
        self._error: str = ""
        self._install_logs: list[str] = []
        self._runtime_logs: list[str] = []

        # Live LoRA training job state
        self._model_path: str = ""
        self._model_name: str = ""
        self._data_dir: str = ""
        self._adapter_path: str = ""
        self._fused_path: str = ""
        self._fine_tune_type: str = "lora"
        self._total_iters: int = 0
        self._current_iter: int = 0
        self._train_loss: float | None = None
        self._val_loss: float | None = None
        self._loss_history: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self._finished_at: float | None = None

    def _py_bin(self) -> Path:
        candidates = [
            self.venv_dir / "bin" / "python3",
            Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "python3",
        ]
        for p in candidates:
            if p.is_file():
                return p
        return candidates[0]

    def is_installed(self) -> bool:
        py = self._py_bin()
        if not py.is_file():
            return False
        venv_root = py.parent.parent
        return any(p.is_dir() for p in (venv_root / "lib").glob("python*/site-packages/mlx_lm"))

    def _append_install_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._install_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._install_logs = self._install_logs[-120:]

    def _append_runtime_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._runtime_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._runtime_logs = self._runtime_logs[-160:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            installed = self.is_installed()
            running = False
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is None:
                    running = True
                else:
                    if self._status == "running":
                        if rc == 0:
                            self._status = "completed"
                            self._finished_at = time.time()
                        else:
                            self._status = "error"
                            self._error = f"Cosmic 苹果微调任务异常退出 (code {rc})"
                    self._proc = None

            progress_pct = 0
            if self._status == "completed":
                progress_pct = 100
            elif self._total_iters > 0 and self._current_iter > 0:
                progress_pct = min(99, max(2, int(round((self._current_iter / self._total_iters) * 100))))

            return {
                "backend": "apple_mlx",
                "installed": installed,
                "installing": self._installing,
                "install_progress": self._install_progress,
                "running": running,
                "fusing": self._fusing,
                "status": "installing" if self._installing else ("fusing" if self._fusing else self._status),
                "port": 0,
                "url_path": "/finetune-ui/",
                "error": self._error,
                "venv_dir": str(self._py_bin().parent.parent),
                "work_dir": str(self.work_dir),
                "install_logs": list(self._install_logs[-40:]),
                "runtime_logs": list(self._runtime_logs[-60:]),
                "apple_job": {
                    "model_path": self._model_path,
                    "model_name": self._model_name,
                    "data_dir": self._data_dir,
                    "adapter_path": self._adapter_path,
                    "fused_path": self._fused_path,
                    "fine_tune_type": self._fine_tune_type,
                    "current_iter": self._current_iter,
                    "total_iters": self._total_iters,
                    "progress_pct": progress_pct,
                    "train_loss": self._train_loss,
                    "val_loss": self._val_loss,
                    "loss_history": list(self._loss_history[-120:]),
                    "started_at": self._started_at,
                    "finished_at": self._finished_at,
                    "can_fuse": bool(
                        not running
                        and not self._fusing
                        and self._adapter_path
                        and os.path.isdir(self._adapter_path)
                        and any(Path(self._adapter_path).glob("*.safetensors"))
                    ),
                },
            }

    def install(self) -> dict[str, Any]:
        with self._lock:
            if self._installing:
                return {"ok": True, "already_running": True, "status": self.status()}
            if self.is_installed():
                return {"ok": True, "already_installed": True, "status": self.status()}
            self._installing = True
            self._install_progress = 8
            self._status = "installing"
            self._error = ""
            self._install_logs.clear()

        def _worker() -> None:
            try:
                venv_target = Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv"
                venv_target.parent.mkdir(parents=True, exist_ok=True)
                self._append_install_log("正在初始化 Apple Silicon 原生 LoRA 微调与超频环境...")
                uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
                if not os.path.isfile(uv_bin):
                    uv_bin = ""
                if not (venv_target / "bin" / "python3").is_file():
                    if uv_bin:
                        cmd_v = [uv_bin, "venv", "--python", "3.12", str(venv_target)]
                    else:
                        cmd_v = [sys.executable, "-m", "venv", str(venv_target)]
                    r = subprocess.run(cmd_v, capture_output=True, text=True, timeout=180)
                    if r.returncode != 0:
                        raise RuntimeError(f"创建微调隔离环境失败: {(r.stderr or r.stdout)[-200:]}")
                with self._lock:
                    self._install_progress = 35
                self._append_install_log("正在从高速镜像源安装 Apple Silicon Metal 微调算子...")
                py = str(venv_target / "bin" / "python3")
                if uv_bin:
                    cmd_i = [uv_bin, "pip", "install", "--python", py, "-i", TSINGHUA_PYPI, "rapid-mlx", "mlx-lm"]
                else:
                    cmd_i = [py, "-m", "pip", "install", "--no-cache-dir", "-i", TSINGHUA_PYPI, "rapid-mlx", "mlx-lm"]
                proc = subprocess.Popen(cmd_i, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._append_install_log(line)
                rc = proc.wait(timeout=600)
                if rc != 0:
                    raise RuntimeError(f"Apple Silicon 微调组件安装失败 (exit {rc})")
                with self._lock:
                    self._installing = False
                    self._install_progress = 100
                    self._status = "idle"
                    self._append_install_log("Cosmic 苹果模型微调工坊安装完成，可直接选择本地模型开始 LoRA 训练！")
            except Exception as e:
                with self._lock:
                    self._installing = False
                    self._install_progress = 0
                    self._status = "error"
                    self._error = _scrub_ft_log(str(e))
                    self._append_install_log(f"安装中断: {e}")

        threading.Thread(target=_worker, name="apple-mlx-ft-install", daemon=True).start()
        return {"ok": True, "status": self.status()}

    def create_sample_dataset(self) -> dict[str, Any]:
        sample_dir = self.datasets_dir / "cosmic-cn-sample"
        sample_dir.mkdir(parents=True, exist_ok=True)
        train_rows = [
            {"messages": [{"role": "user", "content": "介绍一下 Cosmic vLLM 是什么？"}, {"role": "assistant", "content": "Cosmic vLLM 是专为本地大模型打造的极简高性能工作台，支持 Windows、macOS Apple Silicon 与 Linux，内置苹果超频引擎与一键内网穿透。"}]},
            {"messages": [{"role": "user", "content": "Mac 16G 内存推荐跑什么模型？"}, {"role": "assistant", "content": "16G 统一内存 Mac 推荐使用 4B 至 8B 的 4-bit 苹果专用模型，在 Cosmic 苹果超频引擎下可以流畅跑出 20–50 tok/s。"}]},
            {"messages": [{"role": "user", "content": "Cosmic vLLM 支持远程调用吗？"}, {"role": "assistant", "content": "支持。打开 API 网关即可免配置启用内置加密内网穿透，在外也能用 OpenAI 或 Anthropic 协议直连家中算力。"}]},
            {"messages": [{"role": "user", "content": "什么是统一内存架构的优势？"}, {"role": "assistant", "content": "Apple Silicon 的 CPU 与 GPU 共享同一块高带宽物理内存，模型加载无需经过 PCIe 拷贝，显存池利用率极高。"}]},
            {"messages": [{"role": "user", "content": "如何在本地保护隐私数据？"}, {"role": "assistant", "content": "所有权重与推理均在本地设备离线执行，不上传任何对话内容，同时支持访问 PIN 锁屏保护。"}]},
            {"messages": [{"role": "user", "content": "LoRA 微调适合什么场景？"}, {"role": "assistant", "content": "LoRA 通过只训练少量低秩适配层，让 16G Mac 也能在几分钟内学会企业话术、客服规范、固定输出格式或垂直领域知识。"}]},
            {"messages": [{"role": "user", "content": "微调完成后怎么使用新模型？"}, {"role": "assistant", "content": "点击「一键合并权重并导入模型库」，Cosmic vLLM 会自动把 LoRA 适配器融合进基础模型并入库，随后即可直接在对话与 API 网关中加载。"}]},
            {"messages": [{"role": "user", "content": "如何降低微调时的内存占用？"}, {"role": "assistant", "content": "保持梯度检查点开启、Batch Size 设为 1、微调层数设为 4 到 8 层，并优先选择 4-bit 量化底座模型。"}]},
            {"messages": [{"role": "user", "content": "Cosmic 算力计算器有什么用？"}, {"role": "assistant", "content": "内置 54 款 GPU 与 Apple Silicon 芯片参数，输入任意模型 B 数即可实时预估单路出字速度、并发上限与最大上下文长度。"}]},
            {"messages": [{"role": "user", "content": "Cosmic 苹果超频引擎为什么快？"}, {"role": "assistant", "content": "通过融合注意力、Radix 前缀缓存、4-bit KV 压缩与投机解码加速，在 Apple Silicon 上大幅缩短首字延迟并提升生成吞吐。"}]},
            {"messages": [{"role": "user", "content": "如何接入 Claude Code 或 Cursor？"}, {"role": "assistant", "content": "在 API 网关页面复制本地或穿透地址及 API 密钥，Cosmic vLLM 同时原生兼容 OpenAI /v1/chat/completions 与 Anthropic /v1/messages 协议。"}]},
            {"messages": [{"role": "user", "content": "如何判断模型能不能在当前机器跑起来？"}, {"role": "assistant", "content": "在模型广场与模型库中，Cosmic vLLM 会根据本机实时硬件自动标注流畅度徽章，避免下载超出内存上限的模型。"}]},
        ]
        valid_rows = train_rows[:4]
        (sample_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
            encoding="utf-8",
        )
        (sample_dir / "valid.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
            encoding="utf-8",
        )
        return {
            "ok": True,
            "data_dir": str(sample_dir),
            "train_samples": len(train_rows),
            "valid_samples": len(valid_rows),
            "message": f"已生成中文 LoRA 示例数据集（{len(train_rows)} 条训练 / {len(valid_rows)} 条验证）",
        }

    def start_train(
        self,
        model_path: str,
        data_dir: str,
        fine_tune_type: str = "lora",
        iters: int = 60,
        batch_size: int = 1,
        learning_rate: float = 1e-4,
        num_layers: int = 8,
        max_seq_length: int = 1024,
        grad_checkpoint: bool = True,
        model_name: str = "",
    ) -> dict[str, Any]:
        if not self.is_installed():
            raise RuntimeError("Cosmic 苹果微调环境尚未安装，请先点击「一键安装苹果微调环境」。")
        mpath = (model_path or "").strip()
        ddir = (data_dir or "").strip()
        if not mpath:
            raise RuntimeError("请先选择一个本地苹果 4-bit / SafeTensors 模型目录。")
        if mpath.lower().endswith(".gguf"):
            raise RuntimeError("GGUF 格式仅支持推理，Apple Silicon 本地微调请选择 MLX 4-bit / SafeTensors 模型目录。")
        if not ddir or not os.path.isdir(ddir) or not os.path.isfile(os.path.join(ddir, "train.jsonl")):
            raise RuntimeError("数据集目录无效或缺少 train.jsonl（可点击「生成示例数据集」快速体验）。")

        ft_type = fine_tune_type if fine_tune_type in ("lora", "dora", "full") else "lora"
        iters_clamped = max(5, min(int(iters or 60), 5000))
        bs_clamped = max(1, min(int(batch_size or 1), 16))
        lr_clamped = max(1e-6, min(float(learning_rate or 1e-4), 1e-1))
        layers_clamped = max(1, min(int(num_layers or 8), 64))
        seq_clamped = max(128, min(int(max_seq_length or 1024), 16384))
        steps_eval = max(5, min(50, iters_clamped // 2))

        run_tag = time.strftime("%Y%m%d-%H%M%S")
        adapter_dir = self.adapters_dir / f"lora-{run_tag}"
        adapter_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("当前已有微调任务正在运行，请先停止后再启动新任务。")
            self._status = "running"
            self._error = ""
            self._runtime_logs.clear()
            self._loss_history.clear()
            self._model_path = mpath
            self._model_name = model_name or os.path.basename(mpath.rstrip("/"))
            self._data_dir = ddir
            self._adapter_path = str(adapter_dir)
            self._fused_path = ""
            self._fine_tune_type = ft_type
            self._total_iters = iters_clamped
            self._current_iter = 0
            self._train_loss = None
            self._val_loss = None
            self._started_at = time.time()
            self._finished_at = None

        py = str(self._py_bin())
        cmd = [
            py, "-m", "mlx_lm", "lora",
            "--model", mpath,
            "--train",
            "--data", ddir,
            "--fine-tune-type", ft_type,
            "--iters", str(iters_clamped),
            "--batch-size", str(bs_clamped),
            "--learning-rate", str(lr_clamped),
            "--num-layers", str(layers_clamped),
            "--max-seq-length", str(seq_clamped),
            "--steps-per-report", str(max(1, min(5, iters_clamped))),
            "--steps-per-eval", str(steps_eval),
            "--val-batches", "2",
            "--adapter-path", str(adapter_dir),
        ]
        if grad_checkpoint:
            cmd.append("--grad-checkpoint")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["DO_NOT_TRACK"] = "1"
        env["RAPID_MLX_TELEMETRY"] = "0"
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        self._append_runtime_log(
            f"启动 Cosmic 苹果模型微调（{ft_type.upper()} · {iters_clamped} 步 · batch={bs_clamped} · layers={layers_clamped}）-> {self._model_name}"
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        with self._lock:
            self._proc = proc
        threading.Thread(target=self._pump_train_logs, args=(proc,), name="apple-mlx-ft-logs", daemon=True).start()
        return self.status()

    def _pump_train_logs(self, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                self._append_runtime_log(line)
                mt = _ITER_TRAIN_RE.search(line)
                mv = _ITER_VAL_RE.search(line)
                if mt or mv:
                    with self._lock:
                        if mt:
                            it = int(mt.group(1))
                            tl = round(float(mt.group(2)), 4)
                            self._current_iter = max(self._current_iter, it)
                            self._train_loss = tl
                            if self._loss_history and self._loss_history[-1]["iter"] == it:
                                self._loss_history[-1]["train_loss"] = tl
                            else:
                                self._loss_history.append({"iter": it, "train_loss": tl, "val_loss": self._val_loss})
                        if mv:
                            it = int(mv.group(1))
                            vl = round(float(mv.group(2)), 4)
                            self._current_iter = max(self._current_iter, it)
                            self._val_loss = vl
                            if self._loss_history and self._loss_history[-1]["iter"] == it:
                                self._loss_history[-1]["val_loss"] = vl
                            else:
                                self._loss_history.append({"iter": it, "train_loss": self._train_loss, "val_loss": vl})
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._status == "running":
                        if rc == 0:
                            self._current_iter = self._total_iters
                            self._status = "completed"
                            self._finished_at = time.time()
                            self._append_runtime_log("微调训练已完成！可点击「一键合并权重并导入模型库」立即对话使用。")
                        else:
                            self._status = "error"
                            self._error = f"微调训练退出 (code {rc})，请查看日志（如内存不足可调小 max_seq_length 或 layers）。"

    def fuse_model(self, output_name: str = "") -> dict[str, Any]:
        with self._lock:
            if self._fusing:
                raise RuntimeError("正在合并微调权重，请稍候。")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("训练仍在进行中，请等待完成或先停止。")
            mpath = self._model_path
            apath = self._adapter_path
            base_name = self._model_name or "cosmic-finetuned"
            if not mpath or not apath or not os.path.isdir(apath):
                raise RuntimeError("未找到已完成的微调适配器，请先完成一轮微调训练。")
            self._fusing = True
            self._error = ""

        safe_out = re.sub(r"[^A-Za-z0-9._-]+", "-", (output_name or f"{base_name}-LoRA").strip()).strip("-") or "cosmic-finetuned-lora"
        dl_root = Path(self._download_dir_getter()) if self._download_dir_getter else (self.base_dir / "models")
        save_dir = dl_root / safe_out
        if save_dir.exists():
            save_dir = dl_root / f"{safe_out}-{time.strftime('%H%M%S')}"

        py = str(self._py_bin())
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["DO_NOT_TRACK"] = "1"
        self._append_runtime_log(f"正在将 LoRA 权重合并导出至本地模型库: {save_dir.name} ...")
        try:
            r = subprocess.run(
                [py, "-m", "mlx_lm", "fuse", "--model", mpath, "--adapter-path", apath, "--save-path", str(save_dir)],
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(_scrub_ft_log((r.stderr or r.stdout)[-300:]))
            try:
                (save_dir / ".cosmic_meta.json").write_text(
                    json.dumps({"name": save_dir.name, "finetuned": True, "base_model": base_name}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
            with self._lock:
                self._fused_path = str(save_dir)
                self._fusing = False
                self._append_runtime_log(f"合并成功！模型「{save_dir.name}」已自动入库，可立即前往「对话」或「模型库」加载使用。")
            return {"ok": True, "fused_path": str(save_dir), "model_name": save_dir.name, "status": self.status()}
        except Exception as e:
            with self._lock:
                self._fusing = False
                self._error = str(e)
            raise

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            if self._status == "running":
                self._status = "idle"
            self._error = ""
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._append_runtime_log("Cosmic 苹果模型微调已停止，统一内存已释放。")
        return self.status()
