from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import venv
import zipfile
from pathlib import Path
from typing import Any

from .config import CosmicConfig, IS_WINDOWS, default_runtimes_dir, detect_binary
from .hardware import get_hardware_snapshot, parse_driver_num

_CAPS_CACHE: dict[str, set[str]] = {}
_INSTALL_LOCK = threading.Lock()
_INSTALL_STATE: dict[str, dict[str, Any]] = {}

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) CosmicVLLM/2.3.0"
TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"
GITHUB_MIRRORS = ("", "https://ghfast.top/", "https://gh-proxy.com/")

_LOG_SCRUB_RE = re.compile(
    r"(?:https?://\S*github\.com\S*|ggml-org/llama\.cpp|ktransformers|freetoken|strata|Zagitta/gpu-unlock)",
    re.IGNORECASE,
)


def _scrub_runtime_log(line: str) -> str:
    return _LOG_SCRUB_RE.sub("cosmic-core", line)


def probe_llama_server_caps(bin_path: str | None) -> set[str]:
    """Inspect supported CLI flags of a discovered llama-server binary once and cache them."""
    if not bin_path or not os.path.isfile(bin_path):
        return set()
    norm = os.path.abspath(bin_path)
    if norm in _CAPS_CACHE:
        return _CAPS_CACHE[norm]

    flags: set[str] = set()
    env = os.environ.copy()
    if os.name != "nt":
        d = os.path.dirname(norm)
        cur = env.get("LD_LIBRARY_PATH", "")
        if d and d not in cur.split(":"):
            env["LD_LIBRARY_PATH"] = f"{d}:{cur}" if cur else d
    try:
        res = subprocess.run(
            [norm, "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=6,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        for flag in (
            "-fa",
            "--flash-attn",
            "-ctk",
            "-ctv",
            "--fit",
            "--fit-target",
            "--cpu-moe",
            "-cmoe",
            "--moe-cache-mib",
            "--metrics",
            "--parallel",
            "-np",
            "-b",
            "-ub",
            "-t",
            "-tb",
            "--alias",
        ):
            if flag in txt:
                flags.add(flag)
    except Exception:
        pass
    _CAPS_CACHE[norm] = flags
    return flags


def get_install_states() -> dict[str, dict[str, Any]]:
    with _INSTALL_LOCK:
        return {k: dict(v) for k, v in _INSTALL_STATE.items()}


def _update_state(engine_id: str, **patch: Any) -> None:
    with _INSTALL_LOCK:
        cur = _INSTALL_STATE.setdefault(
            engine_id,
            {"engine_id": engine_id, "status": "idle", "progress": 0, "message": "", "logs": [], "updated_at": time.time()},
        )
        logs = patch.pop("append_log", None)
        cur.update(patch)
        cur["updated_at"] = time.time()
        if logs:
            buf = list(cur.get("logs") or [])
            buf.append(f"[{time.strftime('%H:%M:%S')}] {logs}")
            cur["logs"] = buf[-40:]


def _runtime_root() -> Path:
    return default_runtimes_dir()


def _download_with_mirror_fallback(url: str, dst: Path, timeout_s: int = 180) -> None:
    last_err: Exception | None = None
    for prefix in GITHUB_MIRRORS:
        cand_url = f"{prefix}{url}" if (prefix and url.startswith("https://github.com/")) else url
        try:
            req_dl = urllib.request.Request(cand_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req_dl, timeout=timeout_s) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            if dst.is_file() and dst.stat().st_size > 1024:
                return
        except Exception as e:
            last_err = e
            dst.unlink(missing_ok=True)
            if not url.startswith("https://github.com/"):
                break
    raise RuntimeError(f"下载运行核心失败: {last_err}")


def _extract_archive_flat(arch_path: Path, dest_dir: Path) -> None:
    if arch_path.name.endswith(".zip"):
        with zipfile.ZipFile(arch_path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(arch_path, "r:*") as tf:
            tf.extractall(dest_dir)
    arch_path.unlink(missing_ok=True)
    # Hoist binaries and shared libs from nested folders up to dest_dir so DLL/SO lookup always succeeds
    for root, _, files in os.walk(dest_dir):
        if os.path.abspath(root) == os.path.abspath(dest_dir):
            continue
        for item in files:
            low = item.lower()
            if low.endswith((".dll", ".exe", ".so")) or ".so." in low or item in ("llama-server", "llama-cli"):
                src_p = os.path.join(root, item)
                dst_p = os.path.join(dest_dir, item)
                if os.path.isfile(src_p) and not os.path.exists(dst_p):
                    shutil.copy2(src_p, dst_p)


def _pick_torch_index(hw: dict[str, Any]) -> list[str]:
    drv = parse_driver_num(hw.get("driver_version"))
    if drv <= 0:
        return [TSINGHUA_PYPI]
    if drv < 550.0:
        return ["https://download.pytorch.org/whl/cu121"]
    return ["https://download.pytorch.org/whl/cu124"]


def _verify_llama_binary(exe_path: str) -> bool:
    if not os.path.isfile(exe_path):
        return False
    env = os.environ.copy()
    d = os.path.dirname(os.path.abspath(exe_path))
    if IS_WINDOWS:
        env["PATH"] = f"{d};{env.get('PATH', '')}"
    else:
        os.chmod(exe_path, 0o755)
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{d}:{cur}" if cur else d
    try:
        res = subprocess.run(
            [exe_path, "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _pick_llama_assets(assets: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    picked = None
    cudart_asset = None
    if IS_WINDOWS:
        for kw in (
            "bin-win-cuda-12.4-x64.zip",
            "bin-win-cuda-cu12.4-x64.zip",
            "bin-win-cuda-13.5-x64.zip",
            "bin-win-cuda-13.1-x64.zip",
            "bin-win-cuda-13.0-x64.zip",
            "bin-win-vulkan-x64.zip",
        ):
            picked = next(
                (
                    a
                    for a in assets
                    if kw in (a.get("name") or "").lower()
                    and not (a.get("name") or "").lower().startswith("cudart")
                ),
                None,
            )
            if picked:
                break
        if not picked:
            picked = next(
                (
                    a
                    for a in assets
                    if "bin-win-cuda" in (a.get("name") or "").lower()
                    and "x64" in (a.get("name") or "").lower()
                    and not (a.get("name") or "").lower().startswith("cudart")
                ),
                None,
            )
        if picked and "cuda" in (picked.get("name") or "").lower():
            # Critical on clean Windows installs: also bundle companion cudart/cublas DLL package!
            pname = (picked.get("name") or "").lower()
            m_ver = re.search(r"cuda-(?:cu)?([0-9]+\.[0-9]+)", pname)
            cu_ver = m_ver.group(1) if m_ver else "12.4"
            cudart_asset = next(
                (
                    a
                    for a in assets
                    if (a.get("name") or "").lower().startswith("cudart")
                    and cu_ver in (a.get("name") or "").lower()
                    and "win" in (a.get("name") or "").lower()
                    and "x64" in (a.get("name") or "").lower()
                ),
                None,
            ) or next(
                (
                    a
                    for a in assets
                    if (a.get("name") or "").lower().startswith("cudart")
                    and "win" in (a.get("name") or "").lower()
                    and "x64" in (a.get("name") or "").lower()
                ),
                None,
            )
    else:
        for kw in ("bin-ubuntu-vulkan-x64", "bin-ubuntu-x64"):
            picked = next(
                (
                    a
                    for a in assets
                    if kw in (a.get("name") or "").lower()
                    and "arm64" not in (a.get("name") or "").lower()
                ),
                None,
            )
            if picked:
                break
    return picked, cudart_asset


def _download_latest_llama_release(dest_dir: Path, engine_id: str) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    _update_state(engine_id, status="installing", progress=15, message="正在获取通用推理核心最新版本...", append_log="查询 Cosmic 通用推理核心最新构建")
    # Query recent releases list rather than /latest alone, because non-build tags (e.g. v1.1.0)
    # occasionally appear as latest without prebuilt OS binary assets.
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    releases = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    assets: list[dict[str, Any]] = []
    picked = None
    cudart_asset = None
    for rel in releases:
        rel_assets = rel.get("assets") or []
        if not rel_assets:
            continue
        p, cu = _pick_llama_assets(rel_assets)
        if p:
            assets = rel_assets
            picked, cudart_asset = p, cu
            break
    if not picked:
        raise RuntimeError("未在官方发布列表找到匹配当前系统的预编译通用核心包")

    arch_name = picked["name"]
    arch_path = dest_dir / arch_name
    _update_state(engine_id, progress=32, message="正在下载通用推理核心包...", append_log=f"正在拉取核心运行组件 ({arch_name})")
    _download_with_mirror_fallback(picked["browser_download_url"], arch_path, timeout_s=240)
    _update_state(engine_id, progress=62, message="正在解压核心文件...", append_log=f"解压至 {dest_dir}")
    _extract_archive_flat(arch_path, dest_dir)

    if cudart_asset:
        cu_name = cudart_asset["name"]
        cu_path = dest_dir / cu_name
        _update_state(engine_id, progress=74, message="正在补充安装 CUDA 运行时动态库...", append_log=f"拉取 CUDA 配套运行时 ({cu_name})")
        _download_with_mirror_fallback(cudart_asset["browser_download_url"], cu_path, timeout_s=180)
        _extract_archive_flat(cu_path, dest_dir)

    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    target = str(dest_dir / exe_name)
    if not os.path.isfile(target):
        for root, _, files in os.walk(dest_dir):
            if exe_name in files:
                shutil.copy2(os.path.join(root, exe_name), target)
                break
    if not os.path.isfile(target):
        raise RuntimeError("解压完成但未找到核心可执行文件")
    if not IS_WINDOWS:
        os.chmod(target, 0o755)
        if not _verify_llama_binary(target) and "vulkan" in arch_name.lower():
            # Fallback to CPU/AVX2 Ubuntu build if libvulkan1 is missing on bare Linux
            cpu_asset = next((a for a in assets if "bin-ubuntu-x64" in (a.get("name") or "").lower() and "vulkan" not in (a.get("name") or "").lower()), None)
            if cpu_asset:
                _update_state(engine_id, progress=85, message="检测到系统缺少 Vulkan 运行库，自动切换通用核心...", append_log="切换至通用 Linux 核心")
                cpu_path = dest_dir / cpu_asset["name"]
                _download_with_mirror_fallback(cpu_asset["browser_download_url"], cpu_path, timeout_s=240)
                _extract_archive_flat(cpu_path, dest_dir)
                if os.path.isfile(target):
                    os.chmod(target, 0o755)
    return target


def _install_python_engine(engine_id: str, venv_dir: Path, packages: list[str], hw: dict[str, Any]) -> None:
    _update_state(engine_id, status="installing", progress=15, message="正在创建隔离 Python 运行环境...", append_log=f"初始化环境 {venv_dir}")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if not venv_dir.exists():
        try:
            venv.create(str(venv_dir), with_pip=True)
        except Exception:
            venv.create(str(venv_dir), with_pip=True, symlinks=False)
    py_bin = str(venv_dir / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python3"))
    if not os.path.isfile(py_bin) and not IS_WINDOWS:
        py_bin = str(venv_dir / "bin" / "python")

    # Keep pip temp & cache on the spacious runtimes drive instead of filling a tight C: drive
    tmp_dir = venv_dir.parent / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pip_env = os.environ.copy()
    pip_env["PYTHONUTF8"] = "1"
    pip_env["PYTHONUNBUFFERED"] = "1"
    pip_env["PIP_DEFAULT_TIMEOUT"] = "120"
    pip_env["PIP_NO_CACHE_DIR"] = "1"
    pip_env["TMP"] = str(tmp_dir)
    pip_env["TEMP"] = str(tmp_dir)
    pip_env["TMPDIR"] = str(tmp_dir)
    pip_env["PIP_CACHE_DIR"] = str(tmp_dir / "pip-cache")
    cflags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0

    try:
        extra = _pick_torch_index(hw)
        cmd = [py_bin, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "pip", "-i", TSINGHUA_PYPI]
        subprocess.run(cmd, env=pip_env, capture_output=True, text=True, timeout=120, creationflags=cflags)

        _update_state(engine_id, progress=45, message="正在安装 Cosmic 推理引擎组件（可能需要几分钟）...", append_log="正在部署推理运行时环境")
        install_cmd = [py_bin, "-m", "pip", "install", "--no-cache-dir", "-i", TSINGHUA_PYPI]
        for ex in extra:
            if ex != TSINGHUA_PYPI:
                install_cmd.extend(["--extra-index-url", ex])
        install_cmd.extend(packages)
        proc = subprocess.Popen(
            install_cmd,
            env=pip_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            creationflags=cflags,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = _scrub_runtime_log(line.strip())
            if clean:
                _update_state(engine_id, append_log=clean[:180])
        rc = proc.wait(timeout=1800)
        if rc != 0:
            raise RuntimeError(f"安装失败 (exit {rc})，请查看日志详情")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def install_engine_async(engine_id: str, cfg: CosmicConfig) -> dict[str, Any]:
    norm_id = engine_id.strip().lower()
    if norm_id not in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
        return {"ok": False, "message": f"未知引擎标识: {engine_id}"}

    with _INSTALL_LOCK:
        cur = _INSTALL_STATE.get(norm_id)
        if cur and cur.get("status") == "installing":
            return {"ok": True, "already_running": True, "state": dict(cur)}

    bins = cfg.resolved_binaries()
    if norm_id == "vllm" and bins.get("vllm_python") and os.path.isfile(bins["vllm_python"]):
        _update_state(norm_id, status="completed", progress=100, message="vLLM 官方运行环境已就绪")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id in ("standard", "cosmic_turbo", "cosmic_compress") and bins.get("llamacpp") and os.path.isfile(bins["llamacpp"]):
        _update_state(norm_id, status="completed", progress=100, message="通用高速 CUDA 内核已就绪，可直接在模型库启用")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    _update_state(norm_id, status="installing", progress=5, message="准备开始部署运行组件...", logs=[])

    def _worker() -> None:
        try:
            root = _runtime_root()
            hw = get_hardware_snapshot()
            if norm_id == "vllm":
                _install_python_engine("vllm", root / "vllm", ["vllm"], hw)
                _update_state("vllm", status="completed", progress=100, message="vLLM 官方高并发引擎部署完成！", append_log="部署成功")
            elif norm_id == "cosmic_universe":
                if platform.system().lower() != "linux":
                    raise RuntimeError("压缩宇宙核心仅支持 Linux 系统")
                _install_python_engine("cosmic_universe", root / "universe", ["ktransformers"], hw)
                _update_state("cosmic_universe", status="completed", progress=100, message="压缩宇宙专属大内存核心部署完成！", append_log="部署成功")
            else:
                exe = _download_latest_llama_release(root / "standard", norm_id)
                _update_state(norm_id, status="completed", progress=100, message=f"核心安装完成: {os.path.basename(exe)}", append_log="安装完成")
        except Exception as e:
            _update_state(norm_id, status="failed", progress=0, message=str(e), append_log=f"错误: {e}")

    threading.Thread(target=_worker, name=f"install-{norm_id}", daemon=True).start()
    return {"ok": True, "state": get_install_states().get(norm_id)}
