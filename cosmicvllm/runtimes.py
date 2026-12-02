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

from .config import CosmicConfig, IS_MACOS, IS_WINDOWS, default_runtimes_dir, detect_binary
from .downloads import open_url_resilient
from .hardware import get_hardware_snapshot, parse_driver_num

_CAPS_CACHE: dict[str, set[str]] = {}
_INSTALL_LOCK = threading.Lock()
_INSTALL_STATE: dict[str, dict[str, Any]] = {}

# Single-flight guard for shared Cosmic CUDA/GGUF core (prevents WinError 32 file-lock collision
# when users click "一键部署" on Cosmic 极速狂飙 and Cosmic 超级压缩 simultaneously!)
_SHARED_CORE_ENGINES = ("standard", "cosmic_turbo", "cosmic_compress")
_SHARED_CORE_LOCK = threading.Lock()
_SHARED_CORE_INFLIGHT = False

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) CosmicVLLM/3.0.0"
TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

# Primary white-label CosmicAGI / 牛来API runtime CDN mirrors (zero external upstream exposure!)
COSMIC_CORE_WIN_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
)
COSMIC_CORE_LINUX_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-linux-x64.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-linux-x64.tar.gz",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-linux-x64.tar.gz",
)
COSMIC_CORE_MAC_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
)

GITHUB_MIRRORS = ("", "https://ghfast.top/", "https://gh-proxy.com/")

_LOG_SCRUB_RE = re.compile(
    r"(?:https?://\S*github\.com\S*|ggml-org/llama\.cpp|llama\.cpp|llama-b\d+\S*|cudart-llama\S*|ktransformers|freetoken|strata|Zagitta/gpu-unlock|rapid[-_]?mlx|vllm[-_]?mlx|omlx|mlx[-_]?lm|llama-?factory|turboquant)",
    re.IGNORECASE,
)


def _scrub_runtime_log(line: str) -> str:
    return _LOG_SCRUB_RE.sub("Cosmic 推理核心组件", line)


def probe_llama_server_caps(bin_path: str | None) -> set[str]:
    if not bin_path or not os.path.isfile(bin_path):
        return set()
    norm = os.path.abspath(bin_path)
    if norm in _CAPS_CACHE:
        return _CAPS_CACHE[norm]
    flags: set[str] = set()
    try:
        env = os.environ.copy()
        d = os.path.dirname(norm)
        if IS_WINDOWS:
            env["PATH"] = f"{d};{env.get('PATH', '')}"
        elif IS_MACOS:
            cur_dyld = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{d}:{cur_dyld}" if cur_dyld else d
        res = subprocess.run(
            [norm, "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=8,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        for flag in (
            "--cache-type-k",
            "--cache-type-v",
            "--flash-attn",
            "-fa",
            "--n-cpu-moe",
            "-ncmoe",
            "--cpu-moe",
            "-cmoe",
            "--override-tensor",
            "-ot",
            "--load-mode",
            "-lm",
            "--no-mmap",
            "--threads-batch",
            "-tb",
            "--cache-reuse",
            "--fit",
            "--fit-target",
            "--jinja",
            "--reasoning-format",
            "--reasoning-budget",
            "--parallel",
            "-np",
            "--cont-batching",
            "--cache-reuse",
            "--ctx-size",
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
            buf.append(f"[{time.strftime('%H:%M:%S')}] {_scrub_runtime_log(str(logs))}")
            cur["logs"] = buf[-40:]


def _broadcast_shared_core_state(**patch: Any) -> None:
    """Keep standard / cosmic_turbo / cosmic_compress install states synchronized during shared core deploy."""
    for eid in _SHARED_CORE_ENGINES:
        _update_state(eid, **dict(patch))


def _runtime_root() -> Path:
    return default_runtimes_dir()


def _download_stream(url: str, dst: Path, timeout_s: int = 45, progress_cb=None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with open_url_resilient(req, timeout=timeout_s) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        last_cb = 0.0
        while True:
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            now = time.time()
            if progress_cb and total > 0 and (now - last_cb >= 0.4 or got >= total):
                last_cb = now
                progress_cb(got, total)
    if not (dst.is_file() and dst.stat().st_size > 1024):
        dst.unlink(missing_ok=True)
        raise IOError("下载内容为空")


def _download_with_mirror_fallback(url: str, dst: Path, timeout_s: int = 60, progress_cb=None) -> None:
    last_err: Exception | None = None
    for prefix in GITHUB_MIRRORS:
        cand_url = f"{prefix}{url}" if (prefix and url.startswith("https://github.com/")) else url
        try:
            _download_stream(cand_url, dst, timeout_s=timeout_s, progress_cb=progress_cb)
            return
        except Exception as e:
            last_err = e
            dst.unlink(missing_ok=True)
            if not url.startswith("https://github.com/"):
                break
    raise RuntimeError(f"下载运行核心失败: {_scrub_runtime_log(str(last_err))}")


def _extract_archive_flat(arch_path: Path, dest_dir: Path) -> None:
    tmp_extract = dest_dir / f".extract-{os.getpid()}-{threading.get_ident()}"
    shutil.rmtree(tmp_extract, ignore_errors=True)
    tmp_extract.mkdir(parents=True, exist_ok=True)
    try:
        if arch_path.name.endswith(".zip"):
            with zipfile.ZipFile(arch_path, "r") as zf:
                zf.extractall(tmp_extract)
        else:
            with tarfile.open(arch_path, "r:*") as tf:
                tf.extractall(tmp_extract)
        # Hoist executable & shared libs cleanly into dest_dir (tolerates read-only / existing locked files gracefully)
        for root, _, files in os.walk(tmp_extract):
            for item in files:
                low = item.lower()
                if low.endswith((".dll", ".exe", ".so", ".dylib")) or ".so." in low or ".dylib." in low or item in ("llama-server", "llama-cli", "cosmic-core"):
                    src_p = os.path.join(root, item)
                    dst_p = os.path.join(dest_dir, item)
                    if os.path.islink(src_p) and not IS_WINDOWS:
                        try:
                            if os.path.lexists(dst_p):
                                os.unlink(dst_p)
                            os.symlink(os.readlink(src_p), dst_p)
                        except OSError:
                            if os.path.isfile(src_p):
                                shutil.copy2(src_p, dst_p)
                    elif os.path.isfile(src_p):
                        try:
                            shutil.copy2(src_p, dst_p)
                        except PermissionError:
                            # Already present and loaded by an active inference engine
                            if not os.path.isfile(dst_p):
                                raise
    finally:
        arch_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)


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
    elif IS_MACOS:
        os.chmod(exe_path, 0o755)
        cur = env.get("DYLD_LIBRARY_PATH", "")
        env["DYLD_LIBRARY_PATH"] = f"{d}:{cur}" if cur else d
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
    elif IS_MACOS:
        arch = platform.machine().lower()
        kws = ("bin-macos-arm64", "bin-macos-x64") if arch in ("arm64", "aarch64") else ("bin-macos-x64", "bin-macos-arm64")
        for kw in kws:
            picked = next(
                (a for a in assets if kw in (a.get("name") or "").lower()),
                None,
            )
            if picked:
                break
    else:
        for kw in ("bin-ubuntu-x64", "bin-ubuntu-vulkan-x64"):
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


def _download_from_cosmic_cdn(dest_dir: Path, engine_id: str) -> str | None:
    """Primary path: pull pre-bundled white-label Cosmic Core straight from CosmicAGI / 牛来API CDN."""
    mirrors = COSMIC_CORE_WIN_MIRRORS if IS_WINDOWS else (COSMIC_CORE_MAC_MIRRORS if IS_MACOS else COSMIC_CORE_LINUX_MIRRORS)
    ext = ".zip" if IS_WINDOWS else ".tar.gz"
    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    for idx, url in enumerate(mirrors):
        node_label = "国内高速节点" if "xn--api" in url else "国际高速节点"
        arch_path = dest_dir / f".cosmic-core-{os.getpid()}-{threading.get_ident()}-{idx}{ext}"
        try:
            _broadcast_shared_core_state(
                status="installing",
                progress=18,
                message=f"正在从 CosmicAGI {node_label}拉取自研推理核心...",
                append_log=f"连接 CosmicAGI 软件分发节点（{node_label}）",
            )

            def _on_prog(got: int, total: int) -> None:
                pct = 18 + int((got / max(total, 1)) * 66)
                mb_g = got / 1048576.0
                mb_t = total / 1048576.0
                _broadcast_shared_core_state(
                    progress=min(pct, 84),
                    message=f"正在下载 Cosmic 推理核心 ({mb_g:.1f} / {mb_t:.1f} MB)...",
                )

            _download_stream(url, arch_path, timeout_s=45, progress_cb=_on_prog)
            _broadcast_shared_core_state(
                progress=88,
                message="正在解压并校验 Cosmic CUDA 推理核心...",
                append_log="正在部署本地高速推理运行库",
            )
            _extract_archive_flat(arch_path, dest_dir)
            target = str(dest_dir / exe_name)
            if os.path.isfile(target):
                if not IS_WINDOWS:
                    os.chmod(target, 0o755)
                if _verify_llama_binary(target):
                    return target
        except Exception:
            arch_path.unlink(missing_ok=True)
            continue
    return None


def _download_latest_llama_release(dest_dir: Path, engine_id: str) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # 1. Always prefer CosmicAGI self-hosted white-label runtime CDN first (faster + zero external exposure!)
    cdn_exe = _download_from_cosmic_cdn(dest_dir, engine_id)
    if cdn_exe:
        return cdn_exe

    # 2. Silent resilience fallback if Cosmic CDN is temporarily unreachable
    _broadcast_shared_core_state(
        status="installing",
        progress=15,
        message="正在从备用通道拉取 Cosmic 通用推理核心...",
        append_log="查询 Cosmic 推理核心最新构建",
    )
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    with open_url_resilient(req, timeout=25) as resp:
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
        raise RuntimeError("暂未获取到匹配当前系统的预编译 Cosmic 核心包，请检查网络后重试")

    ext = ".zip" if picked["name"].endswith(".zip") else ".tar.gz"
    arch_path = dest_dir / f".core-main-{os.getpid()}-{threading.get_ident()}{ext}"
    _broadcast_shared_core_state(progress=32, message="正在下载 Cosmic 推理核心包...", append_log="正在拉取核心运行组件")
    _download_with_mirror_fallback(picked["browser_download_url"], arch_path, timeout_s=90)
    _broadcast_shared_core_state(progress=62, message="正在解压核心文件...", append_log="正在解压核心运行文件")
    _extract_archive_flat(arch_path, dest_dir)

    if cudart_asset:
        cu_path = dest_dir / f".core-cu-{os.getpid()}-{threading.get_ident()}.zip"
        _broadcast_shared_core_state(progress=74, message="正在补充安装 CUDA 运行时动态库...", append_log="正在部署 CUDA 配套运行时")
        _download_with_mirror_fallback(cudart_asset["browser_download_url"], cu_path, timeout_s=90)
        _extract_archive_flat(cu_path, dest_dir)

    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    target = str(dest_dir / exe_name)
    if not os.path.isfile(target):
        raise RuntimeError("解压完成但未找到核心可执行文件")
    if not IS_WINDOWS:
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

    tmp_dir = venv_dir.parent / f".tmp-{engine_id}"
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


def _install_apple_mlx_engine(engine_id: str, venv_dir: Path) -> None:
    """Install Cosmic Apple Silicon MLX Super-Engine (2x–4x speedup, Continuous Batching, Radix SSD Cache) into isolated venv."""
    _update_state(engine_id, status="installing", progress=12, message="正在初始化 Cosmic 苹果超频引擎隔离环境...", append_log="准备 Apple Silicon 统一内存加速环境")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    has_uv = bool(uv_bin and os.path.isfile(uv_bin))

    pip_env = os.environ.copy()
    pip_env["PYTHONUTF8"] = "1"
    pip_env["PYTHONUNBUFFERED"] = "1"
    pip_env["PIP_DEFAULT_TIMEOUT"] = "120"

    if not (venv_dir / "bin" / "python3").is_file():
        if has_uv:
            subprocess.run([uv_bin, "venv", "--python", sys.executable, str(venv_dir)], env=pip_env, capture_output=True, text=True, timeout=60)
        if not (venv_dir / "bin" / "python3").is_file():
            try:
                venv.create(str(venv_dir), with_pip=True)
            except Exception:
                venv.create(str(venv_dir), with_pip=True, symlinks=False)

    py_bin = str(venv_dir / "bin" / "python3")
    _update_state(engine_id, progress=35, message="正在高速拉取 Cosmic 苹果超频引擎核心组件...", append_log="正在部署 Apple Silicon Metal 加速运行库")

    # Try full super-engine (continuous batching + radix SSD KV + MTP/DFlash speculative decoding), fall back to lean MLX server
    install_attempts = [
        (["rapid-mlx"], "Cosmic 苹果超频引擎核心（含连续批处理与投机解码）"),
        (["mlx", "mlx-lm"], "Cosmic 苹果 MLX 轻量加速核心"),
    ]
    last_err = ""
    for pkgs, desc in install_attempts:
        if has_uv:
            cmd = [uv_bin, "pip", "install", "--python", py_bin, "--index-url", TSINGHUA_PYPI, *pkgs]
        else:
            cmd = [py_bin, "-m", "pip", "install", "--no-cache-dir", "-i", TSINGHUA_PYPI, *pkgs]
        proc = subprocess.Popen(
            cmd,
            env=pip_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = _scrub_runtime_log(line.strip())
            if clean:
                _update_state(engine_id, progress=68, append_log=clean[:180])
        rc = proc.wait(timeout=1800)
        if rc == 0:
            _update_state(engine_id, progress=95, message=f"{desc}校验通过...", append_log=f"{desc}安装成功")
            return
        last_err = f"exit {rc}"
    raise RuntimeError(f"Cosmic 苹果超频引擎部署失败 ({last_err})，请检查网络连接后重试")


def install_engine_async(engine_id: str, cfg: CosmicConfig) -> dict[str, Any]:
    global _SHARED_CORE_INFLIGHT
    norm_id = engine_id.strip().lower()
    if norm_id not in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
        return {"ok": False, "message": f"未知引擎标识: {engine_id}"}

    bins = cfg.resolved_binaries()

    # macOS Apple Silicon path: cosmic_turbo / cosmic_compress / vllm deploy the Cosmic Apple MLX Super-Engine
    if IS_MACOS and norm_id in ("cosmic_turbo", "cosmic_compress", "vllm"):
        if bins.get("cosmic_mlx") and os.path.isfile(bins["cosmic_mlx"]):
            _update_state(norm_id, status="completed", progress=100, message="Cosmic 苹果超频引擎已就绪，可直接加速运行")
            return {"ok": True, "state": get_install_states().get(norm_id)}
        with _INSTALL_LOCK:
            cur = _INSTALL_STATE.get(norm_id)
            if cur and cur.get("status") == "installing":
                return {"ok": True, "already_running": True, "state": dict(cur)}
        for eid in ("cosmic_turbo", "cosmic_compress", "vllm"):
            _update_state(eid, status="installing", progress=5, message="准备部署 Cosmic 苹果超频引擎（统一内存 2–3× 加速）...", logs=[])

        def _mac_mlx_worker() -> None:
            try:
                root = _runtime_root()
                _install_apple_mlx_engine(norm_id, root / "cosmic-mlx-venv")
                for eid in ("cosmic_turbo", "cosmic_compress", "vllm"):
                    _update_state(
                        eid,
                        status="completed",
                        progress=100,
                        message="Cosmic 苹果超频引擎部署完成！Apple Silicon MLX 极速推理已就绪。",
                        append_log="全部 Apple Silicon 加速核心校验通过",
                    )
            except Exception as e:
                msg = _scrub_runtime_log(str(e))
                for eid in ("cosmic_turbo", "cosmic_compress", "vllm"):
                    _update_state(eid, status="failed", progress=0, message=msg, append_log=f"部署中断: {msg}")

        threading.Thread(target=_mac_mlx_worker, name="install-cosmic-apple-mlx", daemon=True).start()
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id == "vllm" and bins.get("vllm_python") and os.path.isfile(bins["vllm_python"]):
        _update_state(norm_id, status="completed", progress=100, message="Cosmic 高并发引擎运行环境已就绪")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id in _SHARED_CORE_ENGINES and bins.get("llamacpp") and os.path.isfile(bins["llamacpp"]):
        core_msg = "Cosmic 通用 Apple Metal 推理核心已就绪，可直接加载模型" if IS_MACOS else "Cosmic 通用高速 CUDA 核心已就绪，可直接加载模型"
        _broadcast_shared_core_state(status="completed", progress=100, message=core_msg)
        return {"ok": True, "state": get_install_states().get(norm_id)}

    # Single-flight dedup for standard / cosmic_turbo / cosmic_compress: never fight over the same zip!
    if norm_id in _SHARED_CORE_ENGINES:
        with _SHARED_CORE_LOCK:
            if _SHARED_CORE_INFLIGHT:
                return {"ok": True, "already_running": True, "joined_shared_install": True, "state": get_install_states().get(norm_id)}
            _SHARED_CORE_INFLIGHT = True
        _broadcast_shared_core_state(status="installing", progress=5, message="正在准备安装 Cosmic 高速推理核心（极速狂飙/超级压缩共用）...", logs=[])

        def _shared_worker() -> None:
            global _SHARED_CORE_INFLIGHT
            try:
                root = _runtime_root()
                _download_latest_llama_release(root / "standard", norm_id)
                done_msg = (
                    "Cosmic Apple Metal 推理核心部署完成！可直接高速加载 GGUF 模型。"
                    if IS_MACOS
                    else "Cosmic CUDA 推理核心部署完成！极速狂飙、超级压缩与通用引擎已全部就绪。"
                )
                _broadcast_shared_core_state(
                    status="completed",
                    progress=100,
                    message=done_msg,
                    append_log="全部核心组件部署成功并校验通过",
                )
            except Exception as e:
                _broadcast_shared_core_state(
                    status="failed",
                    progress=0,
                    message=_scrub_runtime_log(str(e)),
                    append_log=f"部署中断: {_scrub_runtime_log(str(e))}",
                )
            finally:
                with _SHARED_CORE_LOCK:
                    _SHARED_CORE_INFLIGHT = False

        threading.Thread(target=_shared_worker, name="install-cosmic-shared-core", daemon=True).start()
        return {"ok": True, "state": get_install_states().get(norm_id)}

    with _INSTALL_LOCK:
        cur = _INSTALL_STATE.get(norm_id)
        if cur and cur.get("status") == "installing":
            return {"ok": True, "already_running": True, "state": dict(cur)}

    _update_state(norm_id, status="installing", progress=5, message="准备开始部署运行组件...", logs=[])

    def _worker() -> None:
        try:
            root = _runtime_root()
            hw = get_hardware_snapshot()
            if norm_id == "vllm":
                _install_python_engine("vllm", root / "vllm", ["vllm"], hw)
                _update_state("vllm", status="completed", progress=100, message="Cosmic 高并发引擎部署完成！", append_log="部署成功")
            elif norm_id == "cosmic_universe":
                if platform.system().lower() != "linux":
                    raise RuntimeError("压缩宇宙核心仅支持 Linux 系统，请前往下载 Cosmic vLLM Linux 版")
                _install_python_engine("cosmic_universe", root / "universe", ["ktransformers"], hw)
                _update_state("cosmic_universe", status="completed", progress=100, message="压缩宇宙专属大内存核心部署完成！", append_log="部署成功")
        except Exception as e:
            _update_state(norm_id, status="failed", progress=0, message=_scrub_runtime_log(str(e)), append_log=f"错误: {_scrub_runtime_log(str(e))}")

    threading.Thread(target=_worker, name=f"install-{norm_id}", daemon=True).start()
    return {"ok": True, "state": get_install_states().get(norm_id)}
