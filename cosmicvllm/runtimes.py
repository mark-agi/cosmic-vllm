from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import venv
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

from .config import CosmicConfig, IS_MACOS, IS_WINDOWS, default_runtimes_dir, detect_binary
from .downloads import open_url_resilient
from .hardware import get_hardware_snapshot, parse_driver_num

_CAPS_CACHE: dict[str, set[str]] = {}
_VLLM_CAPS_CACHE: dict[str, set[str]] = {}
_HYPER_PROBE_CACHE: dict[str, Any] = {"ts": 0.0, "key": "", "data": None}
_INSTALL_LOCK = threading.Lock()
_INSTALL_STATE: dict[str, dict[str, Any]] = {}


def clear_runtime_caches(engine_ids: list[str] | None = None) -> None:
    """Reset runtime capability & probe caches after uninstall or repair."""
    _CAPS_CACHE.clear()
    _VLLM_CAPS_CACHE.clear()
    _HYPER_PROBE_CACHE.update(ts=0.0, key="", data=None)
    try:
        _managed_linux_core_verified.cache_clear()
    except Exception:
        pass
    try:
        _dedicated_help.cache_clear()
    except Exception:
        pass
    if engine_ids:
        with _INSTALL_LOCK:
            ids = set(engine_ids)
            shared = {"cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"}
            if IS_MACOS and ids & shared:
                ids |= shared
            for eid in ids:
                _INSTALL_STATE.pop(eid, None)

# Single-flight guard for base GGUF core (prevents WinError 32 file-lock collision
# when multiple engines ensure the shared base runtime simultaneously!)
_BASE_CORE_LOCK = threading.Lock()

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) CosmicVLLM/4.1.8"
TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

# Primary white-label CosmicAGI / 牛来API runtime CDN mirrors (zero external upstream exposure!)
COSMIC_CORE_WIN_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-win-cuda124-x64.zip",
)
COSMIC_CORE_LINUX_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-linux-cuda128-x64.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-linux-cuda128-x64.tar.gz",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-linux-cuda128-x64.tar.gz",
)
COSMIC_CORE_MAC_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
    "https://cosmicagi.online/downloads/runtimes/cosmic-core-macos-arm64.tar.gz",
)
# Release pins are shipped with the application, never fetched with the archive.
# Recompute on both release origins before rotating a build at these stable URLs.
_CORE_PINS = {
    "win32": (
        "cosmic-core-win-cuda124-x64.zip", 775825820,
        "5db63bc7ade3b81b0e4ce1ca7ae662df64bd723f849103628ed2802893bbb70b",
    ),
    "darwin": (
        "cosmic-core-macos-arm64.tar.gz", 17018542,
        "5873440c65e754c48b2b3bc9349f0d3263604b9bd35e20958e833db68270b275",
    ),
    "linux": (
        "cosmic-core-linux-cuda128-x64.tar.gz", 810967471,
        "107b74810cb5cb70a496da6195329183c31213a2f908e61a2864f7e329afce23",
    ),
}
_CORE_HOSTS = ("xn--api-o99fw79b.com", "cosmicagi.cn", "cosmicagi.online")


def _core_pin(url: str) -> tuple[int, str]:
    platform_id = "win32" if IS_WINDOWS else ("darwin" if IS_MACOS else "linux")
    pin = _CORE_PINS.get(platform_id)
    if not pin:
        raise RuntimeError("当前平台缺少推理核心的可信校验信息")
    name, size, digest = pin
    if size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", digest) or not any(
        url == f"https://{host}/downloads/runtimes/{name}" for host in _CORE_HOSTS
    ):
        raise RuntimeError("推理核心下载地址或校验信息与当前平台不匹配")
    return size, digest


def _verify_core_archive(stream: BinaryIO, size: int, expected_sha256: str) -> None:
    digest = hashlib.sha256()
    count = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        count += len(chunk)
        if count > size:
            raise RuntimeError("推理核心文件超过预期大小")
        digest.update(chunk)
    if count != size or digest.hexdigest() != expected_sha256:
        raise RuntimeError("推理核心文件大小或 SHA-256 校验失败")
    stream.seek(0)


_COMPRESS_LOCK = threading.Lock()
COSMIC_HYPER_V100_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-hyper-linux-v100.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-hyper-linux-v100.tar.gz",
)
COSMIC_HYPER_5090_MIRRORS = (
    "https://xn--api-o99fw79b.com/downloads/runtimes/cosmic-hyper-linux-sm120.tar.gz",
    "https://cosmicagi.cn/downloads/runtimes/cosmic-hyper-linux-sm120.tar.gz",
)

GITHUB_MIRRORS = ("", "https://gh-proxy.org/", "https://hk.gh-proxy.com/")

_LOG_SCRUB_RE = re.compile(
    r"(?:https?://\S*github\.com\S*|https?://\S*pytorch\.org\S*|https?://\S*pypi\S*|ggml-org/llama\.cpp|FlashML-org/FreeToken|Niko1221/Strata|nbald/volta-forever|Neroued/ninfer|geoffwatts/ninfer-v100|volta[-_\s]?forever|ninfer(?:[-_]v100)?|\bcosmic\s+vllm\b|\bfree\s+token\b|\bik_llama\b|\bggml\b|lm[-_\s]?studio|llama\.cpp|llama-server(?:\.exe)?|llama-cli|llama-b\d+\S*|cudart-llama\S*|ktransformers|kt[_-]kernel|freetoken|strata(?:\.py|\.cmd)?|\bvllm\b|Zagitta/gpu-unlock|rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|mlx[-_]?lm|llama-?factory|multi[-_]?turboquant|turboquant|nunchaku|svdquant|sageattention|teacache|para[-_]?attn|diffusers|comfyui|flashattention|pagedattention|radixattention|dflash\d*|exllama\S*)",
    re.IGNORECASE,
)


def _scrub_runtime_log(line: str) -> str:
    return _LOG_SCRUB_RE.sub("Cosmic 推理核心组件", line)


def turbo_compiler_missing(exe: str | None) -> bool:
    """The Windows TVM JIT build requires nvcc even for an installed CUDA driver."""
    if not IS_WINDOWS or not exe or not (Path(exe).parent.parent / "Lib/site-packages/tvm_ffi").is_dir():
        return False
    if shutil.which("nvcc"):
        return False
    return not any((Path(os.environ[k]) / "bin/nvcc.exe").is_file()
                   for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k))


@lru_cache(maxsize=20)
def _dedicated_help(command: tuple[str, ...], revision: int | str) -> str:
    try:
        result = subprocess.run([*command, "--help"], capture_output=True, text=True,
                                errors="replace", timeout=35,
                                creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0)
        return (result.stdout + result.stderr) if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


_PROFILE_FLAGS = frozenset(("--cuda-graph-max-bs", "--max-seq-len-override",
                            "--max-running-requests", "--memory-ratio", "--num-tokens"))


def _profile_probe(command: list[str], flag: str) -> tuple[Path, str] | None:
    """Only reuse the five single-user flags from a managed Linux CLI."""
    if (IS_WINDOWS or IS_MACOS or flag not in _PROFILE_FLAGS or len(command) != 2
            or command[1] != "serve" or os.environ.get("PYTHONPATH")):
        return None
    try:
        base = _runtime_root() / "turbo"
        exe = Path(command[0])
        if base.is_symlink() or exe.parent.name != "bin" or exe.name != "ft":
            return None
        build = exe.parent.parent.resolve(strict=True)
        if build.parent != base.resolve() or not build.name.startswith(f"ft-{_FT_RELEASE}-"):
            return None
        metadata, = build.glob("lib/python*/site-packages/freetoken-*.dist-info/METADATA")
        if metadata.parent.name != f"freetoken-{_FT_RELEASE}.dist-info":
            return None
        module = metadata.parent.parent / "freetoken"
        digest = hashlib.sha256()
        for file in (exe, metadata, module / "cli.py", module / "server/args.py"):
            if not file.is_file() or not file.resolve(strict=True).is_relative_to(build):
                return None
            info = file.stat()
            digest.update(f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}/".encode())
        return build / ".single-user-probe-v1", digest.hexdigest()
    except (OSError, ValueError, RuntimeError):
        return None


def _has_switch(help_text: str, flag: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text))


def _remember_profile(probe: tuple[Path, str], help_text: str) -> None:
    # A read-only installation must remain usable. No command lines or help text on disk.
    if not all(_has_switch(help_text, switch) for switch in _PROFILE_FLAGS):
        return
    path, stamp = probe
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            pending = Path(folder) / "ok"
            pending.write_bytes(stamp.encode("ascii"))
            os.replace(pending, path)
    except OSError:
        pass


def supports_parallel_switch(command: list[str], flag: str) -> bool:
    # Probe only the installed local executable; never take a command from the model.
    try:
        rev = Path(command[0]).stat().st_mtime_ns
    except OSError:
        return False
    probe = _profile_probe(command, flag)
    if probe:
        path, stamp = probe
        try:
            if (not path.is_symlink() and path.is_file() and path.stat().st_size == 64
                    and path.read_bytes() == stamp.encode("ascii")):
                return True
        except OSError:
            pass
    help_text = _dedicated_help(tuple(command), probe[1] if probe else rev)
    if probe and _profile_probe(command, flag) == probe:
        _remember_profile(probe, help_text)
    return _has_switch(help_text, flag)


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
            "--split-mode",
            "--tensor-split",
            "--cache-type-k",
            "--cache-type-v",
            "--flash-attn",
            "-fa",
            "--n-cpu-moe",
            "-ncmoe",
            "--cpu-moe",
            "-cmoe",
            "--moe-cache-mib",
            "--moe-cache-cpu-share",
            "--spec-type",
            "--k-cache-hadamard",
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


def probe_vllm_caps(vllm_python: str | None) -> set[str]:
    if not vllm_python or not os.path.isfile(vllm_python):
        return set()
    norm = os.path.abspath(vllm_python)
    if norm in _VLLM_CAPS_CACHE:
        return _VLLM_CAPS_CACHE[norm]
    flags: set[str] = set()
    try:
        res = subprocess.run(
            [norm, "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        for flag in (
            "--pipeline-parallel-size",
            "--distributed-executor-backend",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--speculative-config",
            "--kv-cache-dtype",
            "--enforce-eager",
        ):
            if flag in txt:
                flags.add(flag)
        if "suffix" in txt.lower():
            flags.add("spec_suffix")
    except Exception:
        pass
    _VLLM_CAPS_CACHE[norm] = flags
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
        now = time.time()
        if patch.get("status") == "installing" and cur.get("status") != "installing":
            cur["started_at"] = now
        cur.update(patch)
        cur["updated_at"] = now
        if logs:
            buf = list(cur.get("logs") or [])
            buf.append(f"[{time.strftime('%H:%M:%S')}] {_scrub_runtime_log(str(logs))}")
            cur["logs"] = buf[-40:]
        # On macOS all acceleration tiers share cosmic-mlx-venv.
        if IS_MACOS and engine_id in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
            for other in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
                if other != engine_id:
                    _INSTALL_STATE[other] = {**cur, "engine_id": other}


def _broadcast_shared_core_state(engine_id: str = "standard", **patch: Any) -> None:
    """Update install state for the active engine requesting base runtime deployment."""
    _update_state(engine_id, **dict(patch))


def _runtime_root() -> Path:
    return default_runtimes_dir()


def _download_stream(
    url: str, dst: Path, timeout_s: int = 45, progress_cb=None, *, core_size: int | None = None,
    pinned_github_release: bool = False,
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with open_url_resilient(req, timeout=timeout_s) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        # GitHub's signed asset CDN is used only for the fixed release pins below.
        # Keep exact URL checks for managed cores and all first-party mirrors.
        if core_size is not None:
            final = urllib.parse.urlsplit(r.geturl())
            allowed = (r.geturl() == url or
                       (pinned_github_release and url.startswith("https://github.com/")
                        and final.scheme == "https" and final.netloc == "release-assets.githubusercontent.com"))
        if core_size is not None and (not allowed or (total and total != core_size)):
            raise IOError("推理核心下载发生重定向或文件长度不符")
        total = total or core_size or 0
        got = 0
        last_cb = 0.0
        while True:
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            if core_size is not None and got + len(chunk) > core_size:
                raise IOError("推理核心下载超出预期大小")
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


def _restore_linux_sonames(dest_dir: Path) -> None:
    """Restore actual ELF SONAME links in the managed directory only."""
    if not sys.platform.startswith("linux"):
        return
    if not any(dest_dir.glob("lib*.so.*.*")):
        return
    tool = next((p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig") if os.access(p, os.X_OK)), None)
    if tool:
        # -n explicitly excludes system library directories and the system cache.
        # Allow a complete archive to work even on hosts without ldconfig.
        try:
            subprocess.run([tool, "-n", str(dest_dir.resolve())], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass  # The executable check below is the final readiness test.


def _extract_archive_flat(
    arch_path: Path, dest_dir: Path, *, verified_stream: BinaryIO | None = None
) -> None:
    tmp_extract = dest_dir / f".extract-{os.getpid()}-{threading.get_ident()}"
    shutil.rmtree(tmp_extract, ignore_errors=True)
    tmp_extract.mkdir(parents=True, exist_ok=True)
    try:
        if arch_path.name.endswith(".zip"):
            with zipfile.ZipFile(verified_stream if verified_stream is not None else arch_path, "r") as zf:
                zf.extractall(tmp_extract)
        else:
            if verified_stream is not None:
                with tarfile.open(fileobj=verified_stream, mode="r:*") as tf:
                    tf.extractall(tmp_extract, filter="data")
            else:
                with tarfile.open(arch_path, "r:*") as tf:
                    tf.extractall(tmp_extract, filter="data")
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
        _restore_linux_sonames(dest_dir)
    finally:
        if verified_stream is None:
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


@lru_cache(maxsize=16)
def _managed_linux_core_verified(path: str, binary_mtime: int, directory_mtime: int) -> bool:
    return _verify_llama_binary(path)


def gguf_core_ready(path: str | None) -> bool:
    """A partly extracted managed Linux core must not appear installed."""
    if not path or not os.path.isfile(path):
        return False
    if not sys.platform.startswith("linux"):
        return True
    try:
        exe = Path(path).resolve()
        if exe.parent != (_runtime_root() / "standard").resolve():
            return True
        return _managed_linux_core_verified(str(exe), exe.stat().st_mtime_ns, exe.parent.stat().st_mtime_ns)
    except OSError:
        return False


def _download_from_cosmic_cdn(dest_dir: Path, engine_id: str, *, fresh_attempts: bool = False) -> str | None:
    """Primary path: pull pre-bundled white-label Cosmic Core straight from CosmicAGI / 牛来API CDN."""
    mirrors = COSMIC_CORE_WIN_MIRRORS if IS_WINDOWS else (COSMIC_CORE_MAC_MIRRORS if IS_MACOS else COSMIC_CORE_LINUX_MIRRORS)
    ext = ".zip" if IS_WINDOWS else ".tar.gz"
    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    for idx, url in enumerate(mirrors):
        node_label = "国内高速节点" if "xn--api" in url else "国际高速节点"
        arch_path = dest_dir / f".cosmic-core-{os.getpid()}-{threading.get_ident()}-{idx}{ext}"
        try:
            _broadcast_shared_core_state(
                engine_id,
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
                    engine_id,
                    progress=min(pct, 84),
                    message=f"正在下载 Cosmic 推理核心 ({mb_g:.1f} / {mb_t:.1f} MB)...",
                )

            size, sha256 = _core_pin(url)
            _download_stream(url, arch_path, timeout_s=75, progress_cb=_on_prog, core_size=size)
            _broadcast_shared_core_state(
                engine_id,
                progress=88,
                message="正在校验 Cosmic 推理核心...",
                append_log="正在核对推理核心文件长度和 SHA-256",
            )
            # The extractor must consume the same open file that passed verification.
            with arch_path.open("rb") as stream:
                _verify_core_archive(stream, size, sha256)
                _extract_archive_flat(arch_path, dest_dir, verified_stream=stream)
            target = str(dest_dir / exe_name)
            if os.path.isfile(target):
                if not IS_WINDOWS:
                    os.chmod(target, 0o755)
                if _verify_llama_binary(target):
                    return target
        except Exception as exc:
            _broadcast_shared_core_state(
                engine_id,
                append_log=f"推理核心节点 {idx + 1} 安装失败（{type(exc).__name__}）",
            )
        finally:
            arch_path.unlink(missing_ok=True)
        if fresh_attempts:
            # Only the private, empty-at-entry staging directory has this flag.
            # Never combine partial files from a failed mirror with a later build.
            shutil.rmtree(dest_dir)
            dest_dir.mkdir(mode=0o700)
    return None


def _download_latest_llama_release(dest_dir: Path, engine_id: str) -> str:
    if not sys.platform.startswith("linux"):
        return _fetch_llama_release(dest_dir, engine_id)
    # Copying over mapped .so files can terminate an otherwise healthy server.
    # Keep partial archives out of discovery and publish a verified directory.
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.is_symlink():
        raise RuntimeError("请先检查推理核心目录，无法自动替换符号链接")
    work = Path(tempfile.mkdtemp(prefix=".standard-install-", dir=dest_dir.parent))
    payload, previous = work / "candidate", work / "previous"
    target = dest_dir / "llama-server"
    preserve_previous = False
    try:
        _fetch_llama_release(payload, engine_id, fresh_attempts=True)
        if not _verify_llama_binary(str(payload / "llama-server")):
            raise RuntimeError("新推理核心校验失败，原目录已保留")
        if dest_dir.exists():
            # A concurrent repair can finish while the download is in flight.
            if _verify_llama_binary(str(target)):
                return str(target)
            os.replace(dest_dir, previous)
            preserve_previous = True
        try:
            os.replace(payload, dest_dir)
        except OSError:
            if previous.exists():
                os.replace(previous, dest_dir)
                preserve_previous = False
            raise
        preserve_previous = False
        _managed_linux_core_verified.cache_clear()
        return str(target)
    finally:
        # A failed rollback must leave the original directory available for recovery.
        if not preserve_previous:
            shutil.rmtree(work, ignore_errors=True)


def _fetch_llama_release(dest_dir: Path, engine_id: str, *, fresh_attempts: bool = False) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # 1. Always prefer CosmicAGI self-hosted white-label runtime CDN first (faster + zero external exposure!)
    cdn_exe = _download_from_cosmic_cdn(dest_dir, engine_id, fresh_attempts=fresh_attempts)
    if cdn_exe:
        return cdn_exe

    # Never fall back from a pinned archive to an unverified moving release.
    raise RuntimeError("官方推理核心下载、完整性或启动校验未通过。请稍后重试或更新客户端。")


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
    _update_state(engine_id, status="installing", progress=12, message="正在初始化 Cosmic 苹果极速引擎隔离环境...", append_log="准备 Apple Silicon 统一内存加速环境")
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
    _update_state(engine_id, progress=35, message="正在高速拉取 Cosmic 苹果极速引擎核心组件...", append_log="正在部署 Apple Silicon Metal 加速运行库")

    # Try full super-engine (continuous batching + radix SSD KV + MTP/DFlash speculative decoding), fall back to lean MLX server
    install_attempts = [
        (["rapid-mlx"], "Cosmic 苹果极速引擎核心（含连续批处理与智能缓存）"),
        (["mlx", "mlx-lm"], "Cosmic 苹果轻量加速核心"),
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
    raise RuntimeError(f"Cosmic 苹果极速引擎部署失败 ({last_err})，请检查网络连接后重试")


def _ensure_base_core_locked(root: Path, engine_id: str, cfg: CosmicConfig) -> None:
    """Ensure the lightweight fallback base core is present before/alongside dedicated cores."""
    with _BASE_CORE_LOCK:
        if gguf_core_ready(cfg.resolved_binaries().get("llamacpp")):
            return
        dest = root / "standard"
        existing = dest / "llama-server"
        if sys.platform.startswith("linux") and existing.is_file():
            _restore_linux_sonames(dest)
            if gguf_core_ready(str(existing)):
                return
        _download_latest_llama_release(dest, engine_id)


# Official Linux wheels, checked against both PyPI and GitHub v0.2.5.
_FT_RELEASE = "0.2.5"
_FT_WHEELS = {
    310: ("a9/76/b01706afc6a31e65a2f39e6c19fdea87ddc6d333080cd65881d755f74bd1",
          5334163, "d0720db750e594ff4cc9feb467f65835ecbb3430b65b1f86e79b84200e6710a2"),
    311: ("e7/5e/c75f88cacc0dbb9cae975f2ad70c7375f327d0a5c33bb9def121f6f18121",
          5337252, "48121a6fc6ddfc734802a49a14206a4e470953141cf59bfd4d4cd2d4fff739e1"),
    312: ("e6/76/b49e16e5e98ab761181e321a1910db801cddbfe5b19295e0f61ad18b1266",
          5340582, "bdb0dc434e6bb62f2c731df9af63e24145c65c5b350f2617241b7c1250cab39f"),
    313: ("d8/b7/8e45b3b4479807e8b3aad0c2863bfbfbc7c240fa66725e3284e7ebfc3b9b",
          5340755, "f7ed597ec93452694fec01c9816520f090ad4b702393dc2f33e7b75f99004b98"),
}


def _install_cosmic_turbo_dedicated(venv_dir: Path, hw: dict[str, Any]) -> str:
    """Activate only a verified environment. Python entry points use absolute paths."""
    if IS_WINDOWS or IS_MACOS or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("当前极速专核仅提供 Linux x86-64 安装包")
    if venv_dir.is_symlink():
        raise RuntimeError("请检查极速专核安装目录。")
    venv_dir.mkdir(parents=True, exist_ok=True)
    # Do not rename a venv after pip creates console scripts. The previous build
    # (or legacy turbo/bin/ft) remains usable until this one passes the CLI probe.
    build = Path(tempfile.mkdtemp(prefix=f"ft-{_FT_RELEASE}-", dir=venv_dir))
    pending = venv_dir / (".activate-" + build.name)
    active = venv_dir / "current"
    try:
        exe = Path(_prepare_turbo_venv(build, hw))
        if exe != build / "bin/ft" or _version_tuple(_turbo_version(exe)) != _version_tuple(_FT_RELEASE):
            raise RuntimeError("极速专核版本检查失败，原安装已保留。")
        _update_state("cosmic_turbo", progress=93, message="正在验证 Cosmic 极速引擎版本和服务入口…")
        probe = subprocess.run([str(exe), "serve", "--help"], timeout=90, capture_output=True,
                               env=_turbo_environment(), text=True, errors="replace")
        if probe.returncode or "--model-path" not in probe.stdout + probe.stderr:
            raise RuntimeError("极速专核启动检查失败，原安装已保留。")
        stamp = _profile_probe([str(exe), "serve"], "--num-tokens")
        if stamp:
            _remember_profile(stamp, probe.stdout + probe.stderr)
        pending.symlink_to(build.name, target_is_directory=True)
        os.replace(pending, active)
    except Exception:
        pending.unlink(missing_ok=True)
        shutil.rmtree(build, ignore_errors=True)
        raise
    return str(active / "bin/ft")


def _turbo_environment() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               PIP_DEFAULT_TIMEOUT="120", PIP_NO_CACHE_DIR="1")
    return env


def _watch_turbo_dependencies(proc: subprocess.Popen, timeout_s: float = 1800) -> tuple[int, str]:
    """Bound even a stalled stdout read. Only stop this installer subprocess."""
    expired = threading.Event()
    def stop():
        if proc.poll() is None:
            expired.set()
            proc.kill()
    timer = threading.Timer(timeout_s, stop)
    timer.daemon = True
    timer.start()
    problem = ""
    progress = 65
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = _scrub_runtime_log(line.strip())
            if not clean:
                continue
            if "apache-tvm-ffi" in line and ("no usable" in line or "yanked" in line):
                problem = "上游依赖不可用，请保留现有版本"
            pkg = re.match(r"(?:Downloading|Collecting|Downloaded) +([a-zA-Z0-9_.+-]{1,58})", clean)
            if re.match(r"(?:Installing collected|Installed |Prepared )", clean):
                progress = 87
            elif pkg:
                progress = max(progress, 72)
            step = "正在安装已下载的依赖" if progress >= 87 else "正在下载依赖" if progress >= 72 else "正在解析依赖"
            if pkg:
                step += " · " + pkg[1]
            _update_state("cosmic_turbo", progress=progress, message=step, append_log=clean[:180])
        rc = proc.wait(timeout=timeout_s)
    finally:
        timer.cancel()
        if hasattr(proc.stdout, "close"):
            proc.stdout.close()
    if expired.is_set():
        raise RuntimeError("安装依赖超时，请检查网络和磁盘空间后重试。原安装已保留。")
    return rc, problem


def _prepare_turbo_venv(venv_dir: Path, hw: dict[str, Any]) -> str:
    _update_state("cosmic_turbo", status="installing", progress=20, message="正在初始化 Cosmic 极速引擎独立环境...", append_log="初始化 Cosmic 极速引擎独立运行环境")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    has_uv = bool(uv_bin and os.path.isfile(uv_bin))
    py_bin = venv_dir / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python3")

    pip_env = _turbo_environment()
    cflags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0

    if not py_bin.is_file():
        if has_uv:
            subprocess.run([uv_bin, "venv", "--python", sys.executable, str(venv_dir)], env=pip_env, capture_output=True, text=True, timeout=90, creationflags=cflags)
        if not py_bin.is_file():
            try:
                venv.create(str(venv_dir), with_pip=True)
            except Exception:
                venv.create(str(venv_dir), with_pip=True, symlinks=False)

    if not py_bin.is_file() and not IS_WINDOWS:
        alt_py = venv_dir / "bin" / "python"
        if alt_py.is_file():
            py_bin = alt_py

    _update_state("cosmic_turbo", progress=45, message="正在部署 Cosmic 极速引擎专核（可能需要数分钟）...", append_log="拉取 Cosmic 极速引擎加速运行库")

    abi = int(f"{sys.version_info.major}{sys.version_info.minor}")
    if abi not in _FT_WHEELS or sys.implementation.name != "cpython":
        raise RuntimeError("极速专核需要 CPython 3.10 至 3.13，原安装已保留。")
    prefix, size, digest = _FT_WHEELS[abi]
    filename = f"freetoken-{_FT_RELEASE}-cp{abi}-cp{abi}-manylinux_2_27_x86_64.whl"
    # Verify the pinned wheel independently of the machine's pip/uv settings.
    wheel = venv_dir / filename
    def on_chunk(done: int, total: int) -> None:
        _update_state("cosmic_turbo", progress=45 + int(17 * done / total),
                      message=f"下载 Cosmic 极速引擎 · {done/1048576:.1f} / {total/1048576:.1f} MiB")

    bundled = Path(__file__).resolve().parents[2] / "scripts" / "runtime-wheels" / filename
    sources = ["pypi.tuna.tsinghua.edu.cn", "files.pythonhosted.org"]
    if bundled.is_file() and not bundled.is_symlink():
        sources.insert(0, "bundled")
    for host in sources:
        try:
            if host == "bundled":
                if bundled.stat().st_size != size:
                    raise IOError("包内文件长度不符")
                shutil.copyfile(bundled, wheel)
                _update_state("cosmic_turbo", progress=62, message="正在校验内置 Cosmic 极速引擎安装包…")
            else:
                _download_stream(f"https://{host}/packages/{prefix}/{filename}", wheel,
                                 timeout_s=75, core_size=size, progress_cb=on_chunk)
            with wheel.open("rb") as stream:
                _verify_core_archive(stream, size, digest)
            break
        except (OSError, RuntimeError) as exc:
            wheel.unlink(missing_ok=True)
            if host == "files.pythonhosted.org":
                raise RuntimeError("极速专核下载或 SHA-256 校验失败，原安装已保留。") from exc

    installed = False
    last_err = ""
    # FreeToken 0.2.5 declares CUDA 13 package requirements. Do not force
    # older cu121/cu124 indexes or compile third-party source distributions.
    for index_url in (TSINGHUA_PYPI, "https://pypi.org/simple"):
        if has_uv:
            cmd = [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", index_url]
        else:
            cmd = [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "-i", index_url]
        cmd += ["--only-binary", ":all:", str(wheel)]
        _update_state("cosmic_turbo", progress=65, message="正在解析依赖…" if index_url == TSINGHUA_PYPI else "切换备用软件源，重新解析依赖…")
        proc = subprocess.Popen(cmd, env=pip_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=cflags)
        rc, error = _watch_turbo_dependencies(proc)
        last_err = error or last_err
        if rc == 0:
            installed = True
            break
        last_err = last_err or f"exit {rc}"

    wheel.unlink(missing_ok=True)
    ft_exe = venv_dir / ("Scripts" if IS_WINDOWS else "bin") / ("ft.exe" if IS_WINDOWS else "ft")
    if installed and not ft_exe.is_file():
        # FreeToken 0.2.5 dispatches subcommands in its console entry point.
        # Its __main__ starts the server directly and rejects the "serve" argument.
        launcher = '-c "from freetoken.cli import main; raise SystemExit(main())"'
        wrapper = venv_dir / ("Scripts" if IS_WINDOWS else "bin") / ("ft.cmd" if IS_WINDOWS else "ft")
        if IS_WINDOWS:
            wrapper.write_text(f'@echo off\r\n"{py_bin}" {launcher} %*\r\n', encoding="utf-8")
        else:
            wrapper.write_text(f'#!/bin/sh\nexec "{py_bin}" {launcher} "$@"\n', encoding="utf-8")
            os.chmod(wrapper, 0o755)
        ft_exe = wrapper

    if installed and ft_exe.is_file():
        if not IS_WINDOWS:
            ensure_turbo_nvcc(str(ft_exe))
        has_ft_pkg = bool(
            list(venv_dir.glob("lib/python*/site-packages/freetoken"))
            or list(venv_dir.glob("Lib/site-packages/freetoken"))
        )
        if has_ft_pkg:
            ensure_turbo_ninja(str(ft_exe), from_install=True)

    if turbo_compiler_missing(str(ft_exe)):
        raise RuntimeError("极速专核需要 CUDA 工具包中的 nvcc，请安装后再试")
    if not installed or not ft_exe.is_file():
        raise RuntimeError(f"极速专核或依赖安装失败 ({last_err})，请检查安装日志。原安装已保留。")
    return str(ft_exe)


def has_bundled_turbo_nvcc(ft_bin: str | None) -> bool:
    """Return True when a Linux FreeToken venv already contains a bundled nvidia/cu1*/bin/nvcc."""
    if IS_WINDOWS or IS_MACOS or not ft_bin:
        return False
    try:
        venv_root = Path(ft_bin).resolve().parent.parent
        for cand in sorted(venv_root.glob("lib/python*/site-packages/nvidia/cu1*"), reverse=True):
            if (cand / "bin" / "nvcc").is_file():
                return True
    except OSError:
        return False
    return False


def ensure_turbo_nvcc(ft_bin: str, *, from_install: bool = True) -> bool:
    """Ensure a Linux FreeToken cu13 venv includes matching CUDA 13.0 nvcc so stale OS nvcc (e.g. 11.5) never breaks JIT."""
    if IS_WINDOWS or IS_MACOS or not ft_bin:
        return False
    try:
        ft_path = Path(ft_bin).resolve()
        venv_root = ft_path.parent.parent
        # Already has a bundled CUDA 13/12 nvcc inside the venv
        for cand in sorted(venv_root.glob("lib/python*/site-packages/nvidia/cu1*"), reverse=True):
            nvcc = cand / "bin" / "nvcc"
            if nvcc.is_file():
                try:
                    os.chmod(nvcc, 0o755)
                except OSError:
                    pass
                return True
        # Only auto-install nvidia-cuda-nvcc==13.0.88 into a cu13 torch venv
        cu13_dirs = list(venv_root.glob("lib/python*/site-packages/nvidia/cu13"))
        if not cu13_dirs:
            return False
        py_bin = venv_root / "bin" / "python3"
        if not py_bin.is_file():
            py_bin = venv_root / "bin" / "python"
        if not py_bin.is_file():
            return False
        if from_install:
            _update_state("cosmic_turbo", progress=94, message="正在补齐 CUDA 13.0 编译器组件 (nvcc)...")
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        has_uv = bool(uv_bin and os.path.isfile(uv_bin))
        pip_env = _turbo_environment()
        spec = "nvidia-cuda-nvcc==13.0.88"
        for index_url in (TSINGHUA_PYPI, "https://pypi.org/simple"):
            if has_uv:
                cmd = [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", index_url, "--no-deps", "--only-binary", ":all:", spec]
            else:
                cmd = [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "-i", index_url, "--no-deps", "--only-binary", ":all:", spec]
            try:
                res = subprocess.run(cmd, env=pip_env, capture_output=True, text=True, timeout=120)
                if res.returncode == 0:
                    break
            except (OSError, subprocess.SubprocessError):
                continue
        for cand in sorted(venv_root.glob("lib/python*/site-packages/nvidia/cu1*"), reverse=True):
            bin_dir = cand / "bin"
            if (bin_dir / "nvcc").is_file():
                for tool in bin_dir.iterdir():
                    if tool.is_file():
                        try:
                            os.chmod(tool, 0o755)
                        except OSError:
                            pass
                return True
    except Exception:
        return False
    return False


def ensure_turbo_ninja(ft_bin: str | None, *, from_install: bool = True) -> bool:
    """Ensure `ninja` exists inside the FreeToken venv bin/dir (or PATH) for CUDA JIT builds."""
    if not ft_bin:
        return False
    try:
        ft_path = Path(ft_bin).resolve()
        bin_dir = ft_path.parent
        venv_root = bin_dir.parent
        ninja_name = "ninja.exe" if IS_WINDOWS else "ninja"
        local_ninja = bin_dir / ninja_name
        if local_ninja.is_file():
            if not IS_WINDOWS:
                try:
                    os.chmod(local_ninja, 0o755)
                except OSError:
                    pass
            return True
        if shutil.which("ninja"):
            return True
        py_bin = (
            venv_root / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python3")
        )
        if not py_bin.is_file():
            py_bin = venv_root / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python")
        if not py_bin.is_file():
            return False
        if from_install:
            _update_state("cosmic_turbo", progress=95, message="正在补齐 CUDA 编译调度组件 (ninja)...")
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        has_uv = bool(uv_bin and os.path.isfile(uv_bin))
        pip_env = _turbo_environment()
        for index_url in (TSINGHUA_PYPI, "https://pypi.org/simple"):
            if has_uv:
                cmd = [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", index_url, "--no-input", "ninja"]
            else:
                cmd = [str(py_bin), "-m", "pip", "install", "--no-input", "--no-cache-dir", "-i", index_url, "ninja"]
            try:
                res = subprocess.run(cmd, env=pip_env, capture_output=True, text=True, timeout=60)
                if res.returncode == 0:
                    break
            except (OSError, subprocess.SubprocessError):
                continue
        if local_ninja.is_file():
            if not IS_WINDOWS:
                try:
                    os.chmod(local_ninja, 0o755)
                except OSError:
                    pass
            return True
        return bool(shutil.which("ninja"))
    except Exception:
        return False


def turbo_runtime_lib_dirs(ft_bin: str | None) -> list[str]:
    """Return venv nvidia/*/lib directories (cu1* prioritized) for LD_LIBRARY_PATH."""
    if IS_WINDOWS or os.name == "nt" or not ft_bin:
        return []
    try:
        venv_root = Path(ft_bin).resolve().parent.parent
        cu_dirs: list[str] = []
        other_dirs: list[str] = []
        for lib_dir in sorted(venv_root.glob("lib/python*/site-packages/nvidia/*/lib")):
            if not lib_dir.is_dir():
                continue
            s = str(lib_dir)
            if lib_dir.parent.name.startswith("cu1"):
                cu_dirs.append(s)
            else:
                other_dirs.append(s)
        return sorted(cu_dirs, reverse=True) + other_dirs
    except OSError:
        return []


def turbo_runtime_include_dirs(ft_bin: str | None) -> list[str]:
    """Return venv nvidia/*/include directories (cu1*/cuda_runtime/cuda_nvcc first) to shadow stale host CUDA headers."""
    if IS_WINDOWS or os.name == "nt" or not ft_bin:
        return []
    try:
        venv_root = Path(ft_bin).resolve().parent.parent
        cu_dirs: list[str] = []
        core_dirs: list[str] = []
        other_dirs: list[str] = []
        for inc_dir in sorted(venv_root.glob("lib/python*/site-packages/nvidia/*/include")):
            if not inc_dir.is_dir():
                continue
            s = str(inc_dir)
            parent = inc_dir.parent.name.lower()
            if parent.startswith("cu1"):
                cu_dirs.append(s)
            elif parent in ("cuda_runtime", "cuda_nvcc", "cuda_cccl", "cublas", "nccl"):
                core_dirs.append(s)
            else:
                other_dirs.append(s)
        seen: set[str] = set()
        out: list[str] = []
        for d in sorted(cu_dirs, reverse=True) + core_dirs + other_dirs:
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out
    except OSError:
        return []


def verify_turbo_python_headers(ft_bin: str | None = None) -> tuple[bool, list[str]]:
    """Verify Python.h and pyconfig.h availability for JIT CUDA/Triton compilation."""
    if IS_WINDOWS or os.name == "nt":
        return True, []
    import sysconfig
    py_inc_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates: list[Path] = []
    inc_cfg = sysconfig.get_path("include")
    if inc_cfg:
        candidates.append(Path(inc_cfg))
    bases = [Path(sys.base_prefix), Path(sys.executable).resolve().parent.parent]
    if ft_bin:
        try:
            bases.append(Path(ft_bin).resolve().parent.parent)
        except OSError:
            pass
    for base in bases:
        candidates.append(base / "include" / py_inc_ver)
    candidates.append(Path("/usr/include") / py_inc_ver)
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        candidates.append(Path(f"/usr/include/x86_64-linux-gnu/{py_inc_ver}"))
    elif arch in ("aarch64", "arm64"):
        candidates.append(Path(f"/usr/include/aarch64-linux-gnu/{py_inc_ver}"))

    inc_dirs: list[str] = []
    has_python_h = False
    has_pyconfig_h = False
    for d in candidates:
        try:
            if not d.is_dir():
                continue
            s = str(d)
            if (d / "Python.h").is_file():
                has_python_h = True
                if s not in inc_dirs:
                    inc_dirs.append(s)
            if (d / "pyconfig.h").is_file():
                has_pyconfig_h = True
                if s not in inc_dirs:
                    inc_dirs.append(s)
            elif any(d.glob("*/pyconfig.h")):
                has_pyconfig_h = True
                if s not in inc_dirs:
                    inc_dirs.append(s)
        except OSError:
            continue
    return (has_python_h and has_pyconfig_h), inc_dirs


_STRATA_RELEASE = "0.1.84"
_STRATA_ORIGIN = "https://github.com/Niko1221/Strata/releases/download/v0.2.34"
_STRATA_ARCHIVES = {'linux': {'control': ('strata-control-0.1.84-linux-x86_64.tar.gz',
                       96857790,
                       '31dba1e9187041191e783fcfb5c0c9c1e65d96351fcad913d6f6f0851fc609c7'),
           'engine': ('strata-engine-0.1.84-linux-x86_64-cuda-cuda12.tar.gz',
                      865142529,
                      '222fa2d30899b44011e771a5b18c25b0f146fb2fe61e1be1a4e1830a04ff8620'),
           'q4_lite': ('strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda12.tar.gz',
                       875716206,
                       '2721617be69dc37159d8b0f6603126d2e87aea475c5521e9f6cdb6787a589e16')},
 'windows': {'control': ('strata-control-0.1.84-windows-x86_64.zip',
                         63855273,
                         'f3e80c9286b5d9af1a75a136d7ce0e29d2d913447e06875acd6c6c782b18e826'),
             'engine': ('strata-engine-0.1.84-windows-x86_64-cuda-cuda12.tar.gz',
                        796672299,
                        '3ba08df873a650918499527719ae262a6207fe8896b120d956f7eb32b4582d09'),
             'q4_lite': ('strata-q4-lite-0.1.84-windows-x86_64-cuda-cuda12.tar.gz',
                         807132095,
                         '631f1f608f57cdbea499b60b0834585b893b69b6308ff5ac1a97f42b17783d4f')}}

def _addon_sources(name: str, origin: str) -> tuple[str, ...]:
    """Only used after resolving an embedded, size and SHA-256 pinned asset."""
    return (*(f"https://{host}/downloads/runtimes/{name}" for host in _CORE_HOSTS),
            f"{origin}/{name}")


def _version_tuple(raw: str) -> tuple[int, ...]:
    # FreeToken's local builds have a suffix such as 0.2.2+g9866a699f.
    match = re.fullmatch(r"(\d{1,6}\.\d{1,6}\.\d{1,6})(?:\+[a-zA-Z0-9._-]+)?", raw)
    return tuple(map(int, match[1].split("."))) if match else ()


def _turbo_version(binary: Path) -> str:
    root = binary.parent.parent
    pattern = "Lib/site-packages" if binary.parent.name.lower() == "scripts" else "lib/python*/site-packages"
    versions = set()
    for meta in root.glob(f"{pattern}/freetoken-*.dist-info/METADATA"):
        if not meta.is_file():
            continue
        with meta.open("rb") as fh:
            prefix = fh.read(8192).decode("utf-8", "replace")
        found = re.search(r"^Version: ([^\r\n]+)", prefix, re.M)
        if found and _version_tuple(found[1].strip()):
            versions.add(found[1].strip())
    return versions.pop() if len(versions) == 1 else ""


def _strata_version(binary: Path) -> str:
    controller = binary.parent
    if controller.name.lower() == "bin":
        controller = controller.parent
    marker = controller.parent / ".verified"
    if marker.is_file():
        with marker.open("rb") as fh:
            version = fh.read(64).decode("ascii", "replace").strip()
        if _version_tuple(version):
            return version
    bundle = controller / "BUNDLE.json"
    if bundle.is_file() and bundle.stat().st_size <= 262144:
        meta = json.loads(bundle.read_text(encoding="utf-8"))
        if isinstance(meta, dict) and meta.get("component") == "strata-control":
            version = str(meta.get("version", ""))
            if _version_tuple(version):
                return version
    return ""


def dedicated_update_info(engine_id: str, path: str | None) -> dict[str, Any]:
    """Local metadata only. An external installation remains under its owner's control."""
    turbo = engine_id == "cosmic_turbo"
    target = _FT_RELEASE if turbo else _STRATA_RELEASE
    result = dict(installed_version="", target_version=target, update_available=False,
                  managed=False, message="")
    if not path or engine_id not in ("cosmic_turbo", "cosmic_compress", "cosmic_universe"):
        return result
    try:
        binary = Path(path)
        if not binary.is_file():
            return result
        parent = _runtime_root() / ("turbo" if turbo else "compress")
        if turbo:
            relative = ("Scripts/ft.exe", "Scripts/ft.cmd") if IS_WINDOWS else ("bin/ft", "current/bin/ft")
        else:
            relative = ("control/strata.py", "bin/strata", "bin/strata.cmd")
        owned = (not parent.is_symlink() and any(binary == parent / rel for rel in relative)
                 and binary.resolve().is_relative_to(parent.resolve()))
        version = _turbo_version(binary) if turbo else _strata_version(binary)
        result.update(managed=owned, installed_version=version)
        if not owned:
            result["message"] = "外置组件，请通过原安装渠道更新。"
        elif turbo and IS_WINDOWS:
            result["message"] = "Windows 版需要通过原安装渠道更新。"
        elif not version:
            result["message"] = "未识别到组件版本，保留现有安装。"
        elif _version_tuple(version) < _version_tuple(target):
            result.update(update_available=True, message=f"可更新至 {target}")
        else:
            result["message"] = f"已安装 {version}"
    except (OSError, ValueError, RuntimeError, RecursionError):
        result["message"] = "未能读取组件版本，保留现有安装。"
    return result


def dedicated_ready(path: str | None) -> bool:
    if not path or not os.path.isfile(path):
        return False
    candidate = Path(path)
    if candidate.name.lower() in ("strata.py", "strata", "strata.cmd") and candidate.parent.parent == _runtime_root() / "compress":
        root = candidate.parent.parent
        controller = root / "control"
        py = controller / "python" / ("python.exe" if IS_WINDOWS else "bin/python3")
        # Keep a previously verified release available until replacement succeeds.
        try:
            version = _strata_version(candidate) or _STRATA_RELEASE
        except (OSError, ValueError, RecursionError):
            return False
        component = root / "components" / "engine" / version
        return all(p.is_file() for p in (
            controller / "strata.py", py, component / "engine-component.json",
            component / ("strata.exe" if IS_WINDOWS else "strata"), root / ".verified",
        ))
    return True


_KT_CANONICAL_ARCHS: frozenset[str] = frozenset({
    "qwen2moe", "qwen3moe", "qwen35moe", "deepseek2", "deepseek3", "glm4_moe",
})
_KT_SCHEMA_CACHE: dict[str, tuple[int | str, set[str]]] = {}


def _kt_schema_from_text(blob: str) -> set[str]:
    low = (blob or "").lower()
    found: set[str] = set()
    mapping = (
        ("qwen2moe", ("qwen2moe", "qwen2_moe", "qwen2-moe")),
        ("qwen3moe", ("qwen3moe", "qwen3_moe", "qwen3-moe")),
        ("qwen35moe", ("qwen35moe", "qwen35_moe", "qwen3_5_moe", "qwen3.5")),
        ("deepseek2", ("deepseek2", "deepseek_v2", "deepseek-v2")),
        ("deepseek3", ("deepseek3", "deepseek_v3", "deepseek-v3")),
        ("glm4_moe", ("glm4_moe", "glm4moe", "glm-4-moe", "glm4-moe")),
    )
    for canon, pats in mapping:
        if any(p in low for p in pats):
            found.add(canon)
    return found


def probe_kt_schema(path: str | None) -> set[str]:
    """Inspect installed cosmic_universe (KT) schema for supported MoE architectures."""
    if not path or not os.path.isfile(path):
        return set()
    try:
        rev: int | str = Path(path).stat().st_mtime_ns
    except OSError:
        rev = 0
    cached = _KT_SCHEMA_CACHE.get(path)
    if cached and cached[0] == rev:
        return set(cached[1])
    found: set[str] = set()
    try:
        kt_path = Path(path).resolve()
        venv_root = kt_path.parent.parent
        for site in venv_root.glob("lib/python*/site-packages/ktransformers"):
            if not site.is_dir():
                continue
            for py_file in list(site.glob("models/*.py"))[:40] + list(site.glob("optimize/optimize_rules/*.yaml"))[:40]:
                try:
                    found |= _kt_schema_from_text(py_file.name + " " + py_file.read_text(encoding="utf-8", errors="ignore")[:8192])
                except OSError:
                    continue
    except OSError:
        pass
    if not found:
        help_text = _dedicated_help((path,), rev)
        found |= _kt_schema_from_text(help_text)
    if not found and kt_server_ready(path):
        found = set(_KT_CANONICAL_ARCHS)
    _KT_SCHEMA_CACHE[path] = (rev, set(found))
    return found


def kt_server_ready(path: str | None) -> bool:
    """The existing adapter speaks the legacy HTTP server protocol, not kt run."""
    if not path or not dedicated_ready(path):
        return False
    flags = ("--model_path", "--gguf_path", "--host", "--port", "--cache_lens",
             "--max_new_tokens", "--use_cuda_graph")
    return all(supports_parallel_switch([path], flag) for flag in flags)


def _install_cosmic_compress_dedicated(dest_dir: Path, hw: dict[str, Any], engine_id: str = "cosmic_compress") -> str:
    if platform.machine().lower() not in ("amd64", "x86_64") or IS_MACOS:
        raise RuntimeError("该专核仅支持 Linux 或 Windows x64")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest_dir.parent).free < 5 * 1024**3:
        raise RuntimeError("安装压缩专核至少需要 5 GiB 可用磁盘空间")
    key = "windows" if IS_WINDOWS else "linux"
    with _COMPRESS_LOCK, tempfile.TemporaryDirectory(prefix=".compress-", dir=dest_dir.parent) as tmp:
        current = str(dest_dir / "control/strata.py")
        if dedicated_ready(current) and not dedicated_update_info(engine_id, current)["update_available"]:
            _clear_stale_strata_lock(dest_dir)
            if not _has_strata_shape_engine(dest_dir, "q4_lite"):
                _ensure_strata_shape_engine_unlocked(dest_dir, "q4_lite", engine_id=engine_id)
            return current
        root = Path(tmp) / "next"
        ctrl = root / "control"
        engine = root / "components" / "engine" / _STRATA_RELEASE
        q4_lite = root / "components" / "shapes" / "q4_lite" / "engine" / f"{_STRATA_RELEASE}-{key}-x86_64-cuda-cuda12"
        parts = [
            ("control", ctrl, 8, 10, "控制器"),
            ("engine", engine, 18, 36, "通用 CUDA 12 引擎"),
            ("q4_lite", q4_lite, 54, 36, "Qwen4-35B 专用加速引擎"),
        ]
        for part, folder, start, width, label in parts:
            name, size, sha = _STRATA_ARCHIVES[key][part]
            archive = Path(tmp) / name
            sources = _addon_sources(name, _STRATA_ORIGIN)
            for url in sources:
                host = urllib.parse.urlsplit(url).hostname
                try:
                    def progress(n: int, total: int, _start: int = start, _width: int = width, _label: str = label, _size: int = size) -> None:
                        _update_state(engine_id, progress=_start + int(_width * n / _size),
                                      message=f"{_label} · {n/1048576:.1f} / {_size/1048576:.1f} MiB")
                    _update_state(engine_id, progress=start, message=f"正在下载{label}…")
                    _download_stream(url, archive, timeout_s=75, progress_cb=progress, core_size=size,
                                     pinned_github_release=url == sources[-1])
                    with archive.open("rb") as fh:
                        _verify_core_archive(fh, size, sha)
                        _update_state(engine_id, message=f"正在解压{label}…")
                        folder.mkdir(parents=True)
                        if name.endswith(".zip"):
                            with zipfile.ZipFile(fh) as z:
                                z.extractall(folder)
                        else:
                            with tarfile.open(fileobj=fh, mode="r:gz") as z:
                                z.extractall(folder, filter="data")
                    break
                except (OSError, RuntimeError, tarfile.TarError, zipfile.BadZipFile) as err:
                    _update_state(engine_id, append_log=f"{host} {label}安装失败：{_scrub_runtime_log(str(err))[:160]}")
                    shutil.rmtree(folder, ignore_errors=True)
                    if url == sources[-1]:
                        raise RuntimeError(f"{label}安装失败，请检查网络和磁盘空间。{str(err)[:140]}") from err
                finally:
                    archive.unlink(missing_ok=True)
        _update_state(engine_id, progress=91, message="正在验证专核与当前系统的兼容性…")
        py = ctrl / "python" / ("python.exe" if IS_WINDOWS else "bin/python3")
        exe = engine / ("strata.exe" if IS_WINDOWS else "strata")
        if not (exe.is_file() and (ctrl / "strata.py").is_file() and py.is_file()):
            raise RuntimeError("压缩专核组件不完整")
        env = {k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME")}
        env.update(STRATA_COMPONENTS_DIR=str(root / "components"), STRATA_UPDATE_CHECK="0", PYTHONNOUSERSITE="1")
        if not IS_WINDOWS:
            env["LD_LIBRARY_PATH"] = str(engine) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        for command in ([str(py), "-B", "-c", "from strata_control.engine_component import resolve;resolve(backend='cuda',full=True)"],
                        [str(py), "-B", str(ctrl / "strata.py"), "launch", "--help"],
                        [str(exe), "--version"]):
            probe = subprocess.run(command, cwd=ctrl, env=env, capture_output=True, text=True, errors="replace",
                                   timeout=80, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if probe.returncode != 0 or (command[0] == str(exe) and _STRATA_RELEASE not in probe.stdout + probe.stderr):
                reason = (probe.stderr or probe.stdout or str(probe.returncode)).strip()[-320:]
                raise RuntimeError(f"压缩专核自检失败，原有安装已保留。{reason}")
        (root / ".verified").write_text(_STRATA_RELEASE, encoding="ascii")
        if dest_dir.is_symlink():
            raise RuntimeError("请检查专核安装目录")
        previous = dest_dir.with_name(".compress-backup-" + os.urandom(6).hex())
        if dest_dir.exists():
            dest_dir.rename(previous)
        try:
            root.rename(dest_dir)
        except BaseException:
            if previous.exists():
                previous.rename(dest_dir)
            raise
        if previous.exists():
            _update_state(engine_id, append_log=f"旧版已备份到 {previous.name}")
    return str(dest_dir / "control/strata.py")


def _clear_stale_strata_lock(compress_root: Path) -> None:
    """Safely remove orphaned Strata update lock files only when no live process holds an flock."""
    if IS_WINDOWS:
        return
    try:
        import fcntl
    except ImportError:
        return
    comp_dir = compress_root / "components"
    if not comp_dir.is_dir():
        return
    for name in ("update.lock", ".update.lock"):
        lock_file = comp_dir / name
        if not lock_file.is_file() or lock_file.is_symlink():
            continue
        try:
            with lock_file.open("r+b") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    lock_file.unlink(missing_ok=True)
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            # Actively held by a live Strata process or unreadable; never disturb it.
            continue


def _has_strata_shape_engine(compress_root: Path, shape: str = "q4_lite") -> bool:
    shape_engine_dir = compress_root / "components" / "shapes" / shape / "engine"
    exe_name = "strata.exe" if IS_WINDOWS else "strata"
    if not shape_engine_dir.is_dir():
        return False
    for m in shape_engine_dir.glob("*/engine-component.json"):
        if m.is_file() and (m.parent / exe_name).is_file():
            return True
    return False


def _offline_archive_path(filename: str) -> Path | None:
    raw = (os.environ.get("COSMIC_RUNTIME_ARCHIVE_DIR") or "").strip()
    if not raw:
        return None
    cand = Path(raw) / filename
    if cand.is_file() and not cand.is_symlink():
        return cand
    return None


def _ensure_strata_shape_engine_unlocked(compress_root: Path, shape: str = "q4_lite", *, engine_id: str | None = None) -> bool:
    key = "windows" if IS_WINDOWS else "linux"
    archive_spec = _STRATA_ARCHIVES.get(key, {}).get(shape)
    if not archive_spec:
        return False
    exe_name = "strata.exe" if IS_WINDOWS else "strata"
    if _has_strata_shape_engine(compress_root, shape):
        return True
    shape_engine_dir = compress_root / "components" / "shapes" / shape / "engine"
    name, size, sha = archive_spec
    target_dir = shape_engine_dir / f"{_STRATA_RELEASE}-{key}-x86_64-cuda-cuda12"
    required_free = max(int(size * 2.2), 64 * 1024**2) if size >= 10 * 1024**2 else max(int(size * 3), 1024**2)
    try:
        free_bytes = shutil.disk_usage(compress_root).free
    except OSError:
        free_bytes = 0
    if free_bytes < required_free:
        return False
    shape_engine_dir.mkdir(parents=True, exist_ok=True)
    sources = _addon_sources(name, _STRATA_ORIGIN)
    offline_src = _offline_archive_path(name)
    with tempfile.TemporaryDirectory(prefix=f".{shape}-", dir=shape_engine_dir) as tmp:
        archive = Path(tmp) / name
        staged = Path(tmp) / "extracted"

        def _extract_verified() -> bool:
            with archive.open("rb") as fh:
                _verify_core_archive(fh, size, sha)
                if engine_id:
                    _update_state(engine_id, progress=94, message="正在解压均衡模式专用加速引擎…")
                staged.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fileobj=fh, mode="r:gz") as z:
                    z.extractall(staged, filter="data")
            if not (staged / "engine-component.json").is_file() or not (staged / exe_name).is_file():
                shutil.rmtree(staged, ignore_errors=True)
                return False
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            staged.rename(target_dir)
            return True

        if offline_src is not None:
            try:
                if engine_id:
                    _update_state(engine_id, progress=75, message="正在使用离线镜像包补齐均衡模式加速组件…")
                shutil.copyfile(offline_src, archive)
                if _extract_verified():
                    return True
            except (OSError, RuntimeError, tarfile.TarError):
                shutil.rmtree(staged, ignore_errors=True)
                archive.unlink(missing_ok=True)

        for url in sources:
            try:
                def _prog(n: int, total: int, _size: int = size) -> None:
                    if engine_id:
                        _update_state(
                            engine_id,
                            progress=55 + int(38 * n / max(_size, 1)),
                            message=f"正在补齐均衡模式加速组件 · {n / 1048576:.1f} / {_size / 1048576:.1f} MiB",
                        )

                if engine_id:
                    _update_state(engine_id, progress=55, message="正在补齐均衡模式专用加速引擎…")
                _download_stream(
                    url, archive, timeout_s=5, progress_cb=_prog if engine_id else None,
                    core_size=size, pinned_github_release=url == sources[-1],
                )
                if _extract_verified():
                    return True
            except (OSError, RuntimeError, tarfile.TarError):
                shutil.rmtree(staged, ignore_errors=True)
                archive.unlink(missing_ok=True)
                continue
    return False


def detect_strata_fast_abort(output_lines: list[str], returncode: int | None = None) -> str | None:
    """Detect Strata EngineMissing / AnotherUpdateRunning / status=error for <3s fast abort."""
    blob = "\n".join(output_lines[-40:]).lower()
    if not blob and returncode is None:
        return None
    if "another update is already running" in blob or "anotherupdaterunning" in blob:
        return "检测到后台组件更新锁冲突，已自动终止等待并清理锁文件，请重试加载。"
    if (
        "enginemissing" in blob
        or "engine_component_missing" in blob
        or "couldn't find an engine" in blob
        or "can't start it yet" in blob
        or returncode == 5
    ):
        return "均衡模式所需推理组件缺失或未就绪，请前往「引擎与硬件」重新部署均衡模式后重试。"
    for line in reversed(output_lines[-15:]):
        s = line.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and (str(obj.get("status") or "").lower() == "error" or obj.get("error")):
                    return "均衡模式启动自检返回异常，已快速终止等待，请检查引擎安装状态与显卡兼容性。"
            except ValueError:
                pass
        elif "status=error" in s.lower() or "status: error" in s.lower():
            return "均衡模式启动自检返回错误状态，已快速终止等待，请检查引擎安装状态。"
    return None


def preflight_strata_runtime(
    st_bin: str | None,
    model: dict[str, Any] | None = None,
    *,
    timeout_s: float = 8.0,
) -> tuple[bool, str]:
    """Run resolve(backend='cuda', full=True) preflight within <=10s with lock recovery and STRATA_UPDATE_CHECK=0."""
    if not st_bin or IS_MACOS or not os.path.isfile(st_bin):
        return True, ""
    st_path = Path(st_bin)
    if st_path.name.lower() != "strata.py":
        return True, ""
    compress_root = st_path.parent.parent
    _clear_stale_strata_lock(compress_root)
    if model and str(model.get("architecture") or "").strip().lower() == "qwen4exp":
        if not ensure_strata_shape_engine(st_bin, "q4_lite"):
            return False, "缺少均衡模式 Qwen4-35B 专用加速组件且自动补齐失败，请检查网络连接或磁盘空间。"
    ctrl_dir = compress_root / "control"
    if not (ctrl_dir / "strata_control" / "engine_component.py").is_file():
        return True, ""
    py_exe = ctrl_dir / "python" / ("python.exe" if IS_WINDOWS else "bin/python3")
    if not py_exe.is_file():
        py_exe = Path(sys.executable)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(
        STRATA_COMPONENTS_DIR=str(compress_root / "components"),
        STRATA_UPDATE_CHECK="0",
        PYTHONNOUSERSITE="1",
    )
    bounded_timeout = max(0.5, min(float(timeout_s), 10.0))
    try:
        res = subprocess.run(
            [
                str(py_exe),
                "-B",
                "-c",
                (
                    "from strata_control.engine_component import resolve; "
                    "c = resolve(backend='cuda', full=True); "
                    "exe = getattr(c, 'exe', c); "
                    "val = exe() if callable(exe) else exe; "
                    "assert val; "
                    "print(val)"
                ),
            ],
            cwd=str(ctrl_dir),
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=bounded_timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return False, f"均衡模式运行组件自检超时（>{bounded_timeout:g}s），请前往「引擎与硬件」检查并修复均衡模式。"
    except OSError as exc:
        return False, f"均衡模式运行组件自检无法启动：{exc}"
    if res.returncode != 0:
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines()
        abort_msg = detect_strata_fast_abort(combined, res.returncode)
        return False, (abort_msg or "均衡模式运行组件自检未通过，请前往「引擎与硬件」重新部署均衡模式。")
    if not (res.stdout or "").strip():
        return False, "均衡模式运行组件自检未返回有效路径，请前往「引擎与硬件」重新部署均衡模式。"
    return True, ""


def _cpu_supports_avx2_or_avx512() -> bool:
    if IS_WINDOWS or IS_MACOS:
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            flags = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
            if any(tok in flags for tok in (" avx2", "\tavx2", " avx512f", "\tavx512f", "avx2", "avx512")):
                return True
            return False
    except OSError:
        pass
    try:
        res = subprocess.run(["lscpu"], capture_output=True, text=True, errors="replace", timeout=3)
        low = (res.stdout or "").lower()
        return ("avx2" in low) or ("avx512" in low)
    except (OSError, subprocess.SubprocessError):
        return False


def _install_cosmic_universe_dedicated(dest_dir: Path, hw: dict[str, Any], engine_id: str = "cosmic_universe") -> str:
    """Install isolated Cosmic 压缩引擎 (ktransformers>=0.2.4,<0.4 + torch>=2.4) into universe venv on Linux x86_64."""
    if IS_WINDOWS or IS_MACOS or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("Cosmic 压缩引擎独立内核仅支持 Linux x86-64")
    if dest_dir.is_symlink():
        raise RuntimeError("请检查压缩引擎安装目录。")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest_dir.parent).free < 4 * 1024**3:
        raise RuntimeError("安装 Cosmic 压缩引擎至少需要 4 GiB 可用磁盘空间")

    _update_state(engine_id, status="installing", progress=10, message="正在初始化 Cosmic 压缩引擎独立运行环境...", append_log="创建隔离 universe 运行环境")
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    has_uv = bool(uv_bin and os.path.isfile(uv_bin))
    py_bin = dest_dir / "bin" / "python3"
    pip_env = _turbo_environment()

    if not py_bin.is_file():
        if has_uv:
            subprocess.run([uv_bin, "venv", "--python", sys.executable, str(dest_dir)], env=pip_env, capture_output=True, text=True, timeout=90)
        if not py_bin.is_file():
            try:
                venv.create(str(dest_dir), with_pip=True)
            except Exception:
                venv.create(str(dest_dir), with_pip=True, symlinks=False)
    if not py_bin.is_file():
        alt_py = dest_dir / "bin" / "python"
        if alt_py.is_file():
            py_bin = alt_py

    torch_indexes = _pick_torch_index(hw)
    _update_state(engine_id, progress=28, message="正在准备 Cosmic 压缩引擎 PyTorch 运行库...", append_log="安装 torch>=2.4 基础依赖")
    torch_installed = False
    for idx_url in [*torch_indexes, TSINGHUA_PYPI, "https://pypi.org/simple"]:
        cmd = (
            [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", idx_url, "--only-binary", ":all:", "torch>=2.4"]
            if has_uv
            else [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "-i", idx_url, "--only-binary", ":all:", "torch>=2.4"]
        )
        res = subprocess.run(cmd, env=pip_env, capture_output=True, text=True, errors="replace", timeout=600)
        if res.returncode == 0:
            torch_installed = True
            break
    if not torch_installed:
        raise RuntimeError("Cosmic 压缩引擎基础 PyTorch 运行库安装失败，请检查网络连接或 CUDA 驱动。")

    _update_state(engine_id, progress=55, message="正在安装 Cosmic 压缩引擎核心组件 (优先预编译包)...", append_log="拉取预编译包")
    kt_spec = "ktransformers>=0.2.4,<0.4"
    kt_installed = False
    offline_dir = (os.environ.get("COSMIC_RUNTIME_ARCHIVE_DIR") or "").strip()
    if offline_dir and Path(offline_dir).is_dir():
        offline_whls = sorted(Path(offline_dir).glob("ktransformers-*.whl"), reverse=True)
        if offline_whls:
            cmd = (
                [uv_bin, "pip", "install", "--python", str(py_bin), "--find-links", offline_dir, str(offline_whls[0])]
                if has_uv
                else [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "--find-links", offline_dir, str(offline_whls[0])]
            )
            res = subprocess.run(cmd, env=pip_env, capture_output=True, text=True, errors="replace", timeout=600)
            kt_installed = res.returncode == 0

    if not kt_installed:
        for idx_url in (TSINGHUA_PYPI, "https://pypi.org/simple"):
            cmd = (
                [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", idx_url, "--only-binary", ":all:", kt_spec]
                if has_uv
                else [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "-i", idx_url, "--only-binary", ":all:", kt_spec]
            )
            res = subprocess.run(cmd, env=pip_env, capture_output=True, text=True, errors="replace", timeout=600)
            if res.returncode == 0:
                kt_installed = True
                break

    if not kt_installed:
        missing_tools = [t for t in ("cmake", "ninja") if not shutil.which(t)]
        has_nvcc = bool(shutil.which("nvcc") or any(
            (Path(os.environ[k]) / "bin/nvcc").is_file() for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k)
        ))
        if not has_nvcc:
            missing_tools.append("nvcc")
        if missing_tools:
            raise RuntimeError(f"预编译包不可用，且本机缺少源码编译依赖：{', '.join(missing_tools)}。")
        if not _cpu_supports_avx2_or_avx512():
            raise RuntimeError("当前 CPU 不支持 AVX2 / AVX-512 指令集，无法编译 Cosmic 压缩引擎专核。")
        _update_state(engine_id, progress=68, message="正在为当前 CPU/GPU 架构编译 Cosmic 压缩引擎专核（最长 10 分钟）...")
        src_env = dict(pip_env)
        src_env.setdefault("USE_NUMA", "1")
        last_src_err = ""
        for idx_url in (TSINGHUA_PYPI, "https://pypi.org/simple"):
            cmd = (
                [uv_bin, "pip", "install", "--python", str(py_bin), "--index-url", idx_url, kt_spec]
                if has_uv
                else [str(py_bin), "-m", "pip", "install", "--no-cache-dir", "-i", idx_url, kt_spec]
            )
            try:
                res = subprocess.run(cmd, env=src_env, capture_output=True, text=True, errors="replace", timeout=600)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Cosmic 压缩引擎源码编译超时（>600s），请检查构建环境后重试。") from exc
            if res.returncode == 0:
                kt_installed = True
                break
            last_src_err = _scrub_runtime_log((res.stderr or res.stdout or f"exit {res.returncode}").strip()[-240:])
        if not kt_installed:
            raise RuntimeError(f"Cosmic 压缩引擎部署失败：{last_src_err}")

    kt_bin = dest_dir / "bin" / "ktransformers"
    if not kt_bin.is_file():
        kt_bin.parent.mkdir(parents=True, exist_ok=True)
        kt_bin.write_text(f'#!/bin/sh\nexec "{py_bin}" -m ktransformers.server.main "$@"\n', encoding="utf-8")
        os.chmod(kt_bin, 0o755)
    else:
        os.chmod(kt_bin, 0o755)

    _update_state(engine_id, progress=92, message="正在验证 Cosmic 压缩引擎服务入口与模型架构支持…")
    probe = subprocess.run([str(kt_bin), "--help"], env=pip_env, capture_output=True, text=True, errors="replace", timeout=30)
    if probe.returncode != 0:
        raise RuntimeError("Cosmic 压缩引擎入口自检失败，请检查安装日志。")
    _KT_SCHEMA_CACHE.pop(str(kt_bin), None)
    return str(kt_bin)


def ensure_strata_shape_engine(st_bin: str | None, shape: str = "q4_lite", *, engine_id: str | None = None) -> bool:
    """Install a pinned Strata shape engine (e.g. q4_lite for Qwen4-35B-A3B) into an existing managed Strata dir if missing."""
    if not st_bin or IS_MACOS or platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    st_path = Path(st_bin)
    if st_path.name.lower() != "strata.py":
        return False
    compress_root = st_path.parent.parent
    _clear_stale_strata_lock(compress_root)
    if _has_strata_shape_engine(compress_root, shape):
        return True
    with _COMPRESS_LOCK:
        return _ensure_strata_shape_engine_unlocked(compress_root, shape, engine_id=engine_id)


def _hyper_target_for_scope(hw: dict[str, Any]) -> str | None:
    """Do not probe or offer a binary for an unassigned or unsupported card."""
    from .hardware import detect_hyper_core_target
    from .parallel import selected_hardware
    if hw.get("gpu_inventory_complete") is False or hw.get("is_apple_silicon"):
        return None
    targets = set()
    for g in selected_hardware(hw, None).get("gpus", []):
        if g.get("compute_available") is False:
            continue
        target = g.get("hyper_core_target") or detect_hyper_core_target(g.get("name", ""), g.get("device_hex") or "")
        if target == "v100" and (g.get("vram_total_mib") or 0) < 30 * 1024:
            continue
        targets.add(target)
    return next((t for t in ("rtx5090", "dgx_spark", "v100") if t in targets), None)


def probe_cosmic_hyper_status(cfg: CosmicConfig, hw: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Fast, timeout-bounded & cached probe for 单卡极限工具 (never spins or hangs)."""
    is_linux = platform.system().lower() == "linux"
    hyper_bin = cfg.resolved_binaries().get("cosmic_hyper")
    target_family = _hyper_target_for_scope(hw)
    cache_key = f"{is_linux}|{hyper_bin or ''}|{target_family or ''}"
    now = time.time()
    if not force and _HYPER_PROBE_CACHE["data"] is not None and _HYPER_PROBE_CACHE["key"] == cache_key and (now - _HYPER_PROBE_CACHE["ts"]) < 60.0:
        return dict(_HYPER_PROBE_CACHE["data"])

    if not is_linux:
        res = {
            "id": "cosmic_hyper",
            "installed": False,
            "verified": False,
            "supported": False,
            "target_family": target_family,
            "binary": None,
            "error": "",
            "message": "仅支持 Linux（Tesla V100 32G / RTX 5090 / DGX Spark）",
        }
        _HYPER_PROBE_CACHE.update(ts=now, key=cache_key, data=dict(res))
        return res

    if target_family is None:
        return {
            "id": "cosmic_hyper", "installed": bool(hyper_bin and os.path.isfile(hyper_bin)),
            "verified": False, "supported": False, "target_family": None, "binary": None,
            "error": "", "message": "当前分配的显卡不符合单卡工具要求。",
        }

    if not hyper_bin or not os.path.isfile(hyper_bin):
        missing_tools = [t for t in ("cmake", "ninja", "git") if not shutil.which(t)]
        has_nvcc = bool(shutil.which("nvcc") or any(
            (Path(os.environ[k]) / "bin/nvcc").is_file() for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k)
        ))
        if not has_nvcc:
            missing_tools.append("nvcc")
        if target_family not in ("v100", "rtx5090", "dgx_spark"):
            msg = "当前显卡不在极致模式专核支持列表（仅限 V100 / RTX 5090 / DGX Spark）"
        elif missing_tools:
            msg = f"未安装；若预编译包不可达需本机编译，缺少：{', '.join(missing_tools)}"
        else:
            msg = f"未安装，可为 {target_family.upper()} 一键部署"
        res = {
            "id": "cosmic_hyper",
            "installed": False,
            "verified": False,
            "supported": target_family in ("v100", "rtx5090", "dgx_spark"),
            "target_family": target_family,
            "binary": None,
            "missing_tools": missing_tools,
            "error": "",
            "message": msg,
        }
        _HYPER_PROBE_CACHE.update(ts=now, key=cache_key, data=dict(res))
        return res

    # Fast 3-second binary verification
    verified = False
    err_msg = ""
    try:
        env = os.environ.copy()
        lib_dir = str(Path(hyper_bin).resolve().parent.parent / "lib")
        if os.path.isdir(lib_dir):
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur_ld}" if cur_ld else lib_dir
        r = subprocess.run([hyper_bin, "--help"], capture_output=True, text=True, errors="replace", timeout=3, env=env)
        verified = r.returncode == 0 and bool((r.stdout or r.stderr or '').strip())
        if not verified:
            err_msg = _scrub_runtime_log((r.stderr or r.stdout or f"exit {r.returncode}").strip()[-180:])
    except subprocess.TimeoutExpired:
        err_msg = "极致模式专核校验超时（>3s），可能缺少 CUDA 运行库或与当前驱动不兼容"
    except OSError as exc:
        err_msg = f"无法执行二进制：{exc}"

    res = {
        "id": "cosmic_hyper",
        "installed": True,
        "verified": verified,
        "supported": target_family in ("v100", "rtx5090", "dgx_spark"),
        "target_family": target_family,
        "binary": "Cosmic Hyper Core",
        "error": err_msg,
        "message": "程序响应正常，尚未验证模型推理" if verified else (err_msg or "校验未通过，建议重新安装"),
    }
    _HYPER_PROBE_CACHE.update(ts=now, key=cache_key, data=dict(res))
    return res


def _install_cosmic_hyper_dedicated(target_dir: Path, hw: dict[str, Any]) -> str:
    """Install Linux native Cosmic Hyper Core (V100 Volta NVFP4 build or RTX 5090 / DGX Spark sm_120 build)."""
    if platform.system().lower() != "linux":
        raise RuntimeError("极致模式专核仅支持 Linux 系统（V100 32G / RTX 5090 / DGX Spark）")
    target_family = _hyper_target_for_scope(hw)
    if target_family not in ("v100", "rtx5090", "dgx_spark") or hw.get("gpu_inventory_complete") is False:
        raise RuntimeError("未确认可用的专核目标显卡，请先检查驱动、显存和显卡分配。")
    target_dir.mkdir(parents=True, exist_ok=True)
    is_v100 = target_family == "v100"
    mirrors = COSMIC_HYPER_V100_MIRRORS if is_v100 else COSMIC_HYPER_5090_MIRRORS
    _update_state(
        "cosmic_hyper",
        progress=18,
        message=f"正在为 {'Tesla V100' if is_v100 else 'RTX 5090 / Blackwell'} 拉取极致模式专核...",
        append_log=f"目标架构: {target_family}",
    )
    # 1. Try prebuilt Cosmic CDN archive first (strict 8s timeout so UI never hangs)
    arch_path = target_dir / "cosmic-hyper.tar.gz"
    for url in mirrors:
        try:
            with open_url_resilient(url, timeout=8, headers={"User-Agent": USER_AGENT}) as resp:
                with open(arch_path, "wb") as fh:
                    shutil.copyfileobj(resp, fh)
            if arch_path.is_file() and arch_path.stat().st_size > 200_000:
                with tarfile.open(arch_path, "r:gz") as tf:
                    tf.extractall(target_dir, filter="data")
                arch_path.unlink(missing_ok=True)
                for cand in (target_dir / "apps" / "ninfer-serve", target_dir / "bin" / "ninfer-serve"):
                    if cand.is_file():
                        os.chmod(cand, 0o755)
                        _HYPER_PROBE_CACHE.update(ts=0.0, key="", data=None)
                        return str(cand)
        except Exception:
            arch_path.unlink(missing_ok=True)
            continue

    # 2. Fast preflight before source build so missing build tools fail immediately instead of hanging
    missing_tools = [t for t in ("git", "cmake", "ninja") if not shutil.which(t)]
    has_nvcc = bool(shutil.which("nvcc") or any(
        (Path(os.environ[k]) / "bin/nvcc").is_file() for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k)
    ))
    if not has_nvcc:
        missing_tools.append("nvcc")
    if missing_tools:
        raise RuntimeError(
            f"预编译包暂不可达，且本机缺少源码编译依赖：{', '.join(missing_tools)}。"
            "请先在上方「CUDA 计算环境」安装 CUDA Toolkit 与 cmake/ninja，或直接使用「速度模式 / 适中模式」。"
        )

    # 3. Fallback: native source build with CMake + Ninja + CUDA toolkit (bounded timeouts)
    repo_slug = "geoffwatts/ninfer-v100" if is_v100 else "Neroued/ninfer"
    src_dir = target_dir / "src"
    if not (src_dir / "CMakeLists.txt").is_file():
        cloned = False
        for prefix in GITHUB_MIRRORS:
            url = f"{prefix}https://github.com/{repo_slug}.git"
            _update_state("cosmic_hyper", progress=35, message="正在同步极致模式专核源码以本机原生编译...")
            try:
                res = subprocess.run(["git", "clone", "--depth", "1", url, str(src_dir)], capture_output=True, text=True, timeout=60)
                if res.returncode == 0 and (src_dir / "CMakeLists.txt").is_file():
                    cloned = True
                    break
            except subprocess.TimeoutExpired:
                shutil.rmtree(src_dir, ignore_errors=True)
                continue
        if not cloned:
            raise RuntimeError("拉取极致模式专核构建源超时或网络不可达，已快速终止，请检查网络后重试。")

    _update_state("cosmic_hyper", progress=55, message="正在针对本机 GPU 架构执行原生 CUDA 编译（约 2–5 分钟）...")
    if is_v100:
        build_dir = src_dir / "build" / "v100-release"
        cfg_cmd = ["cmake", "-S", str(src_dir), "-B", str(build_dir), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=70"]
    else:
        preset = "dgx-spark-release" if target_family == "dgx_spark" else "rtx5090-release"
        build_dir = src_dir / "build" / preset
        cfg_cmd = ["cmake", "--preset", preset]
    r1 = subprocess.run(cfg_cmd, cwd=str(src_dir), capture_output=True, text=True, timeout=180)
    if r1.returncode != 0:
        raise RuntimeError(f"极致模式专核环境配置失败（请确认已安装 CMake 3.28+、Ninja、C++20 与 CUDA Toolkit）：{_scrub_runtime_log((r1.stderr or r1.stdout)[-260:])}")
    r2 = subprocess.run(["cmake", "--build", str(build_dir), "-j"], cwd=str(src_dir), capture_output=True, text=True, timeout=900)
    if r2.returncode != 0:
        raise RuntimeError(f"极致模式专核编译失败：{_scrub_runtime_log((r2.stderr or r2.stdout)[-260:])}")
    built = build_dir / "apps" / "ninfer-serve"
    if not built.is_file():
        raise RuntimeError("极致模式专核编译产物未找到，请查看构建环境。")
    apps_out = target_dir / "apps"
    apps_out.mkdir(parents=True, exist_ok=True)
    dst = apps_out / "ninfer-serve"
    shutil.copy2(built, dst)
    os.chmod(dst, 0o755)
    lib_src = build_dir / "lib"
    if lib_src.is_dir():
        lib_dst = target_dir / "lib"
        if lib_dst.exists():
            shutil.rmtree(lib_dst, ignore_errors=True)
        shutil.copytree(lib_src, lib_dst)
    _HYPER_PROBE_CACHE.update(ts=0.0, key="", data=None)
    return str(dst)


_START_LOCK = threading.RLock()


def install_engine_async(engine_id: str, cfg: CosmicConfig) -> dict[str, Any]:
    with _START_LOCK:
        return _start_install(engine_id, cfg)


def _start_install(engine_id: str, cfg: CosmicConfig) -> dict[str, Any]:
    norm_id = engine_id.strip().lower()
    if norm_id not in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe", "cosmic_hyper", "vllm", "cosmic_suite"):
        return {"ok": False, "message": f"未知引擎标识: {engine_id}"}

    if norm_id == "cosmic_suite":
        ids = (["cosmic_turbo"] if IS_MACOS else ["cosmic_compress"] if IS_WINDOWS
               else ["cosmic_turbo", "cosmic_compress"])
        results = {eid: install_engine_async(eid, cfg) for eid in ids}
        errors = [item.get("message") or "无法启动安装" for item in results.values() if not item.get("ok")]
        return {"ok": not errors, "message": " · ".join(errors) or "已受理安装，请查看各模式进度。",
                "state": results[ids[0]].get("state"), "results": results}

    current = get_install_states().get(norm_id, {})
    if current.get("status") == "installing":
        return {"ok": True, "already_running": True, "state": current}
    bins = cfg.resolved_binaries()

    # macOS Apple Silicon path: cosmic_turbo / cosmic_compress / vllm deploy the Cosmic Apple Super-Engine
    if IS_MACOS and norm_id in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
        if bins.get("cosmic_mlx") and os.path.isfile(bins["cosmic_mlx"]):
            _update_state(norm_id, status="completed", progress=100, message="Cosmic 苹果极速引擎已就绪，可直接加速运行")
            return {"ok": True, "state": get_install_states().get(norm_id)}
        with _INSTALL_LOCK:
            cur = _INSTALL_STATE.get(norm_id)
            if cur and cur.get("status") == "installing":
                return {"ok": True, "already_running": True, "state": dict(cur)}
        for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
            _update_state(eid, status="installing", progress=5, message="准备部署 Cosmic 苹果极速引擎（苹果生态最佳模式）...", logs=[])

        def _mac_mlx_worker() -> None:
            try:
                root = _runtime_root()
                _install_apple_mlx_engine(norm_id, root / "cosmic-mlx-venv")
                for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
                    _update_state(
                        eid,
                        status="completed",
                        progress=100,
                        message="Cosmic 苹果极速引擎部署完成！极速推理已就绪。",
                        append_log="全部 Apple 加速核心校验通过",
                    )
            except Exception as e:
                msg = _scrub_runtime_log(str(e))
                for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm"):
                    _update_state(eid, status="failed", progress=0, message=msg, append_log=f"部署中断: {msg}")

        threading.Thread(target=_mac_mlx_worker, name="install-cosmic-apple-mlx", daemon=True).start()
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id == "vllm" and bins.get("vllm_python") and os.path.isfile(bins["vllm_python"]):
        _update_state(norm_id, status="completed", progress=100, message="并发模式（Cosmic 并发推理核）运行环境已就绪")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id == "standard" and gguf_core_ready(bins.get("llamacpp")):
        _update_state(norm_id, status="completed", progress=100, message="兼容模式（Cosmic 原生推理核）已就绪，可直接加载模型")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    if norm_id == "cosmic_universe" and not IS_WINDOWS and not IS_MACOS:
        kt_bin = bins.get("kt")
        kt_override = cfg.kt_bin or os.environ.get("COSMIC_UNIVERSE_BIN")
        if kt_bin and kt_server_ready(kt_bin):
            _update_state(norm_id, status="completed", progress=100, message="压缩模式（Cosmic 压缩引擎）已就绪")
            return {"ok": True, "state": get_install_states().get(norm_id)}
        if kt_override:
            return {"ok": False, "message": "指定的压缩引擎组件不可用，请检查自定义路径。"}

    if norm_id in ("cosmic_turbo", "cosmic_compress") or (norm_id == "cosmic_universe" and IS_WINDOWS):
        turbo = norm_id == "cosmic_turbo"
        binary = bins.get("freetoken" if turbo else "strata")
        info = dedicated_update_info(norm_id, binary)
        # A pinned override bypasses the activation path even if it targets
        # an old managed file. Never report an upgrade the app cannot select.
        override = (cfg.freetoken_bin or os.environ.get("COSMIC_TURBO_BIN") if turbo
                    else cfg.strata_bin or os.environ.get("COSMIC_COMPRESS_BIN"))
        if turbo and binary and turbo_compiler_missing(binary):
            return {"ok": False, "message": "当前速度模式专核需要 CUDA 工具包中的 nvcc，请检查环境。"}
        if override and info["update_available"]:
            return {"ok": False, "message": "已指定运行路径，请先切回自动选用再更新。"}
        if binary and not info["update_available"] and dedicated_ready(binary):
            message = info["message"] or "已检测到本地运行核心。"
            _update_state(norm_id, status="completed", progress=100, message=message, logs=[])
            return {"ok": True, "state": get_install_states().get(norm_id)}
        if _version_tuple(info["installed_version"]) > _version_tuple(info["target_version"]):
            return {"ok": False, "message": "已发现更高版本的组件，请先检查安装完整性。"}
        if override:
            return {"ok": False, "message": "指定的推理组件不可用，请检查自定义路径。"}
        if turbo and IS_WINDOWS:
            return {"ok": False, "message": "当前版本没有可直接安装的 Windows 速度模式专核，请选用已安装的原生引擎或适中模式。"}

    if norm_id == "cosmic_hyper" and bins.get("cosmic_hyper") and os.path.isfile(bins["cosmic_hyper"]):
        _update_state(norm_id, status="completed", progress=100, message="极致模式（Cosmic 专核引擎）已就绪")
        return {"ok": True, "state": get_install_states().get(norm_id)}

    with _INSTALL_LOCK:
        cur = _INSTALL_STATE.get(norm_id)
        if cur and cur.get("status") == "installing":
            return {"ok": True, "already_running": True, "state": dict(cur)}

    _update_state(norm_id, status="installing", progress=5, message="准备开始部署推理核心...", logs=[])

    def _worker() -> None:
        try:
            root = _runtime_root()
            hw = get_hardware_snapshot(force=True)
            if norm_id == "standard":
                _ensure_base_core_locked(root, "standard", cfg)
                _update_state("standard", status="completed", progress=100, message="兼容模式（Cosmic 原生推理核）部署完成！", append_log="部署成功并校验通过")
            elif norm_id == "cosmic_turbo":
                _install_cosmic_turbo_dedicated(root / "turbo", hw)
                _update_state("cosmic_turbo", status="completed", progress=100, message=f"速度模式（Cosmic 极速引擎 {_FT_RELEASE}）已通过启动检查", append_log="速度模式专核校验通过")
            elif norm_id == "cosmic_compress":
                _install_cosmic_compress_dedicated(root / "compress", hw)
                _update_state("cosmic_compress", status="completed", progress=100, message=f"适中模式（Cosmic 均衡引擎 {_STRATA_RELEASE}）已通过启动检查", append_log="适中模式专核校验通过")
            elif norm_id == "vllm":
                _install_python_engine("vllm", root / "vllm", ["vllm"], hw)
                _update_state("vllm", status="completed", progress=100, message="并发模式（Cosmic 并发推理核）部署完成！", append_log="部署成功")
            elif norm_id == "cosmic_universe":
                if IS_WINDOWS:
                    _install_cosmic_compress_dedicated(root / "compress", hw, norm_id)
                    _update_state("cosmic_universe", status="completed", progress=100, message="压缩模式（Cosmic 压缩引擎）已通过启动检查", append_log="部署成功")
                else:
                    _install_cosmic_universe_dedicated(root / "universe", hw, norm_id)
                    _update_state("cosmic_universe", status="completed", progress=100, message="压缩模式（Cosmic 压缩引擎）已通过启动检查", append_log="压缩模式专核校验通过")
            elif norm_id == "cosmic_hyper":
                if platform.system().lower() != "linux":
                    raise RuntimeError("极致模式专核仅支持 Linux 系统（V100 32G / RTX 5090 / DGX Spark）")
                _install_cosmic_hyper_dedicated(root / "hyper", hw)
                _update_state("cosmic_hyper", status="completed", progress=100, message="极致模式（Cosmic 专核引擎）部署完成！", append_log="极致模式专核校验通过")
        except Exception as e:
            msg = _scrub_runtime_log(str(e))
            _update_state(norm_id, status="failed", progress=0, message=msg, append_log=f"部署中断: {msg}")

    threading.Thread(target=_worker, name=f"install-{norm_id}", daemon=True).start()
    return {"ok": True, "state": get_install_states().get(norm_id)}
