"""Optional Linux GPU test tools. Installation must never start a GPU workload."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .volta_install import _publish

BURN_REV = "0d19c94dcb2e9b6858b7586a4c327674cd67113b"
BURN_HASHES = {
    "Makefile": "65da796ec670fa5a46fd8e01e44c43aedd9bf1d6041e941eac1c07aa966e8902",
    "gpu_burn-drv.cpp": "99b7dac2fd742b65abc419738f7bc77e84f3ffe75e84f63562d14945f3206cb0",
    "compare.cu": "c0539e4c6f0494027be8083b25a0ee5a5f74f734d07e7bba99d354e5fee7e0ba",
    "LICENSE": "e1d2bdbb7db38b5f0acb9c90dd11b826ab31d1abaaaf109b6c3a7597552872f1",
}
NAMES = {"gpu_burn": "GPU Burn", "dcgm": "NVIDIA DCGM"}
_SYS = "/usr/bin:/bin"
_ENV = {"PATH": _SYS, "LC_ALL": "C"}
_CUDA_DOCS = "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html"
_DCGM_DOCS = "https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html"
_CUDA_KEYRING_PINS: dict[str, tuple[int, str]] = {
    "ubuntu2404": (4328, "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba"),
    "ubuntu2204": (4332, "d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df"),
    "ubuntu2004": (4328, "cf5ca9853118b9fb2b78dd2708786e1eb5ab14e39d738539281429428eb4efe"),
    "debian12": (4148, "e7f219eab6fe4819cdb5c15b98233dc3420302d9c00883219cd3d896857cf48d"),
}
_NVIDIA_REPO_HOSTS = ("developer.download.nvidia.cn", "developer.download.nvidia.com")
_REPO_HINT = ("如自动配置 NVIDIA 软件源失败，请按 NVIDIA 指南选择本机发行版和 x86_64，核实官方 cuda-keyring 并配置 CUDA 网络源。"
              "已有源请在终端执行 sudo apt-get update，成功后重试。")
_SERVICE_HINT = ("请在本机终端检查 systemctl status nvidia-dcgm。服务未启动时可执行 "
                 "sudo systemctl start nvidia-dcgm，再点「检查可用性」。")
# A successful probe belongs to one inventory and build only. Never run tools on a catalog GET.
_CHECKS: dict[str, tuple[str, float, str]] = {}
Progress = Callable[[int, str], None]


class InstallError(Exception):
    """Public messages only. System and network errors may contain private data."""


def _which(tool: str) -> bool:
    try:
        return bool(shutil.which(tool, path=_SYS))
    except TypeError:
        return bool(shutil.which(tool))


def _installed_dcgm(major: int) -> bool:
    if not _which("dcgmi") or not _which("dpkg-query"):
        return False
    try:
        result = subprocess.run(
            ["/usr/bin/dpkg-query", "-W", "-f=${Status}\\n", f"datacenter-gpu-manager-4-cuda{major}",
             f"datacenter-gpu-manager-4-proprietary-cuda{major}"],
            env=_ENV, capture_output=True, text=True, timeout=3,
        )
        return result.returncode == 0 and result.stdout.splitlines() == ["install ok installed"] * 2
    except (OSError, subprocess.SubprocessError):
        return False


def _matching_dcgm_base(major: int) -> bool:
    try:
        result = subprocess.run(
            ["/usr/bin/dpkg-query", "-W", "-f=${Status}", f"datacenter-gpu-manager-4-cuda{major}"],
            env=_ENV, capture_output=True, text=True, timeout=3,
        )
        return result.returncode == 0 and result.stdout.strip() == "install ok installed"
    except (OSError, subprocess.SubprocessError):
        return False


def _toolkit(cuda: dict, legacy: bool) -> str:
    path = str(cuda.get("nvcc_path") or "")
    options = [Path(path).parent.parent] if path else []
    options += sorted(Path("/usr/local").glob("cuda-*"), reverse=True)
    driver = re.match(r"^(\d+)\.(\d+)", str(cuda.get("driver_max_cuda") or ""))
    for root in options:
        if not re.fullmatch(r"/usr(?:/local/cuda(?:-\d+(?:\.\d+)?)?)?", str(root)):
            continue
        if not _has_development_files(root):
            continue
        version = str(cuda.get("nvcc_version") or "") if path and root / "bin/nvcc" == Path(path) else root.name[5:]
        release = re.match(r"^(\d+)\.(\d+)", version)
        if not release or (legacy and release[1] != "12"):
            continue
        if driver and tuple(map(int, release.groups())) > tuple(map(int, driver.groups())):
            continue
        return str(root)
    return ""


def _has_development_files(root: Path) -> bool:
    return (os.access(root / "bin/nvcc", os.X_OK) and
            any(all((root / include / name).is_file() for name in ("cuda.h", "cuda_runtime.h", "cublas_v2.h"))
                for include in ("include", "targets/x86_64-linux/include")) and
            any(all((root / lib / name).is_file() for name in ("libcublas.so", "libcudart.so"))
                for lib in ("lib64", "lib", "lib/x86_64-linux-gnu", "targets/x86_64-linux/lib")))


def _build_version(hw: dict) -> str:
    # GPU Burn builds a PTX kernel. Keep PTX no newer than the driver, including Volta on R580.
    match = re.match(r"^(12|13)\.(\d+)", str(hw.get("cuda_version") or ""))
    if not match:
        return ""
    minor = 8 if match[1] == "13" else min(int(match[2]), 8)
    return f"12.{6 if minor == 7 else minor}"


def _can_sudo_nopasswd() -> bool:
    if not _which("sudo"):
        return False
    try:
        r = subprocess.run(["/usr/bin/sudo", "-n", "true"], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=3, env=_ENV, cwd="/")
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _has_polkit_agent() -> bool:
    if not _which("pkexec") or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if not _which("pgrep"):
        return True
    try:
        r = subprocess.run(
            ["/usr/bin/pgrep", "-f",
             r"polkit.*agent|lxpolkit|xfce-polkit|mate-polkit|polkit-gnome|polkit-kde|gnome-shell|plasmashell"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=2, env=_ENV, cwd="/",
        )
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _detect_nvidia_repo_distro() -> str:
    try:
        text = Path("/etc/os-release").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip().strip('"').strip("'").lower()
    os_id = fields.get("ID", "")
    ver = fields.get("VERSION_ID", "")
    if os_id == "ubuntu":
        key = f"ubuntu{ver.replace('.', '')}"
        return key if key in _CUDA_KEYRING_PINS else ""
    if os_id == "debian":
        major = ver.split(".", 1)[0]
        key = f"debian{major}"
        return key if key in _CUDA_KEYRING_PINS else ""
    return ""


def _apt_requirements() -> str:
    if not all(_which(t) for t in ("apt-get", "apt-cache", "dpkg-query")):
        return "自动安装依赖需要 Ubuntu / Debian 的 APT。其他发行版请按 NVIDIA 指南安装。"
    has_pkexec = _which("pkexec") and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    has_sudo = _which("sudo")
    if not has_pkexec and not has_sudo:
        return "缺少 sudo 或 pkexec，请让管理员安装 PolicyKit 或 sudo 后重试，或按指南手动安装。"
    return ""


def _build_manifest(folder: Path) -> dict[str, str]:
    def safe_info(path: Path, directory: bool = False, *, allow_group_write: bool = True):
        info = path.lstat()
        kind = stat.S_ISDIR if directory else stat.S_ISREG
        bad_bits = 0o002 if allow_group_write else 0o022
        uid = os.geteuid() if hasattr(os, "geteuid") else info.st_uid
        if not kind(info.st_mode) or info.st_uid not in (uid, 0) or info.st_mode & bad_bits:
            raise ValueError
        return info

    safe_info(folder.parent, True, allow_group_write=True)
    safe_info(folder, True, allow_group_write=True)
    manifest = {"source": BURN_REV}
    for name in ("gpu_burn", "compare.fatbin"):
        item = folder / name
        if not 0 < safe_info(item, allow_group_write=True).st_size <= 16 * 1024**2:
            raise ValueError
        data = item.read_bytes()
        if name == "gpu_burn" and (not data.startswith(b"\x7fELF") or not os.access(item, os.X_OK)):
            raise ValueError
        manifest[name] = hashlib.sha256(data).hexdigest()
    return manifest


def verified_burn_dir(root: Path) -> Path | None:
    """Only use intact local builds (0o755/0o775 user or root owned, never world-writable)."""
    folder = root.absolute() / "gpu-burn"
    try:
        stamp = folder / "factory-build.json"
        info = stamp.lstat()
        uid = os.geteuid() if hasattr(os, "geteuid") else info.st_uid
        if (stat.S_ISREG(info.st_mode) and info.st_size <= 1024 and info.st_uid in (uid, 0)
                and not info.st_mode & 0o002 and _build_manifest(folder) == json.loads(stamp.read_bytes())):
            return folder
    except (OSError, ValueError):
        pass
    return None


def _find_prebuilt_burn_dir() -> Path | None:
    """Locate a SHA-256 verified prebuilt GPU Burn fallback directory if bundled."""
    candidates: list[Path] = []
    override = os.environ.get("COSMIC_GPU_BURN_PREBUILT_DIR", "").strip()
    if override:
        candidates.append(Path(override))
    arch = platform.machine() or "x86_64"
    candidates.append(_source_dir() / "prebuilt" / arch)
    candidates.append(_source_dir().parent / "runtime" / "gpu-burn")
    for cand in candidates:
        try:
            stamp = cand / "factory-build.json"
            if stamp.is_file() and _build_manifest(cand) == json.loads(stamp.read_bytes()):
                return cand
        except (OSError, ValueError):
            continue
    return None


def catalog(hw: dict, cuda: dict, root: Path, *, ready: bool, assigned: list[dict]) -> list[dict]:
    board_ids = [(g.get("gpu_uuid"), g.get("device_hex"), g.get("name")) for g in assigned]
    cards = hw.get("bare_gpus") or hw.get("gpus") or []
    legacy = bool(hw.get("has_volta_gpu")) or any(
        g.get("volta_revive_supported") or re.search(r"\b(?:V100S?|GV100|P100|P40|P4|M40|M60)\b", str(g.get("name")), re.I)
        for g in cards
    )
    # R580 exposes CUDA 13 even on Volta, where CUDA 13 toolkits no longer generate kernels.
    cuda_major = str(hw.get("cuda_version") or "").split(".")[0]
    major = 12 if legacy or cuda_major == "12" else 13 if cuda_major == "13" else 0
    common = ""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        common = "需要 Linux x86_64。"
    elif not ready or not assigned or not hw.get("gpu_inventory_complete"):
        common = "请先检查本机 NVIDIA 显卡和驱动。"
    elif (not os.getuid() or not os.geteuid()) and os.environ.get("COSMIC_ALLOW_ROOT_DIAG") != "1":
        common = "请用普通桌面账号运行奇点工厂。"
    toolkit = _toolkit({**cuda, "driver_max_cuda": hw.get("cuda_version") or cuda.get("driver_max_cuda")},
                       legacy) if not common else ""
    target = root / "gpu-burn"
    built = bool(not common and verified_burn_dir(root))
    prebuilt = None if built else _find_prebuilt_burn_dir()
    apt_error = common or _apt_requirements()
    version = _build_version(hw) if not toolkit else ""
    needs_apt = not built and not prebuilt and (not toolkit or not (_which("make") and _which("g++")))
    burn_error = common
    old_sm = [g for g in cards if re.search(r"\b(?:P100|P40|P4|M40|M60)\b", str(g.get("name")), re.I)]
    if not burn_error and old_sm:
        burn_error = "当前内核目标要求 SM 7.0 或更新架构，请按上游说明选择编译目标。"
    if not burn_error and os.path.lexists(target) and not built:
        burn_error = "运行库的 gpu-burn 目录未通过完整性检查。请先将原目录移出备份，再刷新安装。"
    if not burn_error and needs_apt:
        if not toolkit and not version:
            burn_error = "请核对驱动支持的 CUDA 版本，或手动安装兼容的 nvcc、cuBLAS 开发库、make 和 g++。"
        elif apt_error:
            burn_error = ("缺少 CUDA 编译环境。" if not toolkit else "缺少 make 或 g++。") + apt_error
    dnf_available = not _which("apt-get") and _which("dnf")
    dcgm_installed = bool(major and not common and (_installed_dcgm(major) or (dnf_available and _which("dcgmi"))))
    dcgm_error = common
    if not dcgm_error and not major:
        dcgm_error = "无法确定驱动支持的 CUDA 版本，请刷新硬件。"
    if not dcgm_error and not dcgm_installed:
        dcgm_error = "" if dnf_available else apt_error
    if not dcgm_error and _which("dcgmi") and not dcgm_installed and not _matching_dcgm_base(major):
        dcgm_error = "发现其他版本的 DCGM，请按官方说明检查，保留原安装。"
    compute = 70 if legacy else 75
    burn_note = burn_error or f"显卡压力测试 · 本机编译 SM {compute // 10}.{compute % 10}，安装后不自动运行。"
    if needs_apt and not burn_error:
        deps = f"CUDA {version} nvcc、cuBLAS 开发库和编译工具" if version else "make 和 g++"
        burn_note = f"本机授权安装 {deps} 后编译。建议预留 5 GiB，无需更换驱动，不自动压测。"
    geforce = any(re.search("GeForce|RTX [2345]0", str(g.get("name")), re.I) for g in assigned)
    dcgm_note = f"显存与核心诊断 · CUDA {major}。" + ("GeForce 仅支持一级诊断。" if geforce else "")
    if dcgm_error:
        dcgm_note = dcgm_error
    elif not dcgm_installed:
        dcgm_note += "需本机授权，建议预留 10 GiB。"
    rows = []
    for key, installed, reason, note, variant in (
        ("gpu_burn", built, burn_error, burn_note, (BURN_REV, toolkit, compute, needs_apt, version)),
        ("dcgm", dcgm_installed, dcgm_error, dcgm_note, major),
    ):
        enabled = not installed and not reason
        identity = [key, hw.get("driver_version"), hw.get("cuda_version"), board_ids]
        payload = json.dumps([identity, variant], sort_keys=True)
        check_id = ""
        hint = _REPO_HINT if key == "dcgm" or needs_apt else ""
        requires_auth = key == "dcgm" or needs_apt
        label = "安装依赖并编译" if key == "gpu_burn" and needs_apt else "安装"
        verified = False
        if installed:
            stamp = (target / "factory-build.json") if key == "gpu_burn" else Path("/usr/bin/dcgmi")
            try:
                revision = stamp.stat().st_mtime_ns
            except OSError:
                revision = 0
            check_id = hashlib.sha256(json.dumps(["probe", identity, revision]).encode()).hexdigest()
            previous, when, problem = _CHECKS.get(key, ("", 0, ""))
            fresh = previous == check_id and time.monotonic() - when < 300
            verified = fresh and not problem
            note = ((problem or "可用性检查通过，未运行硬件测试。") if fresh else
                    "已安装，请检查可用性。检查不会启动压测。")
            hint = _SERVICE_HINT if key == "dcgm" and not verified else ""
            if key == "dcgm" and geforce:
                note += "GeForce 仅支持一级诊断。"
        elif reason and (not apt_error or apt_error not in reason):
            hint = ""
        rows.append(dict(
            id=key, name=NAMES[key], category="显卡检测", required=False, installed=installed,
            can_install=enabled, available_on_edition=True, linux_only=True, requires_sudo=requires_auth and not installed,
            summary=note, action_label="已安装" if installed else label if enabled else "查看要求",
            check_plan_id=check_id, diagnostic_ready=verified, setup_hint=hint,
            setup_url=(_DCGM_DOCS if installed and key == "dcgm" else _CUDA_DOCS) if hint else "",
            command="", download_url="", plan_id=hashlib.sha256(payload.encode()).hexdigest() if enabled else "",
            _variant=variant,
        ))
    return rows


def _source_dir() -> Path:
    backend = Path(__file__).resolve().parent.parent
    resources = backend.parent if backend.name == "backend" else backend
    return resources / "scripts" / "gpu-burn"


def _probe(args: list[str], cwd: Path, error: str) -> str:
    try:
        result = subprocess.run(args, env=_ENV, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, errors="replace", timeout=10)
    except subprocess.TimeoutExpired:
        raise InstallError("可用性检查超时。" + error) from None
    except OSError:
        raise InstallError(error) from None
    if result.returncode:
        raise InstallError(error)
    return result.stdout + "\n" + result.stderr


def dcgm_gpu_ids() -> dict[str, int]:
    """Map DCGM's local entity IDs by UUID. They need not match CUDA indices."""
    output = _probe(["/usr/bin/dcgmi", "discovery", "-l"], Path("/"), "无法连接 DCGM。" + _SERVICE_HINT)
    ids: dict[str, int] = {}
    current = None
    for line in output.splitlines():
        header = re.match(r"\s*\|\s*(\d+)\s*\|\s*Name:", line)
        if header:
            current = int(header[1])
        uuid = re.search(r"Device UUID:\s*(GPU-[\da-fA-F-]{36})\s*\|", line)
        if uuid and current is not None:
            if uuid[1] in ids or current in ids.values():
                raise InstallError("DCGM 返回了重复的显卡标识，请刷新显卡信息。")
            ids[uuid[1]] = current
            current = None
    if not ids:
        raise InstallError("DCGM 未识别到受支持的显卡。请在终端核对 dcgmi discovery -l。")
    return ids


def check_available(key: str, root: Path, check_id: str, assigned: list[dict]) -> None:
    """An explicit local check reads inventory and CLI options only, never a stress test."""
    try:
        if key == "gpu_burn":
            folder = verified_burn_dir(root)
            if not folder:
                raise InstallError("GPU Burn 编译文件校验失败，请备份原目录后重新安装。")
            output = _probe([str(folder / "gpu_burn"), "-l"], folder,
                            "GPU Burn 无法列出显卡，请检查 NVIDIA 驱动、cuBLAS 与 CUDA 运行库。")
            if not re.search(r"^ID \d+: .+, [1-9]\d*MB", output, re.M):
                raise InstallError("GPU Burn 没有识别到可用的 CUDA 显卡。")
        elif key == "dcgm":
            problem = "DCGM 诊断命令不可用，请检查 dcgmi、诊断插件及运行库。"
            if "--run" not in _probe(["/usr/bin/dcgmi", "diag", "--help"], Path("/"), problem):
                raise InstallError(problem)
            ids = dcgm_gpu_ids()
            if not any(g.get("gpu_uuid") in ids for g in assigned):
                raise InstallError("DCGM 识别的显卡与当前分配不同，请刷新后检查显卡 UUID。")
        else:
            raise InstallError("未知检测工具。")
    except InstallError as exc:
        _CHECKS[key] = (check_id, time.monotonic(), str(exc))
        raise
    _CHECKS[key] = (check_id, time.monotonic(), "")


def _stage_sources(folder: Path, progress: Progress) -> None:
    # The app bundles these four unmodified BSD-2-Clause files, including the license.
    source = _source_dir()
    for i, (name, digest) in enumerate(BURN_HASHES.items()):
        progress(15 + i * 10, f"校验内置文件 {name} · {i+1}/{len(BURN_HASHES)}")
        try:
            with (source / name).open("rb") as f:
                data = f.read(512 * 1024 + 1)
        except OSError:
            raise InstallError("缺少 GPU Burn 安装文件，请重新安装奇点工厂。") from None
        if hashlib.sha256(data).hexdigest() != digest:
            raise InstallError("GPU Burn 文件校验失败，未编译。")
        (folder / name).write_bytes(data)


def _build(package: Path, toolkit: str, compute: int, progress: Progress) -> None:
    env = dict(_ENV, HOME=str(package.parent), TMPDIR=str(package.parent))
    # CUDA 12.2+ installs some headers under targets/. Include this path even when
    # the distribution has not created /usr/local/cuda/include and lib64 aliases.
    target = Path(toolkit) / "targets/x86_64-linux"
    extra = []
    if target.is_dir():
        extra = [f"CFLAGS=-I{target}/include", f"NVCCFLAGS=-I{target}/include",
                 f"LDFLAGS=-L{target}/lib -L{target}/lib/stubs -Wl,-rpath={target}/lib"]
    proc = subprocess.Popen(
        ["/usr/bin/make", "-j1", "gpu_burn", f"CUDAPATH={toolkit}", f"COMPUTE={compute}", *extra],
        cwd=package, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        status = proc.wait(timeout=240)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
        raise InstallError("编译 GPU Burn 超时。") from None
    if status or not (package / "compare.fatbin").is_file():
        raise InstallError("编译失败，请检查 CUDA Toolkit、cuBLAS 开发库与 g++ 版本。")
    progress(87, "检查可执行文件与比较内核")
    result = subprocess.run([str(package / "gpu_burn"), "-h"], cwd=package, env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
    if result.returncode or b"GPU Burn" not in result.stdout or not (package / "compare.fatbin").stat().st_size:
        raise InstallError("GPU Burn 启动检查失败，请检查 CUDA 运行库。")


def install_burn(
    root: Path,
    variant: tuple,
    recheck: Callable[..., None],
    progress: Progress,
    *,
    sudo_password: str = "",
) -> None:
    _, toolkit, compute, needs_apt, version = variant
    root = root.absolute()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    uid = os.geteuid() if hasattr(os, "geteuid") else info.st_uid
    if stat.S_ISDIR(info.st_mode) and info.st_uid == uid and (info.st_mode & 0o077) and not (info.st_mode & 0o002):
        try:
            os.chmod(root, 0o700)
            info = root.lstat()
        except OSError:
            pass
    if not stat.S_ISDIR(info.st_mode) or info.st_uid not in (uid, 0) or (info.st_mode & 0o002) or not os.access(root, os.W_OK):
        raise InstallError("运行库目录必须由当前用户独占写入。")
    if shutil.disk_usage(root).free < 256 * 1024**2:
        raise InstallError("安装 GPU Burn 至少需要 256 MiB 空间。")
    with tempfile.TemporaryDirectory(prefix=".gpu-burn-", dir=root) as temp:
        package = Path(temp) / "gpu-burn"
        package.mkdir(mode=0o755)
        prebuilt = _find_prebuilt_burn_dir()
        if prebuilt and (needs_apt or not toolkit):
            progress(45, "使用已校验预编译 GPU Burn 回退包")
            for artifact in ("gpu_burn", "compare.fatbin"):
                src_item = prebuilt / artifact
                dst_item = package / artifact
                shutil.copy2(src_item, dst_item)
                dst_item.chmod(0o755 if artifact == "gpu_burn" else 0o644)
        else:
            _stage_sources(package, progress)
            if needs_apt:
                progress(46, "检查编译依赖与 APT 安装计划")
                try:
                    cmd = _compiler_plan(version)
                except InstallError as exc:
                    if version and ("NVIDIA 官方索引中缺少" in str(exc) or "软件源不可用" in str(exc)):
                        recheck()
                        _ensure_nvidia_apt_repo(progress, sudo_password=sudo_password)
                        cmd = _compiler_plan(version)
                    else:
                        raise
                recheck()
                progress(48, "正在通过本机授权安装编译依赖")
                _authorize_apt(cmd, progress, sudo_password=sudo_password)
                if version:
                    toolkit = f"/usr/local/cuda-{version}"
                if not _has_development_files(Path(toolkit)) or not (_which("make") and _which("g++")):
                    raise InstallError("安装后仍缺少 nvcc、cuBLAS 开发库或编译工具，请检查 CUDA 目录。")
            progress(58, f"用本机 CUDA 编译 GPU Burn · compute_{compute}")
            try:
                _build(package, toolkit, compute, progress)
            except InstallError:
                if not prebuilt:
                    raise
                progress(80, "编译回退至已校验预编译 GPU Burn")
                for artifact in ("gpu_burn", "compare.fatbin"):
                    dst_item = package / artifact
                    shutil.copy2(prebuilt / artifact, dst_item)
                    dst_item.chmod(0o755 if artifact == "gpu_burn" else 0o644)
        try:
            manifest = _build_manifest(package)
            (package / "factory-build.json").write_text(json.dumps(manifest), encoding="utf-8")
        except (OSError, ValueError):
            raise InstallError("GPU Burn 编译产物完整性检查失败，未写入运行库。") from None
        progress(95, "核对显卡、驱动与目标目录")
        if needs_apt and not prebuilt:
            recheck(after_setup=True)
        else:
            recheck()
        try:
            _publish(package, root / "gpu-burn")
            _CHECKS.pop("gpu_burn", None)
        except (AttributeError, OSError, ValueError):
            raise InstallError("无法安全写入 GPU Burn，请检查目标目录是否被占用。") from None


def _apt_output(command: list[str]) -> str:
    try:
        p = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=25, env=_ENV, cwd="/", errors="replace")
    except (OSError, subprocess.SubprocessError):
        raise InstallError("无法读取 APT 安装计划，请检查系统包管理器是否繁忙。") from None
    if p.returncode:
        raise InstallError("软件源不可用或依赖冲突。" + _REPO_HINT)
    return p.stdout


def _nvidia_versions(packages: list[str]) -> dict[str, list[str]]:
    if not packages:
        return {}
    policy = _apt_output(["/usr/bin/apt-cache", "madison", *packages])
    versions: dict[str, list[str]] = {p: [] for p in packages}
    foreign = set()
    for line in policy.splitlines():
        row = [s.strip() for s in line.split("|")]
        if len(row) != 3 or row[0] not in versions or not re.fullmatch(r"[0-9][0-9:.+~-]*", row[1]):
            continue
        if re.match(r"https://developer\.download\.nvidia\.(?:com|cn)/compute/cuda/repos/(?:ubuntu|debian)\d+/x86_64/?(?:\s|$)", row[2]):
            versions[row[0]].append(row[1])
        else:
            foreign.add((row[0], row[1]))
    for name, candidates in versions.items():
        if not candidates:
            raise InstallError(f"NVIDIA 官方索引中缺少 {name}。" + _REPO_HINT)
        if any((name, v) in foreign for v in candidates):
            raise InstallError(f"{name} 同一版本存在多个来源，请管理员核对软件源。")
    return versions


def _preview(specs: list[str], targets: set[str], allowed: set[str], vendor: set[str]) -> list[str]:
    # Name required packages directly. Do not follow optional GUI, driver, or toolchain recommendations.
    cmd = ["/usr/bin/apt-get", "--yes", "--no-remove", "--no-upgrade", "--no-install-recommends",
           "-o", "Acquire::Retries=2", "-o", "Acquire::https::Timeout=30",
           "-o", "Acquire::AllowInsecureRepositories=false", "-o", "APT::Get::AllowUnauthenticated=false",
           "install", *specs]
    preview = _apt_output([cmd[0], "--simulate", *cmd[1:]])
    additions = {}
    for line in preview.splitlines():
        if line.startswith(("Remv ", "Purg ")):
            raise InstallError("安装会移除现有组件，已停止。")
        if line.startswith(("Inst ", "Conf ")):
            match = re.match(r"^(Inst|Conf) ([a-z0-9+.-]+)(?::(?:amd64|all))? \(([^ )]+)", line)
            if not match or match[2] not in allowed | vendor:
                raise InstallError("安装会变更原有包或其他系统组件，已停止。请管理员核对依赖。")
            if match[1] == "Inst":
                additions[match[2]] = match[3]
            elif match[2] not in additions:
                raise InstallError("APT 有其他组件待配置，请先让管理员处理。")
    if not targets.intersection(additions):
        raise InstallError("未能确认新增软件包，请检查 APT 索引或已有安装。")
    # Check the actual NVIDIA dependencies chosen by the resolver too, including files
    # provided by proprietary plugins. All other names must be known OS dependencies.
    versions = _nvidia_versions(sorted(vendor.intersection(additions)))
    for name, choices in versions.items():
        if additions[name] not in choices:
            raise InstallError(f"无法确认 {name} 的 NVIDIA 官方来源，已停止。")
    return cmd


def _compiler_plan(version: str) -> list[str]:
    specs = ["make", "g++"]
    vendor: set[str] = set()
    if version:
        if not re.fullmatch(r"12\.[0-68]", version):
            raise InstallError("不支持此 CUDA 编译版本。")
        suffix = version.replace(".", "-")
        components = ["cuda-nvcc", "cuda-cudart-dev", "libcublas-dev"]
        selected = [f"{name}-{suffix}" for name in components]
        specs += [f"{pkg}={choices[0]}" for pkg, choices in _nvidia_versions(selected).items()]
        vendor = {f"{name}-{suffix}" for name in
                  (*components, "cuda-crt", "cuda-nvvm", "cuda-cccl", "cuda-driver-dev", "cuda-cudart", "libcublas")}
        vendor.update(("cuda-toolkit-config-common", "cuda-toolkit-12-config-common",
                       f"cuda-toolkit-{suffix}-config-common"))
    allowed = {"make", "g++", "gcc", "cpp", "binutils", "binutils-common", "binutils-x86-64-linux-gnu",
               "build-essential", "libc6-dev", "libc-dev-bin", "linux-libc-dev", "libcrypt-dev", "libtirpc-dev",
               "libnsl-dev", "rpcsvc-proto", "dpkg-dev", "libdpkg-perl", "libfakeroot", "fakeroot", "patch",
               "libcc1-0", "libmpc3", "libisl23", "libmpfr6", "libgomp1", "libquadmath0", "libatomic1",
               "libitm1", "libbinutils", "libctf0", "libctf-nobfd0", "libgprofng0", "libjansson4",
               "liblsan0", "libubsan1", "libasan6", "libasan8", "libtsan0", "libtsan2", "libhwasan0",
               "gcc-x86-64-linux-gnu", "cpp-x86-64-linux-gnu", "g++-x86-64-linux-gnu", "bzip2", "xz-utils"}
    for n in range(9, 16):
        allowed.update({f"libgcc-{n}-dev", f"libstdc++-{n}-dev", f"gcc-{n}-base"})
        for binary in ("gcc", "g++", "cpp"):
            allowed.update((f"{binary}-{n}", f"{binary}-{n}-x86-64-linux-gnu"))
    return _preview(specs, {item.split("=")[0] for item in specs}, allowed, vendor)


def _apt_plan(major: int) -> list[str]:
    if major not in (12, 13):
        raise InstallError("不支持此 CUDA 版本。")
    package = f"datacenter-gpu-manager-4-cuda{major}"
    diagnostic = f"datacenter-gpu-manager-4-proprietary-cuda{major}"
    versions = _nvidia_versions([package, diagnostic])
    version = next((v for v in versions[package] if v in versions[diagnostic]), None)
    if not version:
        raise InstallError("DCGM 和诊断插件的版本不一致。" + _REPO_HINT)
    # DCGM 4.8 diagnostic kernels also pull Open MPI and its system dependencies.
    allowed = {
        "lshw", "libnuma1", "libpci3", "pci.ids", "usb.ids",
        "libopenmpi3", "libopenmpi3t64", "libopenmpi40", "libpmix2", "libpmix2t64", "libpmix5",
        "libfabric1", "libhwloc15", "libhwloc-plugins", "libnuma-dev", "libevent-core-2.1-7",
        "libevent-core-2.1-7t64", "libevent-pthreads-2.1-7", "libevent-pthreads-2.1-7t64",
        "libibverbs1", "ibverbs-providers", "libnl-3-200", "libnl-route-3-200", "librdmacm1",
        "libucx0", "libxnvctrl0", "libpsm-infinipath1", "libpsm2-2", "libmunge2", "libpciaccess0",
        "libgfortran5", "libquadmath0", "libatomic1",
    }
    vendor = {package, diagnostic, "dcgmi", "libdcgm", "nv-hostengine"}
    vendor.update(f"datacenter-gpu-manager-4-{pkg}" for pkg in (
        "core", "dcgmproftesterkernels", "proprietary", "python3", "module-config", "module-diag",
        "module-health", "module-introspect", "module-nvswitch", "module-policy", "module-sysmon"))
    vendor.update(f"{package}-{name}" for name in ("cublas", "curand", "cusparselt", "nccl", "ubergemm2"))
    return _preview([package + "=" + version, diagnostic + "=" + version], {package, diagnostic}, allowed, vendor)


def _ensure_nvidia_apt_repo(progress: Progress, *, sudo_password: str = "") -> None:
    """Configure official SHA-256-verified NVIDIA CUDA APT keyring when missing."""
    distro = _detect_nvidia_repo_distro()
    if distro not in _CUDA_KEYRING_PINS:
        raise InstallError("当前系统未预置 NVIDIA 官方 CUDA 软件源。" + _REPO_HINT)
    expected_size, expected_sha = _CUDA_KEYRING_PINS[distro]
    progress(24, f"正在获取 NVIDIA 官方软件源密钥（{distro}）")
    raw: bytes | None = None
    used_host = ""
    for host in _NVIDIA_REPO_HOSTS:
        url = f"https://{host}/compute/cuda/repos/{distro}/x86_64/cuda-keyring_1.1-1_all.deb"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CosmicFactory/4.2.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read(expected_size + 1)
            if len(data) == expected_size and hashlib.sha256(data).hexdigest() == expected_sha:
                raw = data
                used_host = host
                break
        except (OSError, urllib.error.URLError, ValueError):
            continue
    if raw is None:
        raise InstallError("无法下载或校验 NVIDIA 官方 cuda-keyring，请检查网络。" + _REPO_HINT)
    with tempfile.TemporaryDirectory(prefix="cosmic-cuda-keyring-") as tmp:
        os.chmod(tmp, 0o700)
        deb_path = Path(tmp) / f"cuda-keyring-{distro}.deb"
        deb_path.write_bytes(raw)
        progress(28, "正在安装 NVIDIA 官方 CUDA 软件源密钥")
        _authorize_apt(["/usr/bin/dpkg", "-i", str(deb_path)], progress, sudo_password=sudo_password)
        list_file = Path(f"/etc/apt/sources.list.d/cuda-{distro}-x86_64.list")
        if used_host == "developer.download.nvidia.cn" and list_file.is_file() and _which("sed"):
            _authorize_apt(
                ["/usr/bin/sed", "-i",
                 "s|https://developer\\.download\\.nvidia\\.com/|https://developer.download.nvidia.cn/|g",
                 str(list_file)],
                progress, sudo_password=sudo_password,
            )
        progress(32, "正在刷新 NVIDIA 官方软件源索引（apt-get update）")
        _authorize_apt(
            ["/usr/bin/apt-get", "update", "-o", "Acquire::Retries=2", "-o", "Acquire::https::Timeout=25"],
            progress, sudo_password=sudo_password,
        )


def install_dcgm(
    major: int,
    recheck: Callable[[], None],
    progress: Progress,
    *,
    sudo_password: str = "",
) -> None:
    if not _which("apt-get") and _which("dnf"):
        dnf = shutil.which("dnf", path=_SYS) or "/usr/bin/dnf"
        progress(20, f"使用 DNF 安装 NVIDIA DCGM · CUDA {major}")
        recheck()
        progress(40, "正在通过本机授权安装 NVIDIA DCGM")
        _authorize_apt([dnf, "install", "-y", "datacenter-gpu-manager"], progress, sudo_password=sudo_password)
        progress(90, "检查 DCGM 与 dcgmi")
        if not _which("dcgmi"):
            raise InstallError("系统未确认 DCGM 安装完成，请检查 dcgmi。")
        _CHECKS.pop("dcgm", None)
    else:
        progress(20, f"检查 NVIDIA 软件源 · CUDA {major}")
        try:
            cmd = _apt_plan(major)
        except InstallError as exc:
            if "NVIDIA 官方索引中缺少" in str(exc) or "软件源不可用" in str(exc):
                recheck()
                _ensure_nvidia_apt_repo(progress, sudo_password=sudo_password)
                cmd = _apt_plan(major)
            else:
                raise
        recheck()
        progress(40, "正在通过本机授权安装 NVIDIA DCGM")
        _authorize_apt(cmd, progress, sudo_password=sudo_password)
        progress(90, "检查 DCGM 软件包和 dcgmi")
        if not _installed_dcgm(major):
            raise InstallError("系统未确认 DCGM 安装完成，请检查软件包及 dcgmi。")
        _CHECKS.pop("dcgm", None)
    systemctl = shutil.which("systemctl", path=_SYS)
    if systemctl:
        progress(93, "正在启动 nvidia-dcgm 诊断服务并开启持久模式")
        try:
            _authorize_apt([systemctl, "enable", "--now", "nvidia-dcgm"], progress, sudo_password=sudo_password)
        except InstallError:
            pass
        _enable_persistence_mode(progress, sudo_password=sudo_password)
        # Allow nv-hostengine a short warmup window before immediate dcgmi discovery check.
        for _ in range(4):
            try:
                dcgm_gpu_ids()
                break
            except InstallError:
                time.sleep(0.8)


def query_persistence_mode() -> tuple[bool | None, list[str]]:
    """Query `nvidia-smi --query-gpu=persistence_mode` explicitly.

    Returns (True, values) if all GPUs are Enabled, (False, values) if any GPU is
    Disabled or query errored, or (None, []) when nvidia-smi binary is unavailable.
    """
    smi = shutil.which("nvidia-smi", path=_SYS) or shutil.which("nvidia-smi")
    if not smi:
        return None, []
    try:
        res = subprocess.run(
            [smi, "--query-gpu=persistence_mode", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=4,
        )
    except OSError:
        return None, []
    except subprocess.SubprocessError:
        return False, []
    if res.returncode != 0:
        return False, []
    vals = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not vals:
        return None, []
    return all(v.lower() == "enabled" for v in vals), vals


def probe_dcgm_status() -> dict[str, Any]:
    """Non-invasive Linux DCGM status probe: binary, systemd service, version, and Persistence Mode."""
    try:
        dcgmi = shutil.which("dcgmi", path=_SYS) or shutil.which("dcgmi")
    except TypeError:
        dcgmi = shutil.which("dcgmi")
    if not dcgmi:
        return {
            "installed": False,
            "binary": None,
            "version": None,
            "service_active": False,
            "persistence_mode_enabled": None,
            "persistence_values": [],
        }
    version = None
    try:
        vr = subprocess.run([dcgmi, "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=3)
        m = re.search(r"(\d+\.\d+(?:\.\d+)?)", (vr.stdout or "") + "\n" + (vr.stderr or ""))
        if m:
            version = m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    service_active = False
    systemctl = shutil.which("systemctl", path=_SYS) or shutil.which("systemctl")
    if systemctl:
        try:
            sr = subprocess.run([systemctl, "is-active", "nvidia-dcgm"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=3)
            service_active = sr.stdout.strip() == "active"
        except (OSError, subprocess.SubprocessError):
            pass
    pm_ok, pm_vals = query_persistence_mode()
    return {
        "installed": True,
        "binary": dcgmi,
        "version": version,
        "service_active": service_active,
        "persistence_mode_enabled": pm_ok,
        "persistence_values": pm_vals,
    }


def probe_gpu_burn_status(hw: dict[str, Any], root: Path, edition: str) -> dict[str, Any]:
    """Cross-OS status probe for GPU Burn without invoking torch/cupy or running stress loads."""
    ed = (edition or "linux").strip().lower()
    if ed == "linux":
        burn_dir = verified_burn_dir(root)
        exe = str(burn_dir / "gpu_burn") if burn_dir else None
        return {
            "installed": bool(burn_dir),
            "binary": exe,
            "version": BURN_REV[:8] if burn_dir else None,
            "platform_supported": True,
            "install_method": "cuda_compile_or_prebuilt",
            "status_label": "已验证就绪" if burn_dir else "未安装（支持一键编译/预编译部署）",
        }
    if ed == "windows":
        exe_candidates = [
            root / "gpu-burn" / "cosmic-gpu-burn.exe",
            _source_dir().parent / "runtime" / "gpu-burn" / "cosmic-gpu-burn.exe",
        ]
        which_exe = shutil.which("cosmic-gpu-burn")
        exe_path = next((str(p) for p in exe_candidates if p.is_file()), None) or which_exe
        has_win_burn = importlib.util.find_spec("cosmicvllm.windows_burn") is not None
        cuda_dll_ready = False
        if platform.system().lower() == "windows":
            try:
                import ctypes
                win_dll = getattr(ctypes, "WinDLL", None)
                if win_dll is not None:
                    win_dll("nvcuda.dll")
                    search_dirs: list[Path] = []
                    cuda_path = os.environ.get("CUDA_PATH") or ""
                    if cuda_path:
                        search_dirs.append(Path(cuda_path) / "bin")
                    prog_cuda = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
                    if prog_cuda.is_dir():
                        for ver_dir in sorted(prog_cuda.iterdir(), reverse=True):
                            if (ver_dir / "bin").is_dir():
                                search_dirs.append(ver_dir / "bin")
                    for dll in ("cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll", "cublas64_10.dll"):
                        try:
                            win_dll(dll)
                            cuda_dll_ready = True
                            break
                        except OSError:
                            for d in search_dirs:
                                cand = d / dll
                                if cand.is_file():
                                    try:
                                        win_dll(str(cand))
                                        cuda_dll_ready = True
                                        break
                                    except OSError:
                                        continue
                            if cuda_dll_ready:
                                break
            except (OSError, AttributeError):
                cuda_dll_ready = False
        has_gpu = bool(hw.get("gpus") or hw.get("bare_gpus"))
        ready = bool(exe_path or (has_win_burn and (cuda_dll_ready or has_gpu)))
        return {
            "installed": ready,
            "binary": exe_path or ("cosmicvllm.windows_burn" if has_win_burn else None),
            "version": "win-native" if ready else None,
            "platform_supported": bool(has_gpu or ready or platform.system().lower() == "windows"),
            "install_method": "builtin_windows_cuda",
            "status_label": (
                "已就绪 · Windows 原生压测" if ready else
                "需安装 NVIDIA 驱动（CUDA DLL）" if platform.system().lower() == "windows" else
                "Windows 原生 CUDA 压测（无需 PyTorch）"
            ),
        }
    # macOS: Apple Silicon Metal probe or clean limited/unsupported
    is_apple = bool(hw.get("is_apple_silicon")) or (
        platform.system().lower() == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    )
    has_metal = is_apple and os.path.exists("/System/Library/Frameworks/Metal.framework")
    if is_apple:
        return {
            "installed": has_metal or bool(hw.get("is_apple_silicon")),
            "binary": "/System/Library/Frameworks/Metal.framework" if has_metal else None,
            "version": "Metal" if (has_metal or hw.get("is_apple_silicon")) else None,
            "platform_supported": True,
            "install_method": "builtin_metal",
            "status_label": "Metal 有限压测支持（内置探测）",
        }
    return {
        "installed": False,
        "binary": None,
        "version": None,
        "platform_supported": False,
        "install_method": "unsupported",
        "status_label": "不支持（需 Linux CUDA / Windows / Apple Silicon Metal）",
    }


def _enable_persistence_mode(progress: Progress, *, sudo_password: str = "") -> bool:
    """Enable NVIDIA Persistence Mode (needed by DCGM Deployment/software check)."""
    systemctl = shutil.which("systemctl", path=_SYS)
    smi = shutil.which("nvidia-smi", path=_SYS)
    ok = False
    if systemctl:
        try:
            _authorize_apt([systemctl, "enable", "--now", "nvidia-persistenced"], progress, sudo_password=sudo_password)
            ok = True
        except InstallError:
            pass
    # Ubuntu's default nvidia-persistenced.service often runs with --no-persistence-mode,
    # so always run `nvidia-smi -pm 1` unconditionally to ensure GPUs enter Persistence Mode.
    if smi:
        try:
            _authorize_apt([smi, "-pm", "1"], progress, sudo_password=sudo_password)
            ok = True
        except InstallError:
            pass
    return ok


def repair_dcgm(progress: Progress, *, sudo_password: str = "") -> None:
    """One-click DCGM repair: restart nvidia-dcgm, enable persistence mode, verify PM and dcgmi discovery."""
    systemctl = shutil.which("systemctl", path=_SYS)
    if systemctl:
        progress(35, "正在重启 nvidia-dcgm 诊断服务")
        _authorize_apt([systemctl, "enable", "--now", "nvidia-dcgm"], progress, sudo_password=sudo_password)
        try:
            _authorize_apt([systemctl, "restart", "nvidia-dcgm"], progress, sudo_password=sudo_password)
        except InstallError:
            pass
    progress(65, "正在开启 NVIDIA 持久模式（Persistence Mode）")
    _enable_persistence_mode(progress, sudo_password=sudo_password)
    progress(78, "正在复检 nvidia-smi Persistence Mode 状态")
    pm_ok, pm_vals = query_persistence_mode()
    if pm_ok is False:
        detail = f"（当前状态: {', '.join(pm_vals)}）" if pm_vals else "（nvidia-smi 查询失败）"
        raise InstallError(f"NVIDIA 持久模式仍为 Disabled{detail}，请执行 sudo nvidia-smi -pm 1 后重试。")
    progress(88, "正在验证 DCGM 显卡发现服务")
    last_err: Exception | None = None
    for _ in range(5):
        try:
            dcgm_gpu_ids()
            _CHECKS.pop("dcgm", None)
            return
        except InstallError as exc:
            last_err = exc
            time.sleep(0.8)
    raise (last_err or InstallError("DCGM 修复后仍未就绪。" + _SERVICE_HINT))


def _authorize_apt(cmd: list[str], progress: Progress, *, sudo_password: str = "") -> None:
    pwd = sudo_password
    sudo_password = ""
    env = dict(_ENV)
    env["DEBIAN_FRONTEND"] = "noninteractive"
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    stdin_bytes: bytes | None = None
    used_sudo_password = False
    if pwd and _which("sudo"):
        full_cmd = ["/usr/bin/sudo", "-S", "-p", "", *cmd]
        stdin_bytes = (pwd + "\n").encode("utf-8")
        pwd = ""
        used_sudo_password = True
    elif _can_sudo_nopasswd():
        full_cmd = ["/usr/bin/sudo", "-n", *cmd]
    else:
        full_cmd = ["/usr/bin/pkexec", "--disable-internal-agent", *cmd]
    proc = subprocess.Popen(
        full_cmd, cwd="/", env=env,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE if used_sudo_password else subprocess.DEVNULL,
    )
    if stdin_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
            proc.stdin.close()
        except OSError:
            pass
        stdin_bytes = None
    # Never kill a package transaction that could already be modifying the dpkg database.
    start = time.monotonic()
    stderr_chunks: list[bytes] = []
    while True:
        try:
            if used_sudo_password and proc.stderr is not None:
                _, err_data = proc.communicate(timeout=10)
                if err_data:
                    stderr_chunks.append(err_data[:4096])
                status = proc.returncode
            else:
                status = proc.wait(timeout=10)
            break
        except subprocess.TimeoutExpired:
            progress(50, f"等待系统授权或软件包安装 · 已用 {int(time.monotonic()-start)} 秒")
    if status == 126:
        raise InstallError("已取消系统授权，未继续安装。")
    if status == 127:
        raise InstallError("系统授权未通过（未检测到桌面 PolicyKit 授权代理）。请重新点击安装并输入本机 sudo 密码。")
    if status:
        if used_sudo_password:
            err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").lower()
            if "incorrect password" in err_text or "try again" in err_text or "sorry" in err_text:
                raise InstallError("管理员 sudo 密码不正确，请重新输入。")
        raise InstallError("安装失败，请检查磁盘、网络与 APT 占用。软件包下载过期请执行 sudo apt-get update 后重试。")
