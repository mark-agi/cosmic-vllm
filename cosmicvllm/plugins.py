from __future__ import annotations

import hashlib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from .config import IS_WINDOWS, CosmicConfig, default_data_dir, default_runtimes_dir, has_multi_turboquant
from .parallel import selected_hardware
from .volta_install import install_volta
from .drivers import driver_ready, open_module_blocked, plan_driver
from .engines.adapters import resolve_edition
from .hardware import (
    _CUDA_ENV_CACHE,
    GPU_UNLOCK_SUPPORTED_IDS,
    VOLTA_REVIVE_SUPPORTED_IDS,
    check_v100_driver_compatibility,
    detect_cuda_environment,
    detect_volta_gpu,
    get_hardware_snapshot,
    parse_driver_num,
)
from . import gpu_diagnostic_addons as diagnostics
from .runtimes import GITHUB_MIRRORS, dedicated_ready, _restore_linux_sonames, _scrub_runtime_log, clear_runtime_caches, probe_cosmic_hyper_status

TODESK_LINUX_URL = "https://www.todesk.com/linux.html?product=remote&type=individual"
TODESK_WINDOWS_URL = "https://dl.todesk.com/windows/ToDesk_Setup.exe"
TODESK_MACOS_URL = "https://www.todesk.com/download.html"
TAILSCALE_MACOS_PKG_URL = "https://pkgs.tailscale.com/stable/Tailscale-latest-macos.pkg"
TAILSCALE_WINDOWS_MSI_URL = "https://pkgs.tailscale.com/stable/tailscale-setup-latest-amd64.msi"
TAILSCALE_LINUX_SH_URL = "https://tailscale.com/install.sh"
NPM_MIRROR = "https://registry.npmmirror.com"
_GPU_UNLOCK_ARCHIVE_URL = "https://github.com/Zagitta/gpu-unlock/archive/7eb51bccae0a0b7e599e084d971170e9a1e82d0c.tar.gz"
_GPU_UNLOCK_ARCHIVE_SHA256 = "48b08c2f487095939540d95c688087c644f77945c13d05dc7e7ea88bf8a90871"


class AddonTaskManager:
    """Runs driver / GPU Unlock / ToDesk install tasks asynchronously with live sanitized logs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def create(self, addon_id: str, title: str) -> dict[str, Any]:
        tid = uuid.uuid4().hex[:10]
        task = {
            "id": tid,
            "addon_id": addon_id,
            "title": title,
            "status": "running",  # running | completed | failed
            "progress": 10,
            "message": f"正在准备 {title} ...",
            "logs": [f"[{time.strftime('%H:%M:%S')}] 开始执行 {title}"],
            "reboot_required": False,
            "updated_at": time.time(),
        }
        with self._lock:
            self._tasks[tid] = task
        return dict(task)

    def update(self, tid: str, **patch: Any) -> None:
        with self._lock:
            t = self._tasks.get(tid)
            if not t:
                return
            log_line = patch.pop("append_log", None)
            t.update(patch)
            t["updated_at"] = time.time()
            if log_line:
                logs = list(t.get("logs") or [])
                logs.append(f"[{time.strftime('%H:%M:%S')}] {str(log_line).rstrip()[:220]}")
                t["logs"] = logs[-80:]

    def get(self, tid: str) -> dict[str, Any] | None:
        with self._lock:
            t = self._tasks.get(tid)
            return dict(t) if t else None

    def list_recent(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._tasks.values(), key=lambda x: x["updated_at"], reverse=True)
            return [dict(x) for x in items[:15]]


ADDON_TASKS = AddonTaskManager()
_DRIVER_LOCK = threading.Lock()
_VOLTA_LOCK = threading.Lock()
_GPU_DIAG_LOCK = threading.Lock()


def _read_macos_app_version(app_path: str | None) -> str | None:
    if not app_path:
        return None
    plist_path = Path(app_path) / "Contents" / "Info.plist"
    if not plist_path.is_file():
        return None
    try:
        with plist_path.open("rb") as f:
            data = plistlib.load(f)
        ver = str(data.get("CFBundleShortVersionString") or data.get("CFBundleVersion") or "").strip()
        return ver or None
    except Exception:
        return None


def _probe_cli_version(binary: str | None, args: tuple[str, ...] = ("--version",)) -> str | None:
    if not binary:
        return None
    try:
        r = subprocess.run(
            [binary, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        m = re.search(r"(\d+\.\d+(?:\.\d+)*(?:[-+][A-Za-z0-9.]+)?)", out)
        return m.group(1) if m else None
    except Exception:
        return None


def _find_cli_binary(*names: str, extra_paths: tuple[str, ...] = ()) -> str | None:
    for name in names:
        hit = shutil.which(name)
        if hit:
            return hit
    for p in extra_paths:
        expanded = os.path.expandvars(os.path.expanduser(p))
        if expanded and os.path.isfile(expanded):
            return expanded
    return None


def _detect_todesk(edition: str) -> dict[str, Any]:
    ed = resolve_edition(edition)
    if ed == "macos":
        candidates = [
            "/Applications/ToDesk.app",
            os.path.expanduser("~/Applications/ToDesk.app"),
        ]
        found = next((p for p in candidates if os.path.exists(p)), None)
        ver = _read_macos_app_version(found)
        return {
            "installed": bool(found),
            "running": False,
            "binary": found,
            "version": ver,
            "note": "ToDesk macOS 远程控制端已安装，可随时远程维护 Mac 节点。" if found else "可选安装 ToDesk macOS 客户端，方便随时远控本机桌面。",
        }
    if ed == "windows":
        candidates = [
            r"C:\Program Files\ToDesk\ToDesk.exe",
            r"C:\Program Files (x86)\ToDesk\ToDesk.exe",
            os.path.expandvars(r"%ProgramFiles%\ToDesk\ToDesk.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\ToDesk\ToDesk.exe"),
        ]
        found = next((p for p in candidates if p and os.path.isfile(p)), None)
        return {
            "installed": bool(found),
            "running": False,
            "binary": found,
            "version": None,
            "note": "ToDesk Windows 远程控制端已安装，可随时远程桌面维护。" if found else "点击一键下载并安装官方 ToDesk 客户端，方便随时远控本机。",
        }
    bins = ["/opt/todesk/bin/ToDesk_Service", "/opt/todesk/bin/ToDesk", "/usr/local/bin/todesk"]
    found = next((p for p in bins if os.path.isfile(p)), None) or shutil.which("todesk")
    running = False
    ver = None
    if found:
        try:
            r = subprocess.run(["systemctl", "is-active", "todeskd.service"], capture_output=True, text=True, timeout=3)
            running = r.stdout.strip() == "active"
        except Exception:
            running = False
        try:
            vr = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "todesk"], capture_output=True, text=True, timeout=3)
            if vr.returncode == 0 and vr.stdout.strip():
                ver = vr.stdout.strip()
        except Exception:
            pass
    return {
        "installed": bool(found),
        "running": running,
        "binary": found,
        "version": ver,
        "note": (
            f"ToDesk 已安装且服务运行中 ({found})，可直接远控本机桌面。"
            if (found and running)
            else ("ToDesk 已安装。" if found else "下载适合本机发行版的 ToDesk 远程桌面客户端。")
        ),
    }


def _can_sudo_nopasswd() -> bool:
    if os.name == "nt":
        return True
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return True
    try:
        r = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=3)
        return r.returncode == 0
    except Exception:
        return False


def _can_pkexec_local(is_remote: bool) -> bool:
    if os.name == "nt" or is_remote:
        return False
    return bool(os.environ.get("DISPLAY") and shutil.which("pkexec"))


def _run_privileged_stream(
    cmd: list[str],
    tid: str,
    sudo_password: str = "",
    is_remote: bool = False,
    timeout_s: int = 600,
) -> int:
    """Run privileged command cleanly without ever persisting or logging sudo passwords."""
    pwd = sudo_password
    sudo_password = ""  # discard extra reference
    env = os.environ.copy()
    env["DEBIAN_FRONTEND"] = "noninteractive"
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        full_cmd = cmd
        stdin_data = None
    elif _can_sudo_nopasswd():
        full_cmd = ["sudo", "-n", *cmd]
        stdin_data = None
    elif pwd:
        full_cmd = ["sudo", "-S", "-p", "", *cmd]
        stdin_data = pwd + "\n"
        pwd = ""
    elif _can_pkexec_local(is_remote):
        full_cmd = ["pkexec", *cmd]
        stdin_data = None
    else:
        raise PermissionError("NEEDS_SUDO_PASSWORD")

    proc = subprocess.Popen(
        full_cmd,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env=env,
    )
    if stdin_data is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_data)
            proc.stdin.flush()
            proc.stdin.close()
        except Exception:
            pass
        stdin_data = ""

    assert proc.stdout is not None
    for line in proc.stdout:
        clean = line.strip()
        if clean:
            ADDON_TASKS.update(tid, append_log=clean)
    return proc.wait(timeout=timeout_s)


def check_nvidia_driver(hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    """Plan against the complete physical inventory, including offline GPUs."""
    ed = resolve_edition(edition)
    if ed == "macos" or hw.get("is_apple_silicon"):
        gpus = hw.get("gpus") or []
        chip = gpus[0]["name"] if gpus else "Apple Silicon GPU"
        return {
            "ok": True,
            "driver_installed": True,
            "driver_version": hw.get("driver_version") or "macOS Metal",
            "cuda_version": hw.get("cuda_version") or "Metal",
            "recommended_package": "macOS Metal 原生图形加速（免驱）",
            "available_packages": [],
            "gpus": gpus,
            "upgrade_suggested": False,
            "message": f"已检测到 {chip}，macOS Metal 图形加速与统一内存直连已原生就绪，无需额外安装显卡驱动。",
        }
    return plan_driver(hw, ed)


def get_tailscale_status(cfg: CosmicConfig) -> dict[str, Any]:
    ts_bin = cfg.resolved_binaries().get("tailscale") or shutil.which("tailscale")
    port = cfg.gateway_port
    if not ts_bin:
        return {
            "id": "tailscale",
            "name": "Tailscale 私有组网（可选）",
            "installed": False,
            "connected": False,
            "binary": None,
            "version": None,
            "ip": None,
            "hostname": None,
            "peer_count": 0,
            "openai_url": None,
            "anthropic_url": None,
            "install_url": "https://tailscale.com/download",
            "note": "未安装 Tailscale（已提供免登录内置内网穿透，Tailscale 仅作为进阶私有组网选项）。",
        }
    ver = _probe_cli_version(ts_bin, ("version",))
    try:
        r = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=6,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        data = json.loads(r.stdout)
        self_node = data.get("Self") or {}
        ips = self_node.get("TailscaleIPs") or []
        ip4 = next((x for x in ips if "." in x), ips[0] if ips else None)
        dns_name = (self_node.get("DNSName") or "").rstrip(".")
        host = dns_name or ip4
        peers = data.get("Peer") or {}
        online_peers = sum(1 for p in peers.values() if p.get("Online"))
        connected = data.get("BackendState") == "Running" and bool(ip4)
        return {
            "id": "tailscale",
            "name": "Tailscale 私有组网（可选）",
            "installed": True,
            "connected": connected,
            "binary": ts_bin,
            "version": ver,
            "backend_state": data.get("BackendState"),
            "ip": ip4,
            "hostname": self_node.get("HostName"),
            "dns_name": dns_name,
            "peer_count": len(peers),
            "online_peers": online_peers,
            "openai_url": f"http://{host}:{port}/v1" if host else None,
            "anthropic_url": f"http://{host}:{port}" if host else None,
            "note": "Tailscale 私有网在线，同账户设备可免防火墙直连。" if connected else "Tailscale 已安装，等待登录或启动。",
        }
    except Exception as e:
        return {
            "id": "tailscale",
            "name": "Tailscale 私有组网（可选）",
            "installed": True,
            "connected": False,
            "binary": ts_bin,
            "version": ver,
            "ip": None,
            "error": str(e),
            "note": "读取 Tailscale 状态失败，请检查服务是否启动。",
        }


def _check_linux_glibc_version() -> tuple[str, bool]:
    if platform.system().lower() != "linux":
        return "", False
    try:
        lib, ver = platform.libc_ver()
        if ver:
            parts = [int(x) for x in ver.split(".")[:2] if x.isdigit()]
            ok = lib == "glibc" and len(parts) >= 2 and tuple(parts) >= (2, 34)
            return f"{lib} {ver}".strip(), ok
    except Exception:
        pass
    return "", False


def _assigned_cards(hw: dict[str, Any]) -> list[dict]:
    return [c for c in selected_hardware(hw, None).get("gpus", [])
            if c.get("compute_available") is not False and not c.get("unified_memory")]


def _is_v100(card: dict) -> bool:
    device = str(card.get("device_hex", "")).upper()
    expected = VOLTA_REVIVE_SUPPORTED_IDS.get(device, ("", ""))[1]
    return "V100" in expected and bool(re.search(r"\bV100S?\b", str(card.get("name", "")), re.I))


def _volta_plan(hw: dict, cfg: CosmicConfig | None, driver_ok: bool, glibc_ok: bool) -> tuple[str, str]:
    cards = _assigned_cards(hw)
    if not any(_is_v100(c) for c in cards):
        return "", "当前没有可用的 V100。"
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return "", "此组件支持 Linux x86_64。"
    if not hw.get("gpu_inventory_complete") or not driver_ok or hw.get("nvidia_kernel_flavor") != "proprietary":
        return "", "请核对所有显卡，并使用兼容的 R580 专有驱动。"
    if not glibc_ok:
        return "", "需要 glibc 2.34 或更新版本。"
    if not os.geteuid() or not os.getuid():
        return "", "请使用普通用户安装。"
    if cfg is None or not cfg.volta_revive_enabled or cfg.volta_vf_bin:
        return "", "已停用组件或设置了自定义路径，保留当前配置。"
    if os.path.lexists(default_runtimes_dir() / "volta"):
        return "", "已有组件目录，请核对原安装。"
    def identity(group: list[dict]) -> list:
        fields = ("index", "gpu_uuid", "pci_bus_id", "device_hex", "name")
        return [[c.get(k) for k in fields] for c in group]

    key = json.dumps(["vf-0.1.7", hw.get("driver_version"), identity(cards),
                      identity(hw.get("bare_gpus") or hw.get("gpus") or [])])
    return hashlib.sha256(key.encode()).hexdigest(), "让 V100 运行部分需要 CUDA 13 的推理程序。仅安装到当前用户目录。"


def get_volta_revive_status(
    hw: dict[str, Any],
    cfg: CosmicConfig | None = None,
    edition: str | None = None,
) -> dict[str, Any]:
    ed = resolve_edition(edition)
    gpus = hw.get("bare_gpus") or hw.get("gpus") or []
    is_linux = ed == "linux"
    volta_gpus = [
        g for g in gpus
        if g.get("volta_revive_supported") or detect_volta_gpu(str(g.get("name") or ""), str(g.get("device_hex") or ""))
    ]
    has_volta = bool(hw.get("has_volta_gpu")) or len(volta_gpus) > 0
    drv_ver = str(hw.get("driver_version") or (gpus[0].get("driver_version") if gpus else "") or "")
    drv_num = parse_driver_num(drv_ver)
    driver_ok = (580 <= drv_num < 581 and hw.get("nvidia_kernel_flavor") != "open"
                 and bool(hw.get("volta_driver_ok", True)) and driver_ready(hw, ed))
    glibc_str, glibc_ok = _check_linux_glibc_version()
    if platform.system().lower() != "linux" and is_linux:
        glibc_ok = True

    vf_bin = None
    if cfg is not None:
        vf_bin = cfg.resolved_binaries().get("volta_vf")
    if not vf_bin:
        cand = Path.home() / ".local" / "bin" / "vf"
        if cand.is_file():
            vf_bin = str(cand)
    installed = bool(vf_bin and os.path.isfile(vf_bin))
    enabled = cfg is None or cfg.volta_revive_enabled
    active = bool(is_linux and has_volta and installed and driver_ok and enabled and glibc_ok)
    plan_id, reason = "", "当前没有可用的 V100。" if is_linux else "仅 Linux 可用。"
    if is_linux and has_volta and not installed:
        plan_id, reason = _volta_plan(hw, cfg, driver_ok, glibc_ok)
    needs_driver_upgrade = bool(is_linux and has_volta and not driver_ok)
    primary = next((c for c in _assigned_cards(hw) if _is_v100(c)), None)
    primary_name = (primary or (volta_gpus[0] if volta_gpus else {})).get("name") or "未检测到 V100 显卡"

    return {
        "id": "volta_revive",
        "name": "Cosmic Volta 兼容加速",
        "platform": "Linux" if is_linux else platform.system(),
        "platform_supported": is_linux,
        "hardware_supported": has_volta,
        "required": False,
        "can_install": bool(plan_id),
        "can_auto_install": bool(plan_id),
        "plan_id": plan_id,
        "recommendation": "recommended" if plan_id else "",
        "can_rollback": False,
        "action_label": "已安装" if installed else "安装 Cosmic Volta 兼容加速" if plan_id else "查看要求",
        "installed": installed,
        "version": "0.1.7" if installed else None,
        "binary": vf_bin,
        "status_label": "已激活" if active else ("已安装" if installed else ("可一键安装" if plan_id else "未满足条件")),
        "install_method": "user_runtime_archive" if is_linux else "unsupported",
        "download_url": "",
        "active": active,
        "driver_version": drv_ver or None,
        "driver_ok": driver_ok,
        "min_driver": "R580 专有版",
        "needs_driver_upgrade": needs_driver_upgrade,
        "glibc": glibc_str or "glibc 2.34+",
        "glibc_ok": glibc_ok,
        "gpu_name": primary_name,
        "expected_gains": {},
        "note": (
            "已检测到本地 Volta 兼容组件和适用驱动。" if active else
            f"已检测到本地组件，请核对 {primary_name} 的 R580 专有驱动。" if installed and needs_driver_upgrade else
            "已检测到本地组件，当前环境不适用。" if installed else
            reason
        ),
    }


def _rollback_configured() -> bool:
    try:
        grub = Path("/etc/default/grub").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    return ("gpu_unlock.targets=all" in grub and "module_blacklist=" not in grub
            and os.path.isfile("/usr/sbin/update-grub"))


def _probe_gpu_unlock_prerequisites(hw: dict[str, Any], edition: str) -> dict[str, Any]:
    ed = resolve_edition(edition)
    real_os = platform.system()
    is_linux = ed == "linux" and real_os == "Linux"
    gpus = hw.get("gpus") or hw.get("bare_gpus") or []
    assigned = _assigned_cards(hw)
    supported_gpus = [
        g for g in assigned
        if g.get("gpu_unlock_supported") and str(g.get("device_hex", "")).upper() in GPU_UNLOCK_SUPPORTED_IDS
    ]
    open_flavor_ok = hw.get("nvidia_kernel_flavor") == "open" and not open_module_blocked(hw)
    dkms_bin = "/usr/sbin/dkms" if os.path.isfile("/usr/sbin/dkms") else (
        "/usr/bin/dkms" if os.path.isfile("/usr/bin/dkms") else shutil.which("dkms")
    )
    dkms_installed = bool(is_linux and dkms_bin)
    headers_path = f"/lib/modules/{platform.release()}/build"
    headers_installed = bool(is_linux and os.path.exists(headers_path))
    grub_ready = bool(is_linux and os.path.isfile("/etc/default/grub") and os.path.isfile("/usr/sbin/update-grub"))
    supported_cards = bool(
        supported_gpus and len(supported_gpus) == len(gpus)
        and hw.get("gpu_inventory_complete") and driver_ready(hw, ed)
    )
    return {
        "linux_host": is_linux,
        "nvidia_kernel_flavor_open": bool(open_flavor_ok),
        "dkms": dkms_installed,
        "dkms_binary": dkms_bin if dkms_installed else None,
        "linux_headers": headers_installed,
        "linux_headers_path": headers_path if headers_installed else None,
        "supported_cards": supported_cards,
        "grub_backup_ready": grub_ready,
    }


def get_gpu_unlock_status(hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    ed = resolve_edition(edition)
    gpus = hw.get("gpus") or hw.get("bare_gpus") or []
    real_os = platform.system()
    is_linux = ed == "linux"
    kernel_loaded = False
    cmdline_enabled = False
    pending_reboot = False
    if real_os.lower() == "linux":
        kernel_loaded = os.path.exists("/sys/module/gpu_unlock")
        try:
            cmdline = Path("/proc/cmdline").read_text(encoding="utf-8", errors="ignore")
            cmdline_enabled = "gpu_unlock.targets=" in cmdline
        except Exception:
            cmdline_enabled = False
        if not (kernel_loaded and cmdline_enabled):
            ko_path = f"/lib/modules/{platform.release()}/updates/dkms/gpu_unlock.ko"
            if os.path.isfile(ko_path):
                pending_reboot = True
            else:
                try:
                    dkms_bin = shutil.which("dkms") or "/usr/sbin/dkms"
                    dkms_out = subprocess.check_output([dkms_bin, "status"], encoding="utf-8", errors="replace", timeout=4)
                    if re.search(r"gpu[-_]unlock.*(installed|已安装)", dkms_out, re.IGNORECASE):
                        pending_reboot = True
                except Exception:
                    pending_reboot = False
    is_active = kernel_loaded
    installed = is_active or pending_reboot
    can_rollback = bool(is_linux and real_os.lower() == "linux" and installed and _rollback_configured())

    assigned = _assigned_cards(hw)
    supported_gpus = [g for g in assigned if g.get("gpu_unlock_supported") and
                      str(g.get("device_hex", "")).upper() in GPU_UNLOCK_SUPPORTED_IDS]
    open_blocked = open_module_blocked(hw) or (is_linux and hw.get("nvidia_kernel_flavor") != "open")
    prereqs = _probe_gpu_unlock_prerequisites(hw, ed)
    hw_eligible = (
        is_linux and real_os == "Linux" and not installed and not open_blocked
        and bool(supported_gpus) and len(supported_gpus) == len(gpus)
        and hw.get("gpu_inventory_complete") and driver_ready(hw, ed)
    )
    can_install = bool(
        hw_eligible
        and prereqs["dkms"]
        and prereqs["linux_headers"]
        and prereqs["grub_backup_ready"]
    )
    tier = ""
    if hw_eligible:
        tier = ("recommended" if all(GPU_UNLOCK_SUPPORTED_IDS[g["device_hex"].upper()][2] == "Stable"
                                      for g in supported_gpus) else "experimental")
    plan_id = ""
    if can_install:
        cards_sig = [[c.get("index"), c.get("gpu_uuid"), c.get("device_hex")] for c in supported_gpus]
        plan_id = hashlib.sha256(
            json.dumps(["gpu-unlock-2.0.0", platform.release(), hw.get("driver_version"), cards_sig], sort_keys=True).encode()
        ).hexdigest()
    primary = supported_gpus[0] if supported_gpus else (gpus[0] if gpus else None)

    missing_prereqs: list[str] = []
    if hw_eligible and not can_install:
        if not prereqs["dkms"]:
            missing_prereqs.append("dkms")
        if not prereqs["linux_headers"]:
            missing_prereqs.append(f"linux-headers-{platform.release()}")
        if not prereqs["grub_backup_ready"]:
            missing_prereqs.append("GRUB/update-grub")

    return {
        "id": "gpu_unlock",
        "name": "GPU Unlock",
        "installed": installed,
        "version": "2.0.0" if installed else None,
        "binary": f"/lib/modules/{platform.release()}/updates/dkms/gpu_unlock.ko" if installed else None,
        "status_label": (
            "已加载生效" if is_active else
            "DKMS 已安装（待重启）" if pending_reboot else
            "可一键 DKMS 安装" if can_install else
            f"缺少前置依赖: {', '.join(missing_prereqs)}" if missing_prereqs else
            "不支持或未就绪"
        ),
        "required": False,
        "can_install": can_install,
        "can_auto_install": can_install,
        "install_method": "dkms_kernel_module" if is_linux else "unsupported",
        "download_url": "",
        "plan_id": plan_id,
        "can_rollback": can_rollback,
        "recommendation": tier,
        "action_label": (
            "本机回滚" if can_rollback else
            "已安装" if installed else
            "安装 GPU Unlock" if can_install else
            "查看安装指南" if tier else "查看要求"
        ),
        "repo": "",
        "platform": "Linux" if is_linux else real_os,
        "platform_supported": is_linux,
        "hardware_supported": bool(supported_gpus) and not open_blocked,
        "active": is_active,
        "installed_pending_reboot": pending_reboot,
        "prerequisites": prereqs,
        "gpu_name": primary["name"] if primary else "未检测到 NVIDIA GPU",
        "pci_device_id": primary.get("pci_device_id") if primary else None,
        "gpu_family": primary.get("gpu_unlock_family") if primary else None,
        "support_tier": primary.get("gpu_unlock_status") if primary else "Unsupported",
        "expected_gains": {},
        "linux_install_commands": [],
        "linux_rollback_commands": [],
        "note": (
            "本机回滚会备份启动设置，重启后禁用 GPU Unlock，保留组件文件。" if can_rollback else
            "GPU Unlock 模块已加载。" if is_active else
            "检测到本地 GPU Unlock 文件，模块未加载（请重启生效）。" if installed else
            f"缺少 DKMS 安装前置依赖（{', '.join(missing_prereqs)}），请先安装对应内核头文件与 dkms。" if missing_prereqs else
            "可改善部分张量运算。通过 DKMS 编译并自动备份 GRUB 启动项，支持原子回滚。" if can_install and tier == "recommended" else
            "可改善部分张量运算。需要修改内核和启动项，安装前请阅读风险与回滚说明。" if tier == "recommended" else
            "实验性支持，需修改内核和启动项。建议先在测试机验证。" if tier else
            "V100 不支持 GPU Unlock，请使用 Cosmic Volta 兼容加速。" if hw.get("has_volta_gpu") or any(_is_v100(g) for g in gpus) else
            "RTX 50 系列暂不在项目支持清单中。" if any(re.search(r"RTX\s*50\d\d", str(g.get("name")), re.I) for g in gpus) else
            "请先确认全部显卡和驱动状态。" if not hw.get("gpu_inventory_complete") else
            "需要受支持的 Linux 显卡和开放内核驱动，混插时请核对全部显卡。"
        ),
    }


def calc_turboquant_vram(layers: int = 64, kv_heads: int = 8, head_dim: int = 128, context_tokens: int = 32768) -> dict[str, Any]:
    fp16_bytes = layers * 2 * kv_heads * head_dim * context_tokens * 2
    gib = 1024 ** 3
    fp16_gib = fp16_bytes / gib
    presets = [
        {"id": "fp16", "label": "FP16 原生（1.0×）", "ratio": 1.0, "gib": round(fp16_gib, 2), "cosine": 1.0000, "calibration": False},
        {"id": "q8_0", "label": "Q8 均衡（2.0×）", "ratio": 2.0, "gib": round(fp16_gib / 2.0, 2), "cosine": 0.9992, "calibration": False},
        {"id": "iso4", "label": "Q4 高压缩（3.66×）", "ratio": 3.66, "gib": round(fp16_gib / 3.66, 2), "cosine": 0.9951, "calibration": False},
    ]
    return {
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "context_tokens": context_tokens,
        "fp16_gib": round(fp16_gib, 2),
        "presets": presets,
    }


def get_doctor_report(cfg: CosmicConfig, hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    ed = resolve_edition(edition)
    gpus = hw.get("gpus") or []
    bare = hw.get("bare_gpus") or []
    drv_str = hw.get("driver_version")
    drv_num = parse_driver_num(drv_str)
    ram = hw.get("ram") or {}
    checks: list[dict[str, Any]] = []
    is_mac = ed == "macos" or bool(hw.get("is_apple_silicon"))

    if is_mac:
        # An edition preview can run on a CUDA host. Never relabel its cards as Apple GPUs.
        apple_gpu = next((g for g in gpus if g.get("is_apple_silicon") or g.get("pci_device_id") == "APPLE_SILICON"), None)
        metal = str((apple_gpu or {}).get("driver_version") or "")
        if "metal" not in metal.lower():
            metal = "macOS Metal"
        if apple_gpu:
            g0 = apple_gpu
            checks.append({
                "id": "gpu",
                "title": "Apple Silicon 统一内存 GPU",
                "status": "ok",
                "value": f"{g0['name']} ({round(g0['vram_total_mib']/1024, 1)} GiB 统一内存池)",
                "action": None,
            })
        else:
            checks.append({
                "id": "gpu",
                "title": "macOS 图形加速设备",
                "status": "ok",
                "value": "macOS Metal · 在 Apple 芯片 Mac 上检测统一内存",
                "action": None,
            })
        checks.append({
            "id": "driver",
            "title": "macOS Metal 图形引擎（免驱）",
            "status": "ok",
            "value": f"{metal} · 原生统一内存直连，零驱动配置" if apple_gpu else "macOS Metal · 无需单独安装驱动",
            "action": None,
        })
        ram_tot = ram.get("total_gib", 0)
        ram_status = "ok" if ram_tot >= 15.0 else "warn"
        checks.append({
            "id": "ram",
            "title": "Apple 统一内存 (GPU+CPU 共享)",
            "status": ram_status,
            "value": f"{ram_tot:.1f} GiB 统一内存（实时可用 {ram.get('available_gib', 0):.1f} GiB）",
            "action": None,
        })
    else:
        if gpus:
            checks.append({
                "id": "gpu",
                "title": "NVIDIA 独立显卡",
                "status": "warn" if hw.get("unavailable_gpus") else "ok",
                "value": " · ".join(f"{g['name']} ({g['vram_total_mib']/1024:.1f} GiB)" for g in gpus),
                "action": None,
            })
        elif bare:
            checks.append({
                "id": "gpu",
                "title": "NVIDIA 独立显卡（裸卡）",
                "status": "warn",
                "value": f"检测到 {bare[0]['name']}，尚未安装官方显卡驱动",
                "action": "install_driver",
            })
        else:
            checks.append({
                "id": "gpu",
                "title": "NVIDIA 独立显卡",
                "status": "warn",
                "value": "未检测到 NVIDIA GPU（可继续使用纯 CPU 内存模式或算力计算器）",
                "action": "check_hardware",
            })

        if hw.get("gpu_inventory_complete") is False:
            checks.append({"id": "nvidia_driver", "title": "NVIDIA 显卡驱动", "status": "warn",
                           "value": "设备枚举不完整，请重新检测。", "action": "check_hardware"})
        elif hw.get("unavailable_gpus"):
            checks.append({"id": "nvidia_driver", "title": "NVIDIA 显卡驱动", "status": "warn",
                "value": " · ".join(f"{g['name']} {g.get('reason', '驱动未就绪')}" for g in hw["unavailable_gpus"]),
                "action": "install_driver"})
        elif driver_ready(hw, ed):
            mode_tag = f" · {hw.get('driver_mode')}" if hw.get("driver_mode") else ""
            checks.append({
                "id": "nvidia_driver",
                "title": "NVIDIA 显卡驱动",
                "status": "ok",
                "value": f"Driver {drv_str}{mode_tag} · 已就绪",
                "action": None,
            })
        elif drv_num > 0:
            v100_c = check_v100_driver_compatibility(hw, ed)
            checks.append({
                "id": "nvidia_driver",
                "title": "NVIDIA 显卡驱动",
                "status": "warn",
                "value": v100_c["warning"] if (v100_c.get("has_volta") and v100_c.get("warning")) else f"当前 Driver {drv_str}，建议升级至 R550+ 驱动",
                "action": "upgrade_driver",
            })
        else:
            checks.append({
                "id": "nvidia_driver",
                "title": "NVIDIA 显卡驱动",
                "status": "warn",
                "value": "未检测到 NVIDIA 显卡驱动，请先安装官方驱动。",
                "action": "install_driver",
            })

        cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed)
        checks.append({
            "id": "cuda_toolkit",
            "title": "CUDA 计算环境",
            "status": "ok" if cuda_env.get("ready") or cuda_env.get("status") == "idle" else "warn",
            "value": str(cuda_env.get("status_label") or cuda_env.get("message") or "未检测到 CUDA"),
            "action": None if cuda_env.get("ready") else "install_cuda",
        })

        ram_tot = ram.get("total_gib", 0)
        ram_status = "ok" if ram_tot >= 32 else "warn"
        checks.append({
            "id": "ram",
            "title": "系统物理内存",
            "status": ram_status,
            "value": f"{ram_tot:.1f} GiB 物理内存（可用 {ram.get('available_gib', 0):.1f} GiB）",
            "action": None,
        })

    dl_norm = cfg.download_dir.lower() if os.name == "nt" else os.path.abspath(cfg.download_dir)
    matching_disks = [
        d for d in (hw.get("disks") or [])
        if dl_norm.startswith(d["mount"].lower() if os.name == "nt" else d["mount"])
    ]
    dl_disk = max(matching_disks, key=lambda d: len(d["mount"]), default=None)
    if dl_disk:
        d_status = "ok" if dl_disk["free_gib"] >= 30.0 else "warn"
        checks.append({
            "id": "disk",
            "title": f"模型存储磁盘 ({dl_disk['mount']})",
            "status": d_status,
            "value": f"可用 {dl_disk['free_gib']:.1f} GiB / 总计 {dl_disk['total_gib']:.0f} GiB",
            "action": None,
        })

    return {
        "overall": "ok" if all(c["status"] == "ok" for c in checks) else "warn",
        "driver_download_url": (
            ""
            if is_mac
            else (
                "https://www.nvidia.cn/drivers/unix/"
                if ed == "linux"
                else "https://www.nvidia.cn/drivers/lookup/"
            )
        ),
        "recommended_driver": (
            "macOS Metal 原生免驱"
            if is_mac
            else (f"保留当前驱动 {drv_str}" if driver_ready(hw, ed) else "请检查全部显卡的共同驱动")
        ),
        "checks": checks,
    }


def _default_core_ready(bins: dict, edition: str) -> bool:
    keys = ("cosmic_mlx",) if edition == "macos" else ("freetoken", "strata")
    return any(dedicated_ready(bins.get(key)) for key in keys)


def _gpu_tools(hw: dict, cuda: dict) -> list[dict]:
    return diagnostics.catalog(hw, cuda, default_runtimes_dir(), ready=driver_ready(hw, "linux"),
                               assigned=_assigned_cards(hw))


def _with_unified_addon_fields(
    row: dict[str, Any],
    *,
    version: str | None = None,
    binary: str | None = None,
    status_label: str | None = None,
    can_auto_install: bool | None = None,
    install_method: str | None = None,
    platform_supported: bool | None = None,
) -> dict[str, Any]:
    out = dict(row)
    installed = bool(out.get("installed"))
    out.setdefault("version", version)
    out.setdefault("binary", binary)
    out.setdefault("status_label", status_label or ("已安装" if installed else str(out.get("action_label") or "未安装")))
    out.setdefault("can_auto_install", bool(out.get("can_install")) if can_auto_install is None else bool(can_auto_install))
    out.setdefault("install_method", install_method or "builtin")
    out.setdefault("download_url", "")
    out.setdefault("platform_supported", bool(out.get("available_on_edition", True)) if platform_supported is None else bool(platform_supported))
    return out


def get_addons(cfg: CosmicConfig, hw: dict[str, Any], edition: str | None = None, *,
               hardware_components: tuple[dict, dict] | None = None) -> list[dict[str, Any]]:
    """Add-on software, drivers & remote access installers available in Hardware & Plugins tab."""
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    vllm_py = bins.get("vllm_python")
    tq_installed = has_multi_turboquant(vllm_py)
    drv_ok = driver_ready(hw, ed)
    bare = hw.get("bare_gpus") or []
    ts = get_tailscale_status(cfg)
    gu, vr = hardware_components or (
        get_gpu_unlock_status(hw, edition=ed),
        get_volta_revive_status(hw, cfg=cfg, edition=ed),
    )
    td = _detect_todesk(ed)

    if ed == "macos":
        mlx_ready = _default_core_ready(bins, ed)
        metal_ready = bool(bins.get("llamacpp"))
        tq_ready = bool(mlx_ready or metal_ready)
        return [
            _with_unified_addon_fields({
                "id": "cosmic_apple_metal",
                "name": "Apple 芯片原生硬件加速",
                "category": "macOS 原生加速",
                "installed": True,
                "builtin_ready": True,
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": "已自动适配 Apple 芯片统一内存高速通道，无需安装额外驱动，开箱即可流畅运行本地大模型。",
                "action_label": "已原生就绪",
                "command": "",
                "download_url": "",
            }, version="Metal", status_label="已原生就绪", can_auto_install=False, install_method="builtin_metal", platform_supported=True),
            _with_unified_addon_fields({
                "id": "turboquant",
                "name": "Cosmic 长文省内存加速",
                "category": "推理加速附加包",
                "installed": tq_ready,
                "builtin_ready": tq_ready,
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": "已内置智能显存压缩与对话缓存复用，长文档和多轮对话大幅省内存、首字响应更快。",
                "action_label": "已安装 · 自动就绪" if tq_ready else "随 Cosmic 苹果引擎自动就绪",
                "command": "",
                "download_url": "",
            }, status_label="已就绪" if tq_ready else "待引擎就绪", can_auto_install=False, install_method="builtin", platform_supported=True),
            _with_unified_addon_fields({
                "id": "flash_attention",
                "name": "Cosmic 苹果极速出字加速",
                "category": "推理加速附加包",
                "installed": mlx_ready,
                "builtin_ready": mlx_ready,
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": "专为 Apple 芯片深度优化，出字速度较常规运行最高提升 2–3 倍。",
                "action_label": "已安装 · 自动就绪" if mlx_ready else "在上方引擎栏一键安装",
                "command": "",
                "download_url": "",
            }, status_label="已就绪" if mlx_ready else "待引擎就绪", can_auto_install=False, install_method="builtin", platform_supported=True),
            _with_unified_addon_fields({
                "id": "todesk_addon",
                "name": "ToDesk 远程控制客户端（可选）",
                "category": "远程桌面协作",
                "installed": td["installed"],
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": td["note"],
                "action_label": "已安装" if td["installed"] else "一键安装 ToDesk",
                "command": "",
                "download_url": TODESK_MACOS_URL,
            }, version=td.get("version"), binary=td.get("binary"), status_label="已安装" if td["installed"] else "未安装", can_auto_install=True, install_method="brew_or_dmg", platform_supported=True),
            _with_unified_addon_fields({
                "id": "tailscale_addon",
                "name": "Tailscale 私有组网客户端（可选）",
                "category": "进阶网络扩展",
                "installed": bool(ts.get("installed")),
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": "奇点工厂已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
                "action_label": "已安装" if ts.get("installed") else "一键安装 Tailscale",
                "command": "",
                "download_url": "https://tailscale.com/download",
            }, version=ts.get("version"), binary=ts.get("binary"), status_label="已连接" if ts.get("connected") else ("已安装" if ts.get("installed") else "未安装"), can_auto_install=True, install_method="brew_or_pkg", platform_supported=True),
        ]

    # Optional compatibility engines may provide attention kernels without satisfying the default.
    attention_ready = _default_core_ready(bins, ed) or bool(bins.get("llamacpp"))
    tq_ready = bool(tq_installed or attention_ready)
    cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed)
    addons: list[dict[str, Any]] = [
        _with_unified_addon_fields({
            "id": component["id"],
            "name": component["name"],
            "category": "硬件插件",
            "installed": component["installed"] if ed == "linux" else False,
            "active": component["active"] if ed == "linux" else False,
            "required": False,
            "can_install": component["can_install"],
            "recommendation": component["recommendation"],
            "plan_id": component.get("plan_id", ""),
            "gpu_name": component["gpu_name"],
            "can_rollback": component["can_rollback"],
            "available_on_edition": ed == "linux",
            "linux_only": True,
            "requires_sudo": component["can_rollback"] or (component["id"] == "gpu_unlock" and component["can_install"]),
            "summary": component["note"],
            "action_label": component["action_label"] if ed == "linux" else "仅 Linux 可用",
            "command": "",
            "download_url": "",
        }, version=component.get("version"), binary=component.get("binary"), status_label=component.get("status_label"), can_auto_install=component["can_install"], install_method=component.get("install_method", "linux_only"), platform_supported=(ed == "linux"))
        for component in (vr, gu)
    ]
    if ed == "linux":
        for addon in _gpu_tools(hw, cuda_env):
            addon.pop("_variant", None)
            aid = addon.get("id")
            if aid == "dcgm":
                addons.append(_with_unified_addon_fields(
                    addon,
                    version=None,
                    binary="/usr/bin/dcgmi" if addon.get("installed") else None,
                    status_label="已验证可用" if addon.get("diagnostic_ready") else ("已安装（待核验）" if addon.get("installed") else "未安装"),
                    can_auto_install=bool(addon.get("can_install")),
                    install_method="apt_or_dnf",
                    platform_supported=True,
                ))
            elif aid == "gpu_burn":
                burn_dir = diagnostics.verified_burn_dir(default_runtimes_dir()) if addon.get("installed") else None
                addons.append(_with_unified_addon_fields(
                    addon,
                    version=diagnostics.BURN_REV[:8] if addon.get("installed") else None,
                    binary=str(burn_dir / "gpu_burn") if burn_dir else None,
                    status_label="已验证可用" if addon.get("diagnostic_ready") else ("已安装" if addon.get("installed") else "未安装"),
                    can_auto_install=bool(addon.get("can_install")),
                    install_method="cuda_compile_or_prebuilt",
                    platform_supported=True,
                ))
            else:
                addons.append(_with_unified_addon_fields(addon))
    addons += [
        _with_unified_addon_fields({
            "id": "nvidia_driver",
            "name": "NVIDIA 显卡驱动",
            "category": "独立底层环境",
            "installed": drv_ok or bool(hw.get("driver_installed")),
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": ed == "linux",
            "summary": (
                f"已安装 Driver {hw.get('driver_version')}，全部显卡正常。"
                if drv_ok else (
                    f"已检测到 Driver {hw.get('driver_version')}，请检查与当前显卡的兼容性。"
                    if hw.get("driver_installed")
                    else "未检测到 NVIDIA 显卡驱动。"
                )
            ),
            "action_label": "切换 / 修复驱动" if (drv_ok or hw.get("driver_installed")) else "安装 NVIDIA 驱动",
            "command": "",
            "download_url": "https://www.nvidia.cn/drivers/unix/" if ed == "linux" else "https://www.nvidia.cn/drivers/lookup/",
        }, version=hw.get("driver_version"), status_label="已就绪" if drv_ok else ("需核对" if hw.get("driver_installed") else "未安装"), can_auto_install=(ed == "linux"), install_method="apt_driver" if ed == "linux" else "official_download", platform_supported=True),
        _with_unified_addon_fields({
            "id": "cuda_toolkit",
            "name": "CUDA 计算环境",
            "category": "独立底层环境",
            "installed": bool(cuda_env.get("ready") or cuda_env.get("runtime_ready")),
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": str(cuda_env.get("message") or ""),
            "action_label": "切换 / 修复 CUDA" if cuda_env.get("runtime_ready") else "一键安装 CUDA 环境",
            "command": "",
            "download_url": "https://developer.nvidia.com/cuda-downloads",
        }, version=cuda_env.get("active_version") or cuda_env.get("nvcc_version"), binary=cuda_env.get("nvcc_path"), status_label=str(cuda_env.get("status_label") or "未检测到 CUDA"), can_auto_install=False, install_method="official_download", platform_supported=True),
        _with_unified_addon_fields({
            "id": "todesk_addon",
            "name": "ToDesk 远程控制客户端",
            "category": "远程桌面协作",
            "installed": td["installed"],
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": ed == "linux",
            "summary": td["note"],
            "action_label": "已安装" if td["installed"] else ("安装 ToDesk" if ed == "windows" else "官方下载"),
            "command": "",
            "download_url": TODESK_LINUX_URL if ed == "linux" else TODESK_MACOS_URL,
        }, version=td.get("version"), binary=td.get("binary"), status_label="运行中" if td.get("running") else ("已安装" if td["installed"] else "未安装"), can_auto_install=True, install_method="exe_silent" if ed == "windows" else "deb_rpm_sudo", platform_supported=True),
        _with_unified_addon_fields({
            "id": "turboquant",
            "name": "Cosmic 显存极限压缩",
            "category": "推理加速附加包",
            "installed": tq_ready,
            "builtin_ready": tq_ready,
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": "已内置于 Cosmic 推理引擎，自动大幅压缩长对话显存占用（最高省 4.7× 显存），无需手动配置。",
            "action_label": "已安装 · 自动就绪" if tq_ready else "随 Cosmic 核心自动安装",
            "command": "",
            "download_url": "",
        }, status_label="已就绪" if tq_ready else "待引擎就绪", can_auto_install=False, install_method="builtin", platform_supported=True),
        _with_unified_addon_fields({
            "id": "flash_attention",
            "name": "Cosmic 极速响应加速",
            "category": "推理加速附加包",
            "installed": attention_ready,
            "builtin_ready": attention_ready,
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": "已内置于 Cosmic 推理引擎，自动降低长文本首字等待时间与显存峰值，让对话更跟手。",
            "action_label": "已安装 · 自动就绪" if attention_ready else "随 Cosmic 核心自动安装",
            "command": "",
            "download_url": "",
        }, status_label="已就绪" if attention_ready else "待引擎就绪", can_auto_install=False, install_method="builtin", platform_supported=True),
        _with_unified_addon_fields({
            "id": "tailscale_addon",
            "name": "Tailscale 私有组网客户端（可选）",
            "category": "进阶网络扩展",
            "installed": bool(ts.get("installed")),
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": ed == "linux",
            "summary": "奇点工厂已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
            "action_label": "已安装" if ts.get("installed") else "一键安装 Tailscale",
            "command": "",
            "download_url": "https://tailscale.com/download",
        }, version=ts.get("version"), binary=ts.get("binary"), status_label="已连接" if ts.get("connected") else ("已安装" if ts.get("installed") else "未安装"), can_auto_install=True, install_method="install_sh_sudo" if ed == "linux" else "msi_silent", platform_supported=True),
    ]
    return addons


# Only use the reviewed helper bundled beside this backend, never another
# installation's copy. Pass the exact verified bytes to bash to avoid re-opening it.
_GPU_ROLLBACK_SHA256 = "7d1ec116a6eb9fa69c54150d90a5f655bd56b132fefecc494258c2d2c0ca2682"


def _rollback_source() -> str | None:
    backend = Path(__file__).resolve().parent.parent
    resources = backend.parent if backend.name == "backend" else backend
    script = resources / "scripts" / "cosmicvllm-linux-gpu-unlock.sh"
    try:
        data = script.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != _GPU_ROLLBACK_SHA256:
        return None
    return data.decode("utf-8")


def _install_volta_local(cfg: CosmicConfig, plan: str) -> dict[str, Any]:
    def recheck() -> None:
        current = get_volta_revive_status(get_hardware_snapshot(force=True), cfg, "linux")
        if not current.get("can_install") or current.get("plan_id") != plan:
            raise ValueError("显卡或安装条件已变化，请刷新后确认。")

    if not _VOLTA_LOCK.acquire(blocking=False):
        return {"ok": False, "can_install": False, "message": "正在安装 Cosmic Volta 兼容加速。"}
    try:
        recheck()
        task = ADDON_TASKS.create("volta_revive", "Cosmic Volta 兼容加速")

        def progress(percent: int, message: str) -> None:
            ADDON_TASKS.update(task["id"], progress=percent, message=message, append_log=message)

        def worker() -> None:
            try:
                install_volta(default_runtimes_dir(), progress, recheck)
                clear_runtime_caches()
                ADDON_TASKS.update(task["id"], status="completed", progress=100,
                                   message="Cosmic Volta 兼容加速已安装，下次加载 V100 模型时使用。")
            except ValueError as exc:
                ADDON_TASKS.update(task["id"], status="failed", message=str(exc))
            except Exception:
                ADDON_TASKS.update(task["id"], status="failed", message="安装未完成，请刷新组件状态。")
            finally:
                _VOLTA_LOCK.release()

        threading.Thread(target=worker, name="addon-volta-compat", daemon=True).start()
    except Exception:
        if "task" in locals():
            ADDON_TASKS.update(task["id"], status="failed", message="无法启动安装任务。")
        _VOLTA_LOCK.release()
        return {"ok": False, "can_install": False, "message": "安装条件已变化，请刷新显卡和组件状态。"}
    return {"ok": True, "message": "正在安装 Cosmic Volta 兼容加速。", "task": task}


def _verify_sudo_password(pwd: str) -> bool:
    if not pwd or not shutil.which("sudo"):
        return False
    try:
        proc = subprocess.run(
            ["sudo", "-S", "-k", "-p", "", "true"],
            input=pwd + "\n",
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _install_gpu_tool(addon_id: str, cfg: CosmicConfig, plan: str, *, sudo_password: str = "") -> dict[str, Any]:
    pwd = sudo_password or ""
    sudo_password = ""

    def current():
        hw = get_hardware_snapshot(force=True)
        cuda = detect_cuda_environment(cfg=cfg, hw=hw, edition="linux")
        addon = next(row for row in _gpu_tools(hw, cuda) if row["id"] == addon_id)
        cards = _assigned_cards(hw)
        identity = (hw.get("driver_version"), hw.get("cuda_version"),
                    [(c.get("gpu_uuid"), c.get("device_hex"), c.get("name")) for c in cards])
        return addon, cards, identity

    # Pre-check whether privileged APT needs a sudo password prompt (e.g., ToDesk/RustDesk/no polkit agent).
    try:
        preview_addon, _, _ = current()
    except Exception:
        preview_addon = None
    needs_priv_install = bool(
        preview_addon
        and preview_addon.get("can_install")
        and preview_addon.get("plan_id") == plan
        and preview_addon.get("requires_sudo")
    )
    if needs_priv_install and not _can_sudo_nopasswd():
        if pwd:
            if not _verify_sudo_password(pwd):
                pwd = ""
                return {
                    "ok": False,
                    "needs_sudo_password": True,
                    "addon_id": addon_id,
                    "message": "管理员 sudo 密码不正确，请重新输入。",
                }
        elif not diagnostics._has_polkit_agent():
            title = diagnostics.NAMES[addon_id]
            return {
                "ok": False,
                "needs_sudo_password": True,
                "addon_id": addon_id,
                "message": f"安装 {title} 需要本机管理员授权，请输入 sudo 密码。",
            }

    if not _GPU_DIAG_LOCK.acquire(blocking=False):
        pwd = ""
        return {"ok": False, "message": "另一项显卡工具正在安装或检查。"}
    try:
        title = diagnostics.NAMES[addon_id]
        task = ADDON_TASKS.create(addon_id, title)

        def progress(percent: int, message: str) -> None:
            ADDON_TASKS.update(task["id"], progress=percent, message=message, append_log=message)

        def worker() -> None:
            nonlocal pwd
            changed = "显卡或安装条件已变化，请刷新后确认。"
            installed_now = False
            try:
                addon, cards, original = current()

                def recheck(*, after_setup: bool = False) -> None:
                    item, _, identity = current()
                    # Installing missing compilers changes only the toolchain part of the plan.
                    if (identity != original or not item["can_install"]
                            or (item["requires_sudo"] if after_setup else item["plan_id"] != plan)):
                        raise diagnostics.InstallError(changed)

                if addon["can_install"] and addon["plan_id"] == plan:
                    variant = addon["_variant"]
                    if addon_id == "gpu_burn":
                        diagnostics.install_burn(default_runtimes_dir(), variant, recheck, progress, sudo_password=pwd)
                    else:
                        diagnostics.install_dcgm(variant, recheck, progress, sudo_password=pwd)
                    addon, cards, identity = current()
                    if identity != original or not addon.get("check_plan_id"):
                        raise diagnostics.InstallError("安装后未能确认组件或显卡状态，请刷新并重新检查。")
                    installed_now = True
                elif not plan or addon.get("check_plan_id") != plan:
                    raise diagnostics.InstallError(changed)
                progress(98 if installed_now else 50, f"检查 {title} 可用性，不运行压测")
                diagnostics.check_available(addon_id, default_runtimes_dir(), addon["check_plan_id"], cards)
                ADDON_TASKS.update(task["id"], status="completed", progress=100,
                                   message=f"{title} {'已安装，' if installed_now else ''}可用性检查通过。未启动测试。")
            except diagnostics.InstallError as exc:
                message = (f"{title} 已安装，检查未通过。" if installed_now else "") + str(exc)
                ADDON_TASKS.update(task["id"], status="failed", message=message, append_log=message)
            except Exception:
                ADDON_TASKS.update(task["id"], status="failed", message=f"{title} 操作未完成，请刷新后检查运行环境。")
            finally:
                pwd = ""
                _GPU_DIAG_LOCK.release()

        threading.Thread(target=worker, name="addon-" + addon_id, daemon=True).start()
    except Exception:
        pwd = ""
        _GPU_DIAG_LOCK.release()
        if "task" in locals():
            ADDON_TASKS.update(task["id"], status="failed", message="无法启动安装任务。")
        return {"ok": False, "message": "无法启动安装任务。"}
    return {"ok": True, "message": task["message"], "task": task}


def install_addon(
    addon_id: str,
    cfg: CosmicConfig,
    edition: str | None = None,
    sudo_password: str = "",
    is_remote: bool = False,
    driver_plan: str = "",
) -> dict[str, Any]:
    ed = resolve_edition(edition)
    real_os = platform.system().lower()
    pwd = sudo_password or ""
    sudo_password = ""

    def _needs_auth() -> bool:
        return real_os == "linux" and not _can_sudo_nopasswd() and not pwd and not _can_pkexec_local(is_remote)

    if addon_id == "dcgm_repair":
        if is_remote or ed != "linux" or real_os != "linux":
            pwd = ""
            return {"ok": False, "message": "请在 Linux 本机执行 DCGM 修复。"}
        if not diagnostics._which("dcgmi"):
            pwd = ""
            return {"ok": False, "message": "本机尚未安装 NVIDIA DCGM，请先点击安装。"}
        if not _can_sudo_nopasswd():
            if pwd:
                if not _verify_sudo_password(pwd):
                    pwd = ""
                    return {
                        "ok": False, "needs_sudo_password": True, "addon_id": addon_id,
                        "message": "管理员 sudo 密码不正确，请重新输入。",
                    }
            elif not diagnostics._has_polkit_agent():
                return {
                    "ok": False, "needs_sudo_password": True, "addon_id": addon_id,
                    "message": "一键修复 DCGM（重启服务并开启持久模式）需要管理员授权，请输入 sudo 密码。",
                }
        if not _GPU_DIAG_LOCK.acquire(blocking=False):
            pwd = ""
            return {"ok": False, "message": "另一项显卡工具正在安装或检查。"}
        task = ADDON_TASKS.create("dcgm", "NVIDIA DCGM 一键修复")

        def _repair_worker() -> None:
            nonlocal pwd
            try:
                def _prog(percent: int, message: str) -> None:
                    ADDON_TASKS.update(task["id"], progress=percent, message=message, append_log=message)

                diagnostics.repair_dcgm(_prog, sudo_password=pwd)
                hw_now = get_hardware_snapshot(force=True)
                cuda_now = detect_cuda_environment(cfg=cfg, hw=hw_now, edition="linux")
                row = next((r for r in _gpu_tools(hw_now, cuda_now) if r["id"] == "dcgm"), None)
                cards = _assigned_cards(hw_now)
                if row and row.get("check_plan_id"):
                    diagnostics.check_available("dcgm", default_runtimes_dir(), row["check_plan_id"], cards)
                ADDON_TASKS.update(task["id"], status="completed", progress=100,
                                   message="NVIDIA DCGM 服务与持久模式已修复并验证就绪。")
            except diagnostics.InstallError as exc:
                ADDON_TASKS.update(task["id"], status="failed", message=str(exc), append_log=str(exc))
            except Exception:
                ADDON_TASKS.update(task["id"], status="failed", message="DCGM 修复未完成，请检查驱动与 systemd 服务状态。")
            finally:
                pwd = ""
                _GPU_DIAG_LOCK.release()

        threading.Thread(target=_repair_worker, name="addon-dcgm-repair", daemon=True).start()
        return {"ok": True, "message": "正在一键修复 DCGM 服务与持久模式…", "task": task}

    if addon_id in diagnostics.NAMES:
        if is_remote or ed != "linux" or real_os != "linux" or not driver_plan:
            pwd = ""
            return {"ok": False, "message": "请在 Linux 本机确认安装。"}
        return _install_gpu_tool(addon_id, cfg, driver_plan, sudo_password=pwd)
    if addon_id == "volta_revive":
        if is_remote or ed != "linux" or real_os != "linux" or not driver_plan or pwd:
            return {"ok": False, "can_install": False, "message": "请在 Linux 本机确认安装，无需管理员密码。"}
        return _install_volta_local(cfg, driver_plan)
    if addon_id == "gpu_unlock":
        return _install_gpu_unlock_local(
            get_hardware_snapshot(force=True) if (not is_remote and ed == "linux" and real_os == "linux" and driver_plan) else {},
            driver_plan=driver_plan,
            sudo_password=pwd,
            is_remote=is_remote or ed != "linux" or real_os != "linux",
        )

    if addon_id == "gpu_unlock_rollback":
        if is_remote or ed != "linux" or real_os != "linux":
            return {"ok": False, "message": "请在 Linux 本机确认回滚。"}
        if not get_gpu_unlock_status({}, edition="linux")["can_rollback"]:
            return {"ok": False, "message": "未检测到可自动回滚的 GPU Unlock 启动设置。"}
        source = _rollback_source()
        if not source:
            return {"ok": False, "message": "本机回滚脚本未通过完整性校验，未修改启动设置。"}
        if _needs_auth():
            return {
                "ok": False, "needs_sudo_password": True, "addon_id": addon_id,
                "message": "回滚需本机管理员授权。重启后禁用 GPU Unlock，保留已安装文件。",
            }
        task = ADDON_TASKS.create(addon_id, "GPU Unlock 本机回滚")

        def _worker() -> None:
            nonlocal pwd
            try:
                ADDON_TASKS.update(task["id"], progress=35, message="正在备份并更新本机启动设置。")
                rc = _run_privileged_stream(
                    ["/bin/bash", "-p", "-c", source, "gpu-unlock", "rollback"], task["id"],
                    sudo_password=pwd, is_remote=False, timeout_s=300,
                )
                if rc == 0:
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, reboot_required=True,
                                       message="已更新启动设置，重启后请复核 GPU Unlock 状态。")
                else:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0,
                                       message=f"回滚未完成（退出码 {rc}），请核对启动设置。")
            except Exception as exc:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=_scrub_runtime_log(str(exc)))
            finally:
                pwd = ""

        threading.Thread(target=_worker, name="addon-gpu-unlock-rollback", daemon=True).start()
        return {"ok": True, "task": task, "message": task["message"]}

    if addon_id == "nvidia_driver":
        if ed == "linux" and real_os == "linux":
            if _needs_auth():
                return {
                    "ok": False,
                    "needs_sudo_password": True,
                    "addon_id": addon_id,
                    "message": "安装已确认的驱动需要本机管理员权限。",
                }
            if not driver_plan:
                return {"ok": False, "message": "请先检查显卡并确认驱动方案。"}
            if not _DRIVER_LOCK.acquire(blocking=False):
                return {"ok": False, "message": "正在处理其他驱动安装任务。"}

            def _drv_worker() -> None:
                nonlocal pwd
                try:
                    tid = task["id"]
                    ADDON_TASKS.update(tid, progress=15, message="正在复核所有显卡与软件包变更…")
                    current = check_nvidia_driver(get_hardware_snapshot(force=True), edition="linux")
                    if not current.get("can_install") or current.get("plan_id") != driver_plan:
                        ADDON_TASKS.update(tid, status="failed", progress=0,
                                           message="设备或驱动方案已变化，请重新检查并确认。")
                        return
                    spec = f"{current['recommended_package']}={current['recommended_version']}"
                    ADDON_TASKS.update(tid, progress=25, message=f"正在安装 {spec}", append_log=spec)
                    rc = _run_privileged_stream(["/usr/bin/apt-get", "install", "-y", spec], tid,
                                                sudo_password=pwd, is_remote=is_remote, timeout_s=900)
                    if rc == 0:
                        ADDON_TASKS.update(tid, status="completed", progress=100, reboot_required=True,
                                           message="安装完成。请保存工作，重启系统后重新检测全部显卡。")
                    else:
                        ADDON_TASKS.update(tid, status="failed", progress=0, message=f"驱动安装失败 (code {rc})，请检查日志")
                except Exception as e:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0, message=_scrub_runtime_log(str(e)))
                finally:
                    pwd = ""
                    _DRIVER_LOCK.release()

            try:
                task = ADDON_TASKS.create("nvidia_driver", "NVIDIA 驱动安装")
                threading.Thread(target=_drv_worker, name="addon-nvidia-driver", daemon=True).start()
            except Exception:
                _DRIVER_LOCK.release()
                raise
            return {"ok": True, "task": task, "message": task["message"]}

        if ed != "windows" or real_os != "windows":
            return {"ok": False, "message": "请在对应操作系统上检查驱动。"}
        return {
            "ok": True,
            "open_url": "https://www.nvidia.cn/drivers/lookup/",
            "message": "已为你打开 NVIDIA Windows 官方驱动检测下载页面，安装包完成后刷新遥测即可。",
        }

    if addon_id in ("todesk", "todesk_addon"):
        return _install_todesk_native(ed, real_os, sudo_password=pwd, is_remote=is_remote)

    if addon_id == "tailscale_addon":
        return _install_tailscale_native(cfg, ed, real_os, sudo_password=pwd, is_remote=is_remote)

    return {
        "ok": True,
        "message": f"组件 {addon_id} 环境校验完成，将在首次加载对应模式时自动启用。",
    }


def execute_env_action(
    target: str,
    action: str,
    cfg: CosmicConfig,
    hw: dict[str, Any],
    *,
    config_store: Any = None,
    edition: str | None = None,
    version: str = "",
    cuda_path: str = "",
    sudo_password: str = "",
    driver_plan: str = "",
    is_remote: bool = False,
) -> dict[str, Any]:
    """Independent 1-click install / switch / repair / uninstall handler for NVIDIA Driver vs CUDA Toolkit."""
    ed = resolve_edition(edition)
    real_os = platform.system().lower()
    tgt = (target or "").strip().lower()
    act = (action or "").strip().lower()

    if tgt == "nvidia_driver":
        if act == "repair":
            fresh_hw = get_hardware_snapshot(force=True)
            rep = check_nvidia_driver(fresh_hw, edition=ed)
            return {
                "ok": bool(rep.get("ok") or rep.get("driver_installed")),
                "target": tgt,
                "action": act,
                "driver_report": rep,
                "message": rep.get("message") or "已完成 NVIDIA 显卡驱动刷新与复检。",
            }
        if act in ("install", "switch"):
            if ed == "linux" and real_os == "linux" and driver_plan:
                return install_addon(
                    "nvidia_driver", cfg, edition=ed, sudo_password=sudo_password,
                    is_remote=is_remote, driver_plan=driver_plan,
                )
            fresh_hw = get_hardware_snapshot(force=True)
            rep = check_nvidia_driver(fresh_hw, edition=ed)
            if ed == "windows":
                v100_c = check_v100_driver_compatibility(fresh_hw, "windows")
                hint = (
                    f"检测到 V100，推荐安装 {v100_c['recommended_series']}。"
                    if v100_c.get("has_volta")
                    else "已打开 NVIDIA Windows 官方驱动下载页（推荐 R550 / R566 / R572+）。"
                )
                return {
                    "ok": True,
                    "target": tgt,
                    "action": act,
                    "open_url": "https://www.nvidia.cn/drivers/lookup/",
                    "driver_report": rep,
                    "message": hint,
                }
            return {
                "ok": bool(rep.get("can_install") or rep.get("ok")),
                "target": tgt,
                "action": act,
                "driver_report": rep,
                "message": rep.get("message") or "请先确认匹配的 Linux 驱动版本方案。",
            }
        if act == "uninstall":
            if ed == "windows":
                return {
                    "ok": True,
                    "target": tgt,
                    "action": act,
                    "manual_required": True,
                    "command": "appwiz.cpl",
                    "message": "Windows 卸载显卡驱动需在「控制面板 → 卸载程序」或 DDU 安全模式执行，避免黑屏失联。",
                }
            return {
                "ok": True,
                "target": tgt,
                "action": act,
                "manual_required": True,
                "command": "sudo apt-get purge -y 'nvidia-driver-*' 'libnvidia-*' && sudo apt-get autoremove -y",
                "message": "为防止远程失联，Linux 卸载显卡驱动请在本机终端确认执行上述命令后重启。",
            }
        raise ValueError(f"不支持的驱动操作: {action}")

    if tgt == "cuda_toolkit":
        if act == "switch":
            chosen_path = (cuda_path or "").strip()
            chosen_ver = (version or "").strip()
            if chosen_path and not os.path.isdir(chosen_path):
                raise ValueError(f"指定的 CUDA 目录不存在：{chosen_path}")
            if config_store is not None:
                config_store.update({
                    "preferred_cuda_path": chosen_path,
                    "preferred_cuda_version": chosen_ver,
                })
                cfg = config_store.config
            _CUDA_ENV_CACHE.update(ts=0.0, key="", data=None)
            clear_runtime_caches()
            cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed, force=True)
            return {
                "ok": True,
                "target": tgt,
                "action": act,
                "cuda_env": cuda_env,
                "message": (
                    f"已切换 CUDA 环境至 {chosen_path or chosen_ver or '系统默认'}。"
                ),
            }
        if act == "repair":
            _CUDA_ENV_CACHE.update(ts=0.0, key="", data=None)
            clear_runtime_caches()
            if real_os == "linux":
                std_dir = default_runtimes_dir() / "standard"
                if std_dir.is_dir():
                    _restore_linux_sonames(std_dir)
            cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed, force=True)
            return {
                "ok": bool(cuda_env.get("runtime_ready")),
                "target": tgt,
                "action": act,
                "cuda_env": cuda_env,
                "message": (
                    f"CUDA 环境修复并复检完成：{cuda_env.get('status_label')}"
                    if cuda_env.get("runtime_ready")
                    else "复检仍未检测到 CUDA 运行库，请点击「安装 CUDA」部署运行环境。"
                ),
            }
        if act == "install":
            # A toolkit request must never silently install a model server.
            return {
                "ok": True,
                "target": tgt,
                "action": act,
                "open_url": "https://developer.nvidia.com/cuda-downloads",
                "message": "请在 NVIDIA 官网选择对应系统的 CUDA Toolkit，安装后点击「检测/修复」。",
            }
        if act == "uninstall":
            removed = False
            cuda_managed = default_runtimes_dir() / "cuda"
            if cuda_managed.is_dir():
                shutil.rmtree(cuda_managed, ignore_errors=True)
                removed = True
            if config_store is not None:
                config_store.update({"preferred_cuda_path": "", "preferred_cuda_version": ""})
                cfg = config_store.config
            _CUDA_ENV_CACHE.update(ts=0.0, key="", data=None)
            clear_runtime_caches()
            cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed, force=True)
            return {
                "ok": True,
                "target": tgt,
                "action": act,
                "cuda_env": cuda_env,
                "message": (
                    "已卸载托管 CUDA 运行库并重置自定义 CUDA 路径。"
                    if removed
                    else "已重置自定义 CUDA 路径配置（系统全局 CUDA Toolkit 如需彻底移除请在系统包管理器卸载）。"
                ),
            }
        raise ValueError(f"不支持的 CUDA 操作: {action}")

    raise ValueError(f"未知环境目标: {target}")


def _download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str = "",
    reject_html: bool = True,
    timeout: int = 180,
) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("仅允许使用 HTTPS 协议下载安装包")
    req = urllib.request.Request(url, headers={"User-Agent": "CosmicFactory/4.2.0"})
    digest = hashlib.sha256()
    total = 0
    head = b""
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            if not head:
                head = chunk[:256]
                if reject_html and head.lstrip().lower().startswith((b"<!doctype", b"<html", b"<!--")):
                    raise ValueError("下载源返回网页而非安装包")
            total += len(chunk)
            digest.update(chunk)
            out.write(chunk)
    if total == 0:
        raise ValueError("下载文件为空")
    if expected_sha256 and digest.hexdigest().lower() != expected_sha256.lower():
        raise ValueError("安装包 SHA-256 校验失败")
    return dest


def _download_via_github_mirrors(
    raw_url: str,
    dest: Path,
    *,
    expected_sha256: str = "",
    timeout: int = 180,
) -> Path:
    parsed_raw = urllib.parse.urlparse(raw_url)
    if parsed_raw.scheme != "https" or not parsed_raw.netloc:
        raise ValueError("仅允许 HTTPS 下载地址")
    last_err: Exception | None = None
    for prefix in GITHUB_MIRRORS:
        candidate_url = f"{prefix}{raw_url}" if prefix else raw_url
        parsed_cand = urllib.parse.urlparse(candidate_url)
        if parsed_cand.scheme != "https" or not parsed_cand.netloc:
            continue
        try:
            dest.unlink(missing_ok=True)
            return _download_file(
                candidate_url,
                dest,
                expected_sha256=expected_sha256,
                reject_html=True,
                timeout=timeout,
            )
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
    raise RuntimeError(str(last_err or "镜像下载失败"))


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("压缩包包含非法路径")
            target = (dest_root / rel).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError("压缩包路径越界")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, target.open("wb") as out:
                    if src is not None:
                        shutil.copyfileobj(src, out)


def _install_gpu_unlock_local(
    hw: dict[str, Any],
    *,
    driver_plan: str,
    sudo_password: str = "",
    is_remote: bool = False,
) -> dict[str, Any]:
    pwd = sudo_password or ""
    sudo_password = ""
    real_os = platform.system().lower()
    if is_remote or real_os != "linux" or not driver_plan:
        return {"ok": False, "can_install": False, "message": "请在 Linux 本机核对 GPU Unlock 前置条件并确认安装方案。"}
    status = get_gpu_unlock_status(hw, edition="linux")
    if not status.get("can_install") or status.get("plan_id") != driver_plan:
        return {"ok": False, "can_install": False, "message": status.get("note") or "当前主机不满足 GPU Unlock 安装条件。"}
    source = _rollback_source()
    if not source:
        return {"ok": False, "can_install": False, "message": "本机 GPU Unlock 维护脚本未通过完整性校验。"}
    if not _can_sudo_nopasswd() and not (hasattr(os, "geteuid") and os.geteuid() == 0) and not pwd and not _can_pkexec_local(False):
        return {
            "ok": False,
            "needs_sudo_password": True,
            "addon_id": "gpu_unlock",
            "message": "安装 GPU Unlock DKMS 内核模块与更新 GRUB 需要本机管理员授权。",
        }
    task = ADDON_TASKS.create("gpu_unlock", "GPU Unlock DKMS 安装")

    def _worker() -> None:
        nonlocal pwd
        try:
            ADDON_TASKS.update(task["id"], progress=15, message="正在复核显卡与 DKMS 前置条件…")
            fresh = get_gpu_unlock_status(get_hardware_snapshot(force=True), edition="linux")
            if not fresh.get("can_install") or fresh.get("plan_id") != driver_plan:
                raise ValueError("显卡或内核前置条件已变化，请刷新后重试。")
            with tempfile.TemporaryDirectory(prefix="cosmic-gpu-unlock-") as tmp:
                tmp_path = Path(tmp)
                archive = tmp_path / "gpu-unlock.tar.gz"
                local_override = os.environ.get("COSMIC_GPU_UNLOCK_ARCHIVE", "").strip()
                if local_override and os.path.isfile(local_override):
                    ADDON_TASKS.update(task["id"], progress=35, message="正在校验本地 GPU Unlock 源码包…")
                    data = Path(local_override).read_bytes()
                    if hashlib.sha256(data).hexdigest() != _GPU_UNLOCK_ARCHIVE_SHA256:
                        raise ValueError("本地 GPU Unlock 源码包 SHA-256 校验失败。")
                    archive.write_bytes(data)
                else:
                    ADDON_TASKS.update(task["id"], progress=35, message="正在下载并校验 GPU Unlock DKMS 源码…")
                    _download_via_github_mirrors(
                        _GPU_UNLOCK_ARCHIVE_URL,
                        archive,
                        expected_sha256=_GPU_UNLOCK_ARCHIVE_SHA256,
                        timeout=180,
                    )
                extract_dir = tmp_path / "src"
                extract_dir.mkdir(parents=True, exist_ok=True)
                _safe_extract_tar(archive, extract_dir)
                dkms_conf = next(extract_dir.rglob("dkms.conf"), None)
                if not dkms_conf or not dkms_conf.is_file():
                    raise ValueError("源码包中未找到 dkms.conf。")
                ADDON_TASKS.update(task["id"], progress=60, message="正在备份 GRUB 并编译安装 DKMS 内核模块…")
                rc = _run_privileged_stream(
                    ["/bin/bash", "-p", "-c", source, "gpu-unlock", "install-dkms", str(dkms_conf.parent)],
                    task["id"],
                    sudo_password=pwd,
                    is_remote=False,
                    timeout_s=600,
                )
                if rc != 0:
                    raise RuntimeError(f"DKMS 安装返回退出码 {rc}")
            ADDON_TASKS.update(
                task["id"],
                status="completed",
                progress=100,
                reboot_required=True,
                message="GPU Unlock DKMS 模块与 GRUB 启动项已配置（原 GRUB 已备份），请重启后生效。",
            )
        except Exception as exc:
            ADDON_TASKS.update(task["id"], status="failed", progress=0, message=_scrub_runtime_log(str(exc)))
        finally:
            pwd = ""

    threading.Thread(target=_worker, name="addon-gpu-unlock-install", daemon=True).start()
    return {"ok": True, "task": task, "message": task["message"]}


def _install_todesk_native(
    ed: str,
    real_os: str,
    *,
    sudo_password: str = "",
    is_remote: bool = False,
) -> dict[str, Any]:
    pwd = sudo_password or ""
    sudo_password = ""
    if ed == "windows" and real_os == "windows":
        task = ADDON_TASKS.create("todesk", "ToDesk Windows 客户端安装")

        def _td_win() -> None:
            try:
                tmp_dir = default_data_dir() / "tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                exe_path = tmp_dir / "ToDesk_Setup.exe"
                ADDON_TASKS.update(task["id"], progress=30, message="正在下载官方 ToDesk 安装包...", append_log=f"下载 {TODESK_WINDOWS_URL}")
                _download_file(TODESK_WINDOWS_URL, exe_path, reject_html=True, timeout=180)
                if exe_path.read_bytes()[:2] != b"MZ":
                    raise ValueError("下载文件不是有效的 Windows PE 安装程序")
                ADDON_TASKS.update(task["id"], progress=75, message="正在启动官方 ToDesk 安装器...", append_log="启动静默安装 /S")
                res = subprocess.run([str(exe_path), "/S"], capture_output=True, text=True, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
                exe_path.unlink(missing_ok=True)
                if res.returncode == 0 or _detect_todesk("windows")["installed"]:
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, message="ToDesk 安装完成！")
                else:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0, message=f"ToDesk 安装返回 code {res.returncode}")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e), append_log=f"异常: {e}")

        threading.Thread(target=_td_win, name="addon-todesk-win", daemon=True).start()
        return {"ok": True, "tool_id": "todesk", "task": task, "message": task["message"]}

    if ed == "macos" and real_os == "darwin":
        brew_bin = shutil.which("brew")
        task = ADDON_TASKS.create("todesk", "ToDesk macOS 客户端安装")

        def _td_mac() -> None:
            try:
                if brew_bin:
                    ADDON_TASKS.update(task["id"], progress=35, message="正在通过 Homebrew 安装 ToDesk…")
                    r = subprocess.run([brew_bin, "install", "--cask", "todesk"], capture_output=True, text=True, errors="replace", timeout=300)
                    if r.returncode == 0 and _detect_todesk("macos")["installed"]:
                        ADDON_TASKS.update(task["id"], status="completed", progress=100, message="ToDesk macOS 客户端安装完成！")
                        return
                ADDON_TASKS.update(task["id"], progress=40, message="正在下载 ToDesk macOS 安装包…")
                page_req = urllib.request.Request(TODESK_MACOS_URL, headers={"User-Agent": "CosmicFactory/4.2.0"})
                with urllib.request.urlopen(page_req, timeout=20) as resp:
                    html = resp.read(512 * 1024).decode("utf-8", errors="ignore")
                m = re.search(r"https://dl\.todesk\.com/macos/[^\s\"'<>]+\.(?:dmg|pkg)", html)
                if not m:
                    raise RuntimeError("未解析到 macOS 安装包链接，请使用官网页面下载")
                pkg_url = m.group(0)
                with tempfile.TemporaryDirectory(prefix="cosmic-todesk-") as tmp:
                    pkg_path = Path(tmp) / Path(urllib.parse.urlsplit(pkg_url).path).name
                    _download_file(pkg_url, pkg_path, reject_html=True, timeout=180)
                    if pkg_path.suffix == ".dmg":
                        mount_pt = Path(tmp) / "mnt"
                        mount_pt.mkdir()
                        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(mount_pt), str(pkg_path)], check=True, capture_output=True)
                        try:
                            app_src = next(mount_pt.glob("*.app"), None)
                            if app_src:
                                dst = Path("/Applications") / app_src.name
                                if not os.access("/Applications", os.W_OK):
                                    dst = Path.home() / "Applications" / app_src.name
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                if dst.exists():
                                    shutil.rmtree(dst)
                                shutil.copytree(app_src, dst, symlinks=True)
                            else:
                                subprocess.run(["open", str(pkg_path)], check=False)
                        finally:
                            subprocess.run(["hdiutil", "detach", str(mount_pt), "-quiet"], check=False)
                    else:
                        subprocess.run(["open", str(pkg_path)], check=False)
                if _detect_todesk("macos")["installed"]:
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, message="ToDesk macOS 客户端安装完成！")
                else:
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, message="已打开 ToDesk 安装器，请按提示完成安装。")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e), append_log=str(e))

        threading.Thread(target=_td_mac, name="addon-todesk-mac", daemon=True).start()
        return {"ok": True, "tool_id": "todesk", "task": task, "open_url": TODESK_MACOS_URL, "message": task["message"]}

    if ed == "linux" and real_os == "linux":
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        has_nopasswd = _can_sudo_nopasswd()
        if pwd and not is_root and not has_nopasswd and not _verify_sudo_password(pwd):
            pwd = ""
            return {
                "ok": False,
                "needs_sudo_password": True,
                "tool_id": "todesk",
                "open_url": TODESK_LINUX_URL,
                "message": "管理员 sudo 密码不正确，请重新输入。",
            }
        has_priv = is_root or has_nopasswd or bool(pwd)
        if not has_priv:
            return {"ok": True, "tool_id": "todesk", "open_url": TODESK_LINUX_URL, "message": "请在 ToDesk 官方页选择 Linux 安装包。"}
        task = ADDON_TASKS.create("todesk", "ToDesk Linux 客户端安装")

        def _td_linux() -> None:
            nonlocal pwd
            try:
                ADDON_TASKS.update(task["id"], progress=25, message="正在解析并下载 ToDesk Linux 官方安装包…")
                is_rpm = bool(shutil.which("rpm") and not shutil.which("dpkg"))
                ext = "rpm" if is_rpm else "deb"
                page_req = urllib.request.Request(TODESK_LINUX_URL, headers={"User-Agent": "CosmicFactory/4.2.0"})
                with urllib.request.urlopen(page_req, timeout=20) as resp:
                    html = resp.read(512 * 1024).decode("utf-8", errors="ignore")
                arch_pat = "aarch64|arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64|x86_64"
                m = re.search(rf"https://dl\.todesk\.com/linux/[^\s\"'<>]*(?:{arch_pat})[^\s\"'<>]*\.{ext}", html, re.I)
                if not m:
                    m = re.search(rf"https://dl\.todesk\.com/linux/[^\s\"'<>]+\.{ext}", html, re.I)
                if not m:
                    raise RuntimeError("ToDesk 页面未返回直链，请访问官方页下载安装包。")
                pkg_url = m.group(0)
                with tempfile.TemporaryDirectory(prefix="cosmic-todesk-") as tmp:
                    pkg_path = Path(tmp) / f"todesk.{ext}"
                    _download_file(pkg_url, pkg_path, reject_html=True, timeout=180)
                    head = pkg_path.read_bytes()[:8]
                    if ext == "deb" and not head.startswith(b"!<arch>"):
                        raise ValueError("下载内容不是有效的 .deb 安装包（可能遇到网页校验）")
                    if ext == "rpm" and not head.startswith(b"\xed\xab\xee\xdb"):
                        raise ValueError("下载内容不是有效的 .rpm 安装包")
                    ADDON_TASKS.update(task["id"], progress=65, message=f"正在安装 {pkg_path.name} …")
                    if ext == "deb":
                        rc = _run_privileged_stream(["/usr/bin/dpkg", "-i", str(pkg_path)], task["id"], sudo_password=pwd, is_remote=is_remote, timeout_s=300)
                        if rc != 0:
                            rc = _run_privileged_stream(["/usr/bin/apt-get", "-f", "install", "-y"], task["id"], sudo_password=pwd, is_remote=is_remote, timeout_s=300)
                    else:
                        installer = shutil.which("dnf") or shutil.which("yum") or "/usr/bin/rpm"
                        cmd = [installer, "install", "-y", str(pkg_path)] if "rpm" not in Path(installer).name else [installer, "-Uvh", str(pkg_path)]
                        rc = _run_privileged_stream(cmd, task["id"], sudo_password=pwd, is_remote=is_remote, timeout_s=300)
                    if rc != 0 and not _detect_todesk("linux")["installed"]:
                        raise RuntimeError(f"ToDesk 安装返回 code {rc}")
                ADDON_TASKS.update(task["id"], status="completed", progress=100, message="ToDesk Linux 安装完成并已验证！")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e), append_log=str(e))
            finally:
                pwd = ""

        threading.Thread(target=_td_linux, name="addon-todesk-linux", daemon=True).start()
        return {"ok": True, "tool_id": "todesk", "task": task, "open_url": TODESK_LINUX_URL, "message": task["message"]}

    return {"ok": True, "tool_id": "todesk", "open_url": TODESK_LINUX_URL if ed == "linux" else TODESK_MACOS_URL, "message": "已为你打开 ToDesk 官方下载页。"}


def _install_tailscale_native(
    cfg: CosmicConfig,
    ed: str,
    real_os: str,
    *,
    sudo_password: str = "",
    is_remote: bool = False,
) -> dict[str, Any]:
    pwd = sudo_password or ""
    sudo_password = ""
    if ed == "linux" and real_os == "linux":
        if not ((hasattr(os, "geteuid") and os.geteuid() == 0) or _can_sudo_nopasswd() or pwd or _can_pkexec_local(is_remote)):
            return {
                "ok": False,
                "needs_sudo_password": True,
                "tool_id": "tailscale",
                "open_url": "https://tailscale.com/download",
                "message": "安装 Tailscale 需要本机管理员授权，请输入 sudo 密码。",
            }
        task = ADDON_TASKS.create("tailscale", "Tailscale Linux 一键安装")

        def _ts_linux() -> None:
            nonlocal pwd
            try:
                ADDON_TASKS.update(task["id"], progress=30, message="正在通过官方脚本安装 Tailscale…")
                rc = _run_privileged_stream(
                    ["/bin/sh", "-c", f"curl -fsSL {TAILSCALE_LINUX_SH_URL} | sh"],
                    task["id"],
                    sudo_password=pwd,
                    is_remote=is_remote,
                    timeout_s=300,
                )
                status = get_tailscale_status(cfg)
                if rc == 0 or status.get("installed"):
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, message="Tailscale 安装完成！")
                else:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0, message=f"Tailscale 安装失败 (code {rc})")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=_scrub_runtime_log(str(e)))
            finally:
                pwd = ""

        threading.Thread(target=_ts_linux, name="addon-tailscale-linux", daemon=True).start()
        return {"ok": True, "tool_id": "tailscale", "task": task, "message": task["message"]}

    if ed == "macos" and real_os == "darwin":
        brew_bin = shutil.which("brew")
        task = ADDON_TASKS.create("tailscale", "Tailscale macOS 一键安装")

        def _ts_mac() -> None:
            try:
                if brew_bin:
                    ADDON_TASKS.update(task["id"], progress=35, message="正在通过 Homebrew 安装 Tailscale…")
                    r = subprocess.run([brew_bin, "install", "--cask", "tailscale"], capture_output=True, text=True, errors="replace", timeout=300)
                    if r.returncode == 0 or get_tailscale_status(cfg).get("installed"):
                        ADDON_TASKS.update(task["id"], status="completed", progress=100, message="Tailscale macOS 安装完成！")
                        return
                with tempfile.TemporaryDirectory(prefix="cosmic-tailscale-") as tmp:
                    pkg_path = Path(tmp) / "Tailscale.pkg"
                    ADDON_TASKS.update(task["id"], progress=40, message="正在下载 Tailscale macOS 官方 pkg…")
                    _download_file(TAILSCALE_MACOS_PKG_URL, pkg_path, reject_html=True, timeout=180)
                    subprocess.run(["open", str(pkg_path)], check=False)
                ADDON_TASKS.update(task["id"], status="completed", progress=100, message="已启动 Tailscale macOS 安装包。")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e))

        threading.Thread(target=_ts_mac, name="addon-tailscale-mac", daemon=True).start()
        return {"ok": True, "tool_id": "tailscale", "task": task, "open_url": "https://tailscale.com/download", "message": task["message"]}

    if ed == "windows" and real_os == "windows":
        task = ADDON_TASKS.create("tailscale", "Tailscale Windows 一键安装")

        def _ts_win() -> None:
            try:
                tmp_dir = default_data_dir() / "tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                msi_path = tmp_dir / "tailscale-setup.msi"
                ADDON_TASKS.update(task["id"], progress=35, message="正在下载官方 Tailscale MSI 安装包…")
                _download_file(TAILSCALE_WINDOWS_MSI_URL, msi_path, reject_html=True, timeout=180)
                ADDON_TASKS.update(task["id"], progress=75, message="正在静默安装 Tailscale…")
                r = subprocess.run(
                    ["msiexec", "/i", str(msi_path), "/qn", "/norestart"],
                    capture_output=True, text=True, errors="replace", timeout=240,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                msi_path.unlink(missing_ok=True)
                if r.returncode == 0 or get_tailscale_status(cfg).get("installed"):
                    ADDON_TASKS.update(task["id"], status="completed", progress=100, message="Tailscale Windows 安装完成！")
                else:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0, message=f"msiexec 返回 code {r.returncode}")
            except Exception as e:
                ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e))

        threading.Thread(target=_ts_win, name="addon-tailscale-win", daemon=True).start()
        return {"ok": True, "tool_id": "tailscale", "task": task, "message": task["message"]}

    return {
        "ok": True,
        "tool_id": "tailscale",
        "open_url": "https://tailscale.com/download",
        "message": "已打开 Tailscale 官方下载入口（日常外网穿透可直接用奇点工厂内置通道，无需配置 Tailscale）。",
    }


def _detect_chatgpt_desktop(ed: str) -> tuple[bool, str | None, str | None]:
    if ed == "macos":
        for cand in ("/Applications/ChatGPT.app", os.path.expanduser("~/Applications/ChatGPT.app")):
            if os.path.exists(cand):
                return True, cand, _read_macos_app_version(cand)
        return False, None, None
    if ed == "windows":
        for cand in (
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\ChatGPT\ChatGPT.exe"),
            r"C:\Program Files\ChatGPT\ChatGPT.exe",
        ):
            if cand and os.path.exists(cand):
                return True, cand, None
        if platform.system().lower() == "windows" and shutil.which("powershell"):
            try:
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "(Get-AppxPackage OpenAI.ChatGPT-Desktop).Version"],
                    capture_output=True, text=True, errors="replace", timeout=4,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                ver = (r.stdout or "").strip()
                if r.returncode == 0 and ver:
                    return True, "OpenAI.ChatGPT-Desktop", ver.splitlines()[0].strip()
            except Exception:
                pass
        return False, None, None
    # Linux: desktop/PWA or binary check
    desktop_hits = [
        Path.home() / ".local" / "share" / "applications" / "chatgpt.desktop",
        Path.home() / ".local" / "share" / "applications" / "ChatGPT.desktop",
    ]
    found = _find_cli_binary("chatgpt", "chatgpt-desktop") or next((str(p) for p in desktop_hits if p.is_file()), None)
    return bool(found), found, None


def _detect_cc_switch(ed: str) -> tuple[bool, str | None, str | None]:
    if ed == "macos":
        for cand in ("/Applications/CC Switch.app", os.path.expanduser("~/Applications/CC Switch.app")):
            if os.path.exists(cand):
                return True, cand, _read_macos_app_version(cand)
    elif ed == "windows":
        for cand in (
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\cc-switch\CC Switch.exe"),
            r"C:\Program Files\CC Switch\CC Switch.exe",
        ):
            if cand and os.path.exists(cand):
                return True, cand, None
    else:
        app_dir = Path.home() / "Applications"
        appimage = next((str(p) for p in sorted(app_dir.glob("CC*Switch*.AppImage"))), None) if app_dir.is_dir() else None
        for cand in ("/usr/bin/cc-switch", "/usr/local/bin/cc-switch", appimage):
            if cand and os.path.exists(cand):
                return True, cand, _probe_cli_version(cand)
    cli = _find_cli_binary("cc-switch", "ccswitch")
    return bool(cli), cli, _probe_cli_version(cli) if cli else None


def _detect_antigravity(ed: str) -> tuple[bool, str | None, str | None]:
    if ed == "macos":
        for cand in ("/Applications/Antigravity.app", os.path.expanduser("~/Applications/Antigravity.app")):
            if os.path.exists(cand):
                return True, cand, _read_macos_app_version(cand)
        return False, None, None
    if ed == "windows":
        for cand in (
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity\Antigravity.exe"),
            r"C:\Program Files\Antigravity\Antigravity.exe",
        ):
            if cand and os.path.exists(cand):
                return True, cand, None
        cli = shutil.which("antigravity")
        return bool(cli), cli, None
    app_dir = Path.home() / "Applications"
    appimage = next((str(p) for p in sorted(app_dir.glob("Antigravity*.AppImage"))), None) if app_dir.is_dir() else None
    for cand in ("/usr/bin/antigravity", "/usr/local/bin/antigravity", os.path.expanduser("~/.local/bin/antigravity"), appimage):
        if cand and os.path.exists(cand):
            return True, cand, _probe_cli_version(cand)
    cli = shutil.which("antigravity")
    return bool(cli), cli, _probe_cli_version(cli) if cli else None


def get_companion_tools(cfg: CosmicConfig, edition: str | None = None, hw: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Detect & expose unified 11-tool status & one-click installer matrix across Linux, macOS, and Windows."""
    ed = resolve_edition(edition)
    real_os = platform.system().lower()
    hw_info = hw if hw is not None else {}

    # 1. NVIDIA DCGM
    if ed == "linux":
        dcgm_info = diagnostics.probe_dcgm_status() if real_os == "linux" else {
            "installed": False, "binary": None, "version": None, "service_active": False, "persistence_mode_enabled": None
        }
        dcgm_installed = bool(dcgm_info.get("installed"))
        dcgm_pm = dcgm_info.get("persistence_mode_enabled")
        dcgm_active = bool(dcgm_info.get("service_active"))
        dcgm_status = (
            "已就绪 · 持久模式已开启" if (dcgm_installed and dcgm_active and dcgm_pm is True)
            else ("已安装 · 持久模式未开启" if (dcgm_installed and dcgm_pm is False)
                  else ("已安装 · 服务未启动" if (dcgm_installed and not dcgm_active)
                        else ("已安装" if dcgm_installed else "未安装（支持一键安装）")))
        )
        dcgm_entry = {
            "id": "dcgm",
            "name": "NVIDIA DCGM",
            "category": "ops_tool",
            "installed": dcgm_installed,
            "version": dcgm_info.get("version"),
            "binary": dcgm_info.get("binary"),
            "status_label": dcgm_status,
            "can_auto_install": True,
            "install_method": "apt_or_dnf",
            "download_url": "https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html",
            "platform_supported": True,
            "service_active": dcgm_active,
            "persistence_mode_enabled": dcgm_pm,
            "summary": "NVIDIA 数据中心显卡显存、核心与硬件深度诊断套件。",
            "action_label": ("一键修复" if (dcgm_installed and (not dcgm_active or dcgm_pm is False)) else ("已安装" if dcgm_installed else "一键安装")),
        }
    else:
        dcgm_entry = {
            "id": "dcgm",
            "name": "NVIDIA DCGM",
            "category": "ops_tool",
            "installed": False,
            "version": None,
            "binary": None,
            "status_label": "仅支持 Linux NVIDIA",
            "can_auto_install": False,
            "install_method": "unsupported",
            "download_url": "https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html",
            "platform_supported": False,
            "summary": "NVIDIA DCGM 仅支持 Linux 系统下的 NVIDIA 显卡深度诊断。",
            "action_label": "仅支持 Linux",
        }

    # 2. GPU Burn
    gb_probe = diagnostics.probe_gpu_burn_status(hw_info, default_runtimes_dir(), ed)
    gpu_burn_entry = {
        "id": "gpu_burn",
        "name": "GPU Burn",
        "category": "ops_tool",
        "installed": bool(gb_probe.get("installed")),
        "version": gb_probe.get("version"),
        "binary": gb_probe.get("binary"),
        "status_label": str(gb_probe.get("status_label") or "未安装"),
        "can_auto_install": ed == "linux" or (ed == "windows" and bool(gb_probe.get("platform_supported"))),
        "install_method": str(gb_probe.get("install_method") or "cuda_compile_or_prebuilt"),
        "download_url": "",
        "platform_supported": bool(gb_probe.get("platform_supported", ed == "linux")),
        "summary": "支持可配置时长与独立隔离模式的高负载显卡矩阵烤机压测工具。",
        "action_label": "已就绪" if gb_probe.get("installed") else ("一键安装 / 编译" if ed == "linux" else "查看状态"),
    }

    # 3. ToDesk
    td = _detect_todesk(ed)
    todesk_entry = {
        "id": "todesk",
        "name": "ToDesk",
        "category": "ops_tool",
        "installed": bool(td.get("installed")),
        "version": td.get("version"),
        "binary": td.get("binary"),
        "status_label": "运行中" if td.get("running") else ("已安装" if td.get("installed") else "未安装"),
        "can_auto_install": True,
        "install_method": "exe_silent" if ed == "windows" else ("brew_or_dmg" if ed == "macos" else "deb_rpm_sudo"),
        "download_url": TODESK_LINUX_URL if ed == "linux" else TODESK_MACOS_URL,
        "platform_supported": True,
        "summary": str(td.get("note") or "远程桌面控制工具，方便随时维护算力机。"),
        "action_label": "已安装" if td.get("installed") else ("一键安装" if ed in ("windows", "macos") else "官方下载 / 安装"),
    }

    # 4. Tailscale
    ts = get_tailscale_status(cfg)
    tailscale_entry = {
        "id": "tailscale",
        "name": "Tailscale",
        "category": "ops_tool",
        "installed": bool(ts.get("installed")),
        "version": ts.get("version"),
        "binary": ts.get("binary") or ts.get("ip"),
        "status_label": "已连接" if ts.get("connected") else ("已安装（未连接）" if ts.get("installed") else "未安装"),
        "can_auto_install": True,
        "install_method": "msi_silent" if ed == "windows" else ("brew_or_pkg" if ed == "macos" else "install_sh_sudo"),
        "download_url": "https://tailscale.com/download",
        "platform_supported": True,
        "summary": str(ts.get("note") or "安全点对点私有组网，多机直连调用本地大模型。"),
        "action_label": "已连接" if ts.get("connected") else ("已安装" if ts.get("installed") else "一键安装"),
    }

    # 5. Cosmic (奇点工厂) + preserved cosmic_bots (奇点智能体)
    cosmic_bin = sys.executable
    cosmic_entry = {
        "id": "cosmic",
        "name": "Cosmic 奇点工厂",
        "category": "ai_app",
        "installed": True,
        "version": __version__,
        "binary": cosmic_bin,
        "status_label": f"v{__version__} · 运行中",
        "can_auto_install": True,
        "install_method": "in_app_update",
        "download_url": "https://cosmicagi.cn/software",
        "platform_supported": True,
        "summary": "奇点工厂主客户端与本地大模型推理网关，点击可检查版本更新与下载安装包。",
        "action_label": "检查更新 / 下载",
    }

    cb_candidates = (
        ["/Applications/Cosmic Bots.app", os.path.expanduser("~/Applications/Cosmic Bots.app")]
        if ed == "macos"
        else (
            [
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Cosmic Bots\Cosmic Bots.exe"),
                r"C:\Program Files\Cosmic Bots\Cosmic Bots.exe",
            ]
            if ed == "windows"
            else ["/opt/Cosmic Bots/cosmic-bots", "/usr/bin/cosmic-bots", os.path.expanduser("~/Applications/CosmicBots.AppImage")]
        )
    )
    cb_found = next((p for p in cb_candidates if p and os.path.exists(p)), None) or shutil.which("cosmic-bots")
    cb_ver = _read_macos_app_version(cb_found) if ed == "macos" else None
    cosmic_bots_entry = {
        "id": "cosmic_bots",
        "name": "奇点智能体",
        "category": "ai_app",
        "installed": bool(cb_found),
        "version": cb_ver,
        "binary": cb_found,
        "status_label": "已安装" if cb_found else "未安装",
        "can_auto_install": False,
        "install_method": "official_download",
        "download_url": "https://cosmicagi.cn/software#cosmic-story",
        "platform_supported": True,
        "summary": "全端个人 AI 工作台，无缝直连本机奇点工厂算力节点。",
        "action_label": "已安装" if cb_found else "一键下载安装",
    }

    # 6. ChatGPT
    gpt_installed, gpt_bin, gpt_ver = _detect_chatgpt_desktop(ed)
    chatgpt_entry = {
        "id": "chatgpt",
        "name": "ChatGPT",
        "category": "ai_app",
        "installed": gpt_installed,
        "version": gpt_ver,
        "binary": gpt_bin,
        "status_label": "已安装" if gpt_installed else ("未安装（官网/网页）" if ed == "linux" else "未安装"),
        "can_auto_install": (ed == "macos" and (bool(shutil.which("brew")) or True)) or (ed == "windows" and bool(shutil.which("winget"))),
        "install_method": "brew_or_dmg" if ed == "macos" else ("winget" if ed == "windows" else "official_download"),
        "download_url": "https://chatgpt.com/download",
        "platform_supported": True,
        "summary": "OpenAI ChatGPT 桌面端（macOS / Windows 原生客户端，Linux 提供官网与网页端）。",
        "action_label": "已安装" if gpt_installed else ("一键安装" if ed in ("macos", "windows") else "官网下载"),
    }

    # 7. Codex CLI
    codex_bin = _find_cli_binary(
        "codex",
        extra_paths=(
            "~/.npm-global/bin/codex",
            "/opt/homebrew/bin/codex",
            "/usr/local/bin/codex",
            r"%APPDATA%\npm\codex.cmd",
        ),
    )
    codex_ver = _probe_cli_version(codex_bin)
    has_npm = bool(shutil.which("npm"))
    codex_entry = {
        "id": "codex",
        "name": "Codex CLI",
        "category": "ai_app",
        "installed": bool(codex_bin),
        "version": codex_ver,
        "binary": codex_bin,
        "status_label": f"已安装 v{codex_ver}" if (codex_bin and codex_ver) else ("已安装" if codex_bin else ("未安装（可 npm 一键装）" if has_npm else "缺少 Node.js/npm")),
        "can_auto_install": has_npm,
        "install_method": "npm",
        "download_url": "https://github.com/openai/codex",
        "platform_supported": True,
        "summary": "OpenAI Codex CLI 命令行编程助手，可直连本地奇点工厂兼容接口。",
        "action_label": "已安装" if codex_bin else ("一键装 Codex CLI" if has_npm else "安装 Node.js / npm"),
    }

    # 8. CC Switch
    cc_installed, cc_bin, cc_ver = _detect_cc_switch(ed)
    cc_switch_entry = {
        "id": "cc_switch",
        "name": "CC Switch",
        "category": "ai_app",
        "installed": cc_installed,
        "version": cc_ver,
        "binary": cc_bin,
        "status_label": f"已安装 v{cc_ver}" if (cc_installed and cc_ver) else ("已安装" if cc_installed else "未安装"),
        "can_auto_install": True,
        "install_method": "brew_cask" if (ed == "macos" and shutil.which("brew")) else "github_release",
        "download_url": "https://github.com/farion1231/cc-switch/releases/latest",
        "platform_supported": True,
        "summary": "一键切换 Claude Code / Codex / OpenCode / 本地奇点工厂 API 配置。",
        "action_label": "已安装" if cc_installed else "一键安装 / 下载",
    }

    # 9. Claude Code
    claude_bin = _find_cli_binary(
        "claude",
        extra_paths=(
            "~/.local/bin/claude",
            "~/.npm-global/bin/claude",
            "/opt/homebrew/bin/claude",
            "/usr/local/bin/claude",
            r"%APPDATA%\npm\claude.cmd",
            r"%USERPROFILE%\.local\bin\claude.exe",
        ),
    )
    claude_ver = _probe_cli_version(claude_bin)
    claude_entry = {
        "id": "claude_code",
        "name": "Claude Code",
        "category": "ai_app",
        "installed": bool(claude_bin),
        "version": claude_ver,
        "binary": claude_bin,
        "status_label": f"已安装 v{claude_ver}" if (claude_bin and claude_ver) else ("已安装" if claude_bin else "未安装"),
        "can_auto_install": has_npm or bool(shutil.which("curl")) or (ed == "windows" and bool(shutil.which("powershell"))),
        "install_method": "npm" if has_npm else ("official_script" if ed != "windows" else "official_ps1"),
        "download_url": "https://claude.ai/download",
        "platform_supported": True,
        "summary": "Anthropic Claude Code 终端智能编程助手，支持对接本地 Anthropic 兼容端点。",
        "action_label": "已安装" if claude_bin else "一键安装 Claude Code",
    }

    # 10. Antigravity
    ag_installed, ag_bin, ag_ver = _detect_antigravity(ed)
    antigravity_entry = {
        "id": "antigravity",
        "name": "Antigravity",
        "category": "ai_app",
        "installed": ag_installed,
        "version": ag_ver,
        "binary": ag_bin,
        "status_label": f"已安装 v{ag_ver}" if (ag_installed and ag_ver) else ("已安装" if ag_installed else "未安装"),
        "can_auto_install": (ed == "macos" and bool(shutil.which("brew"))) or True,
        "install_method": "brew_cask" if (ed == "macos" and shutil.which("brew")) else "official_package",
        "download_url": "https://antigravity.google/download",
        "platform_supported": True,
        "summary": "Antigravity AI 开发工作台，支持接入本地算力服务。",
        "action_label": "已安装" if ag_installed else "一键安装 / 下载",
    }

    # 11. Open Codex (open-codex / opencode)
    oc_bin = _find_cli_binary(
        "open-codex",
        "opencode",
        extra_paths=(
            "~/.local/bin/open-codex",
            "~/.local/bin/opencode",
            "~/.npm-global/bin/opencode",
            "/opt/homebrew/bin/opencode",
            "/usr/local/bin/opencode",
            r"%APPDATA%\npm\opencode.cmd",
        ),
    )
    oc_ver = _probe_cli_version(oc_bin)
    has_brew = ed in ("macos", "linux") and bool(shutil.which("brew"))
    open_codex_entry = {
        "id": "open_codex",
        "name": "Open Codex",
        "category": "ai_app",
        "installed": bool(oc_bin),
        "version": oc_ver,
        "binary": oc_bin,
        "status_label": f"已安装 v{oc_ver}" if (oc_bin and oc_ver) else ("已安装" if oc_bin else ("未安装" if (has_npm or has_brew) else "缺少 Node.js/npm")),
        "can_auto_install": has_npm or has_brew,
        "install_method": "npm" if has_npm else ("brew" if has_brew else "npm"),
        "download_url": "https://opencode.ai",
        "platform_supported": True,
        "summary": "开源终端 AI 编程代理（Open Codex / OpenCode），原生适配本地 OpenAI 兼容端点。",
        "action_label": "已安装" if oc_bin else "一键安装 Open Codex",
    }

    # Legacy compatibility alias preserved for older API callers/tests
    legacy_gpt_codex_installed = bool(gpt_installed or codex_bin)
    legacy_gpt_codex_entry = {
        "id": "chatgpt_codex",
        "name": "ChatGPT / Codex CLI",
        "category": "ai_app",
        "legacy_alias": True,
        "installed": legacy_gpt_codex_installed,
        "version": codex_ver or gpt_ver,
        "binary": gpt_bin or codex_bin,
        "status_label": "已安装" if legacy_gpt_codex_installed else "未安装",
        "can_auto_install": has_npm,
        "install_method": "npm",
        "download_url": "https://chatgpt.com/download",
        "platform_supported": True,
        "summary": "ChatGPT 桌面端与 OpenAI Codex CLI 编程助手，支持一键接入本地 API。",
        "action_label": "已安装" if legacy_gpt_codex_installed else ("一键装 Codex CLI" if has_npm else "官方下载"),
    }

    return [
        dcgm_entry,
        gpu_burn_entry,
        todesk_entry,
        tailscale_entry,
        cosmic_entry,
        cosmic_bots_entry,
        chatgpt_entry,
        codex_entry,
        cc_switch_entry,
        claude_entry,
        antigravity_entry,
        open_codex_entry,
        legacy_gpt_codex_entry,
    ]


def _run_npm_global_install(
    tool_id: str,
    title: str,
    package_name: str,
    verify_cmds: tuple[str, ...],
    *,
    download_url: str = "",
) -> dict[str, Any]:
    npm_bin = shutil.which("npm")
    if not npm_bin:
        return {
            "ok": False,
            "tool_id": tool_id,
            "missing_prerequisite": "node_npm",
            "open_url": "https://nodejs.org/",
            "message": f"安装 {title} 需要 Node.js 与 npm（当前未检测到 npm），请先安装 Node.js 18+ 后重试。",
        }
    task = ADDON_TASKS.create(tool_id, f"安装 {title}")
    task_id = task["id"]

    def _worker() -> None:
        try:
            ADDON_TASKS.update(task_id, progress=25, message=f"正在通过 npm 安装 {package_name} …")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            r = subprocess.run(
                [npm_bin, "install", "-g", package_name],
                capture_output=True, text=True, errors="replace", timeout=240, creationflags=flags,
            )
            if r.returncode != 0:
                ADDON_TASKS.update(task_id, progress=55, message=f"官方源安装未成功，正在切换国内镜像 {NPM_MIRROR} 重试…")
                r = subprocess.run(
                    [npm_bin, "install", "-g", package_name, f"--registry={NPM_MIRROR}"],
                    capture_output=True, text=True, errors="replace", timeout=240, creationflags=flags,
                )
            if r.returncode != 0:
                raise RuntimeError((r.stderr or r.stdout or "npm install 失败")[-240:])
            found = _find_cli_binary(*verify_cmds)
            ver = _probe_cli_version(found) if found else None
            ver_txt = f" (v{ver})" if ver else ""
            ADDON_TASKS.update(task_id, status="completed", progress=100, message=f"{title}{ver_txt} 安装完成！", append_log=f"{package_name} installed{ver_txt}")
        except Exception as e:
            ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"安装失败: {e}", append_log=str(e))

    threading.Thread(target=_worker, name=f"companion-{tool_id}", daemon=True).start()
    out: dict[str, Any] = {"ok": True, "tool_id": tool_id, "task": task, "message": f"已启动 {title} 一键安装。"}
    if download_url:
        out["open_url"] = download_url
    return out


def _sanitize_asset_filename(name: str) -> str:
    raw = str(name or "").strip()
    if not raw or "/" in raw or "\\" in raw:
        raise ValueError("非法安装包文件名")
    safe_name = Path(raw).name
    if not safe_name or safe_name in (".", "..") or safe_name != raw:
        raise ValueError("非法安装包文件名")
    return safe_name


def _fetch_github_release_asset(repo: str, ed: str) -> tuple[str, str] | None:
    """Query GitHub releases/latest (direct then mirror) and select OS-matching installer asset."""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    release_data = None
    for prefix in GITHUB_MIRRORS:
        target = f"{prefix}{api_url}" if prefix else api_url
        try:
            req = urllib.request.Request(target, headers={"User-Agent": "CosmicFactory/4.2.0", "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                release_data = json.loads(resp.read(1024 * 1024).decode("utf-8", errors="replace"))
            if isinstance(release_data, dict) and release_data.get("assets"):
                break
        except Exception:
            continue
    if not isinstance(release_data, dict):
        return None
    assets = release_data.get("assets") or []
    patterns = (
        (r"\.dmg$", r"\.zip$") if ed == "macos"
        else (r"\.exe$", r"\.msi$") if ed == "windows"
        else (r"\.deb$", r"\.appimage$")
    )
    for pat in patterns:
        for asset in assets:
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme != "https" or not parsed.netloc:
                continue
            try:
                safe_name = _sanitize_asset_filename(name)
            except ValueError:
                continue
            if re.search(pat, safe_name, re.I):
                return safe_name, url
    return None


def install_companion_tool(tool_id: str, cfg: CosmicConfig, edition: str | None = None, sudo_password: str = "", is_remote: bool = False) -> dict[str, Any]:
    """Install or launch download for any of the 11 companion tools & legacy aliases."""
    ed = resolve_edition(edition)
    real_os = platform.system().lower()
    tid = (tool_id or "").strip().lower()
    pwd = sudo_password or ""
    sudo_password = ""

    if tid in ("todesk", "todesk_addon"):
        return _install_todesk_native(ed, real_os, sudo_password=pwd, is_remote=is_remote)

    if tid in ("tailscale", "tailscale_addon"):
        return _install_tailscale_native(cfg, ed, real_os, sudo_password=pwd, is_remote=is_remote)

    if tid == "dcgm":
        if ed != "linux" or real_os != "linux":
            return {"ok": False, "tool_id": tid, "message": "NVIDIA DCGM 仅支持 Linux 系统。"}
        if diagnostics.probe_dcgm_status().get("installed"):
            return install_addon("dcgm_repair", cfg, edition="linux", sudo_password=pwd, is_remote=is_remote)
        hw_now = get_hardware_snapshot(force=True)
        cuda_now = detect_cuda_environment(cfg=cfg, hw=hw_now, edition="linux")
        row = next((r for r in _gpu_tools(hw_now, cuda_now) if r["id"] == "dcgm"), None)
        if not row or not row.get("plan_id"):
            return {"ok": False, "tool_id": tid, "message": (row or {}).get("summary") or "当前主机暂不满足 DCGM 一键安装条件。"}
        return install_addon("dcgm", cfg, edition="linux", sudo_password=pwd, is_remote=is_remote, driver_plan=row["plan_id"])

    if tid == "gpu_burn":
        if ed != "linux":
            probe = diagnostics.probe_gpu_burn_status({}, default_runtimes_dir(), ed)
            return {
                "ok": bool(probe.get("platform_supported")),
                "tool_id": tid,
                "installed": bool(probe.get("installed")),
                "message": probe.get("status_label") or "当前平台不支持 GPU Burn。",
            }
        if real_os != "linux":
            return {"ok": False, "tool_id": tid, "message": "请在 Linux 本机安装 GPU Burn。"}
        hw_now = get_hardware_snapshot(force=True)
        cuda_now = detect_cuda_environment(cfg=cfg, hw=hw_now, edition="linux")
        row = next((r for r in _gpu_tools(hw_now, cuda_now) if r["id"] == "gpu_burn"), None)
        plan = (row or {}).get("plan_id") or (row or {}).get("check_plan_id") or ""
        if not plan:
            return {"ok": False, "tool_id": tid, "message": (row or {}).get("summary") or "当前主机暂不满足 GPU Burn 编译/安装条件。"}
        return install_addon("gpu_burn", cfg, edition="linux", sudo_password=pwd, is_remote=is_remote, driver_plan=plan)

    tools = {t["id"]: t for t in get_companion_tools(cfg, ed)}
    item = tools.get(tid)
    if not item:
        raise ValueError(f"未知工具: {tool_id}")

    if tid == "cosmic":
        latest_version = None
        update_available = False
        download_url = item["download_url"]
        for origin in cfg.relay_origins():
            try:
                req = urllib.request.Request(f"{origin}/downloads/updates/cosmicvllm.json", headers={"User-Agent": "CosmicFactory/4.2.0"})
                with urllib.request.urlopen(req, timeout=4) as resp:
                    manifest = json.loads(resp.read(128 * 1024).decode("utf-8", errors="replace"))
                latest_version = str(manifest.get("version") or "").strip() or None
                if latest_version and latest_version != __version__:
                    update_available = True
                dl = str(manifest.get(ed) or manifest.get("download_url") or "").strip()
                if dl:
                    download_url = dl
                break
            except Exception:
                continue
        return {
            "ok": True,
            "tool_id": tid,
            "current_version": __version__,
            "latest_version": latest_version or __version__,
            "update_available": update_available,
            "open_url": download_url,
            "message": (
                f"发现奇点工厂新版本 v{latest_version}（当前 v{__version__}），已准备下载链接。"
                if update_available
                else f"奇点工厂当前已是最新版本 v{__version__}。"
            ),
        }

    if tid == "codex":
        return _run_npm_global_install("codex", "Codex CLI", "@openai/codex", ("codex",), download_url=item["download_url"])

    if tid == "chatgpt_codex":
        if shutil.which("npm"):
            res = _run_npm_global_install("chatgpt_codex", "OpenAI Codex CLI", "@openai/codex", ("codex",), download_url=item["download_url"])
            res["message"] = "已启动 Codex CLI 一键安装，同时提供 ChatGPT 桌面端官网链接。"
            return res
        return {"ok": True, "tool_id": tid, "open_url": item["download_url"], "message": f"已为你打开 {item['name']} 官方最新下载页面。"}

    if tid == "claude_code":
        if shutil.which("npm"):
            return _run_npm_global_install("claude_code", "Claude Code", "@anthropic-ai/claude-code", ("claude",), download_url=item["download_url"])
        if ed != "windows" and real_os in ("linux", "darwin") and shutil.which("curl"):
            task = ADDON_TASKS.create("claude_code", "安装 Claude Code")
            task_id = task["id"]

            def _cc_sh() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=30, message="正在通过官方脚本安装 Claude Code…")
                    r = subprocess.run(["/bin/bash", "-c", "curl -fsSL https://claude.ai/install.sh | bash"], capture_output=True, text=True, errors="replace", timeout=240)
                    if r.returncode != 0:
                        raise RuntimeError((r.stderr or r.stdout or "安装失败")[-220:])
                    found = _find_cli_binary("claude", extra_paths=("~/.local/bin/claude",))
                    ver = _probe_cli_version(found)
                    ADDON_TASKS.update(task_id, status="completed", progress=100, message=f"Claude Code{f' (v{ver})' if ver else ''} 安装完成！")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"安装失败: {e}")

            threading.Thread(target=_cc_sh, name="companion-claude-sh", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 Claude Code 官方安装脚本。"}
        if ed == "windows" and real_os == "windows" and shutil.which("powershell"):
            task = ADDON_TASKS.create("claude_code", "安装 Claude Code")
            task_id = task["id"]

            def _cc_ps1() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=30, message="正在通过 PowerShell 安装 Claude Code…")
                    r = subprocess.run(
                        ["powershell", "-NoProfile", "-Command", "irm https://claude.ai/install.ps1 | iex"],
                        capture_output=True, text=True, errors="replace", timeout=240, creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    if r.returncode != 0:
                        raise RuntimeError((r.stderr or r.stdout or "安装失败")[-220:])
                    ADDON_TASKS.update(task_id, status="completed", progress=100, message="Claude Code 安装完成！")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"安装失败: {e}")

            threading.Thread(target=_cc_ps1, name="companion-claude-ps1", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 Claude Code PowerShell 安装。"}
        return {"ok": False, "tool_id": tid, "missing_prerequisite": "node_npm", "open_url": "https://nodejs.org/", "message": "未检测到 npm 或 curl，请先安装 Node.js 18+ 后一键安装 Claude Code。"}

    if tid == "open_codex":
        if shutil.which("npm"):
            return _run_npm_global_install("open_codex", "Open Codex", "opencode-ai", ("open-codex", "opencode"), download_url=item["download_url"])
        if ed in ("macos", "linux") and real_os in ("darwin", "linux") and shutil.which("brew"):
            brew_bin = shutil.which("brew") or "brew"
            task = ADDON_TASKS.create("open_codex", "安装 Open Codex")
            task_id = task["id"]

            def _oc_brew() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=35, message="正在通过 Homebrew 安装 Open Codex…")
                    r = subprocess.run([brew_bin, "install", "opencode"], capture_output=True, text=True, errors="replace", timeout=240)
                    if r.returncode != 0:
                        raise RuntimeError((r.stderr or r.stdout or "brew install 失败")[-220:])
                    found = _find_cli_binary("open-codex", "opencode")
                    ver = _probe_cli_version(found)
                    ADDON_TASKS.update(task_id, status="completed", progress=100, message=f"Open Codex{f' (v{ver})' if ver else ''} 安装完成！")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"安装失败: {e}")

            threading.Thread(target=_oc_brew, name="companion-open-codex-brew", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已通过 Homebrew 启动 Open Codex 安装。"}
        return {"ok": False, "tool_id": tid, "missing_prerequisite": "node_npm", "open_url": "https://nodejs.org/", "message": "安装 Open Codex 需要 Node.js / npm（或 Homebrew），请先安装后重试。"}

    if tid == "cc_switch":
        if ed == "macos" and real_os == "darwin" and shutil.which("brew"):
            task = ADDON_TASKS.create("cc_switch", "安装 CC Switch")
            task_id = task["id"]

            def _brew_worker() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=30, message="正在尝试安装 CC Switch …")
                    r = subprocess.run(
                        [shutil.which("brew") or "brew", "install", "--cask", "cc-switch"],
                        capture_output=True, text=True, errors="replace", timeout=240,
                    )
                    if r.returncode != 0:
                        raise RuntimeError((r.stderr or r.stdout or "请使用官方 Release 安装包")[-220:])
                    ADDON_TASKS.update(task_id, status="completed", progress=100, message="CC Switch 安装完成！", append_log="cc-switch installed")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"自动安装未命中，已提供官方下载页: {e}", append_log=str(e))

            threading.Thread(target=_brew_worker, daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已尝试安装 CC Switch，如未安装完成可直接通过打开的官方发布页下载。"}

        task = ADDON_TASKS.create("cc_switch", "下载并安装 CC Switch")
        task_id = task["id"]

        def _gh_worker() -> None:
            nonlocal pwd
            try:
                ADDON_TASKS.update(task_id, progress=20, message="正在检索 CC Switch 最新官方 Release（支持镜像加速）…")
                picked = _fetch_github_release_asset("farion1231/cc-switch", ed)
                if not picked:
                    raise RuntimeError("未找到匹配当前系统的安装包，请通过官方发布页手动下载。")
                asset_name, raw_url = picked
                parsed_url = urllib.parse.urlparse(raw_url)
                if parsed_url.scheme != "https" or not parsed_url.netloc:
                    raise ValueError("仅允许 HTTPS 下载地址")
                safe_name = _sanitize_asset_filename(asset_name)
                dl_dir = default_data_dir() / "tmp" / "installers"
                dl_dir.mkdir(parents=True, exist_ok=True)
                dest = (dl_dir / safe_name).resolve()
                if dest.parent != dl_dir.resolve():
                    raise ValueError("安装包目标路径非法")
                ADDON_TASKS.update(task_id, progress=45, message=f"正在下载 {safe_name} …")
                _download_via_github_mirrors(raw_url, dest, timeout=240)
                if ed == "linux" and real_os == "linux":
                    if dest.suffix.lower() == ".deb" and ((hasattr(os, "geteuid") and os.geteuid() == 0) or _can_sudo_nopasswd() or pwd):
                        _run_privileged_stream(["/usr/bin/dpkg", "-i", str(dest)], task_id, sudo_password=pwd, is_remote=is_remote, timeout_s=180)
                    elif dest.name.lower().endswith(".appimage"):
                        app_dst = Path.home() / "Applications" / safe_name
                        app_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(dest), str(app_dst))
                        app_dst.chmod(0o755)
                elif ed == "windows" and real_os == "windows":
                    if dest.suffix.lower() == ".exe":
                        if dest.read_bytes()[:2] != b"MZ":
                            raise ValueError("下载文件不是有效的 Windows PE 安装程序")
                        subprocess.Popen([str(dest), "/S"], creationflags=subprocess.CREATE_NO_WINDOW)
                    elif dest.suffix.lower() == ".msi":
                        r = subprocess.run(
                            ["msiexec", "/i", str(dest), "/qn", "/norestart"],
                            capture_output=True, text=True, errors="replace", timeout=240,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                        if r.returncode != 0:
                            raise RuntimeError(f"msiexec 安装返回 code {r.returncode}")
                elif ed == "macos" and real_os == "darwin":
                    subprocess.run(["open", str(dest)], check=False)
                ADDON_TASKS.update(task_id, status="completed", progress=100, message=f"CC Switch 安装包已就绪：{safe_name}")
            except Exception as e:
                ADDON_TASKS.update(task_id, status="failed", progress=0, message=str(e))
            finally:
                pwd = ""

        threading.Thread(target=_gh_worker, name="companion-cc-switch", daemon=True).start()
        return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 CC Switch 镜像加速下载与安装。"}

    if tid == "chatgpt":
        if ed == "macos" and real_os == "darwin":
            task = ADDON_TASKS.create("chatgpt", "安装 ChatGPT macOS")
            task_id = task["id"]

            def _gpt_mac() -> None:
                try:
                    brew_bin = shutil.which("brew")
                    if brew_bin:
                        ADDON_TASKS.update(task_id, progress=35, message="正在通过 Homebrew 安装 ChatGPT…")
                        r = subprocess.run([brew_bin, "install", "--cask", "chatgpt"], capture_output=True, text=True, errors="replace", timeout=300)
                        if r.returncode == 0 and _detect_chatgpt_desktop("macos")[0]:
                            ADDON_TASKS.update(task_id, status="completed", progress=100, message="ChatGPT macOS 安装完成！")
                            return
                    with tempfile.TemporaryDirectory(prefix="cosmic-chatgpt-") as tmp:
                        dmg_path = Path(tmp) / "ChatGPT.dmg"
                        ADDON_TASKS.update(task_id, progress=40, message="正在下载 ChatGPT.dmg …")
                        _download_file("https://persistent.oaistatic.com/sidekick/public/ChatGPT.dmg", dmg_path, reject_html=True, timeout=240)
                        mnt = Path(tmp) / "mnt"
                        mnt.mkdir()
                        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(mnt), str(dmg_path)], check=True, capture_output=True)
                        try:
                            app_src = next(mnt.glob("*.app"), None)
                            if app_src:
                                dst = Path("/Applications") / app_src.name
                                if not os.access("/Applications", os.W_OK):
                                    dst = Path.home() / "Applications" / app_src.name
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                if dst.exists():
                                    shutil.rmtree(dst)
                                shutil.copytree(app_src, dst, symlinks=True)
                        finally:
                            subprocess.run(["hdiutil", "detach", str(mnt), "-quiet"], check=False)
                    ok_now = _detect_chatgpt_desktop("macos")[0]
                    ADDON_TASKS.update(task_id, status="completed" if ok_now else "failed", progress=100 if ok_now else 0, message="ChatGPT 安装完成！" if ok_now else "未检测到 ChatGPT.app")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=str(e))

            threading.Thread(target=_gpt_mac, name="companion-chatgpt-mac", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 ChatGPT macOS 一键安装。"}
        if ed == "windows" and real_os == "windows" and shutil.which("winget"):
            task = ADDON_TASKS.create("chatgpt", "安装 ChatGPT Windows")
            task_id = task["id"]

            def _gpt_win() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=35, message="正在通过 winget 安装 OpenAI.ChatGPT-Desktop…")
                    r = subprocess.run(
                        ["winget", "install", "--id", "OpenAI.ChatGPT-Desktop", "-e", "--accept-source-agreements", "--accept-package-agreements"],
                        capture_output=True, text=True, errors="replace", timeout=300, creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    if r.returncode != 0 and not _detect_chatgpt_desktop("windows")[0]:
                        raise RuntimeError((r.stderr or r.stdout or "winget 安装失败")[-220:])
                    ADDON_TASKS.update(task_id, status="completed", progress=100, message="ChatGPT Windows 客户端安装完成！")
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=str(e))

            threading.Thread(target=_gpt_win, name="companion-chatgpt-win", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 ChatGPT Windows 一键安装。"}
        return {"ok": True, "tool_id": tid, "open_url": item["download_url"], "message": "已为你打开 ChatGPT 官方下载页。"}

    if tid == "antigravity":
        if ed == "macos" and real_os == "darwin" and shutil.which("brew"):
            task = ADDON_TASKS.create("antigravity", "安装 Antigravity")
            task_id = task["id"]

            def _ag_mac() -> None:
                try:
                    ADDON_TASKS.update(task_id, progress=35, message="正在通过 Homebrew 安装 Antigravity…")
                    r = subprocess.run([shutil.which("brew") or "brew", "install", "--cask", "antigravity"], capture_output=True, text=True, errors="replace", timeout=300)
                    ok_now, _, ver = _detect_antigravity("macos")
                    if r.returncode == 0 or ok_now:
                        ADDON_TASKS.update(task_id, status="completed", progress=100, message=f"Antigravity{f' (v{ver})' if ver else ''} 安装完成！")
                    else:
                        raise RuntimeError((r.stderr or r.stdout or "请使用官方下载页安装")[-220:])
                except Exception as e:
                    ADDON_TASKS.update(task_id, status="failed", progress=0, message=str(e))

            threading.Thread(target=_ag_mac, name="companion-antigravity-mac", daemon=True).start()
            return {"ok": True, "tool_id": tid, "task": task, "open_url": item["download_url"], "message": "已启动 Antigravity 一键安装。"}
        return {"ok": True, "tool_id": tid, "open_url": item["download_url"], "message": "已为你打开 Antigravity 官方下载页，安装后可自动检测就绪状态。"}

    return {
        "ok": True,
        "tool_id": tid,
        "open_url": item["download_url"],
        "message": f"已为你打开 {item['name']} 官方最新下载页面。",
    }


def get_all_plugins(cfg: CosmicConfig, hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    vllm_py = bins.get("vllm_python")
    core_ready = _default_core_ready(bins, ed)
    tq_installed = bool(has_multi_turboquant(vllm_py) or core_ready)
    doctor = get_doctor_report(cfg, hw, edition=ed)
    gu = get_gpu_unlock_status(hw, edition=ed)
    vr = get_volta_revive_status(hw, cfg=cfg, edition=ed)
    td = _detect_todesk(ed)
    addons = get_addons(cfg, hw, edition=ed, hardware_components=(gu, vr))
    cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed)
    v100_compat = check_v100_driver_compatibility(hw, edition=ed)
    hyper_probe = probe_cosmic_hyper_status(cfg, hw, force=False)
    drv_ok = driver_ready(hw, ed)
    drv_installed = bool(hw.get("driver_installed") or hw.get("driver_version"))

    # Independent NVIDIA Driver status object (decoupled from CUDA Toolkit!)
    nvidia_driver_status = {
        "id": "nvidia_driver",
        "applicable": ed != "macos" and not bool(hw.get("is_apple_silicon")),
        "installed": drv_installed,
        "ready": drv_ok,
        "driver_version": hw.get("driver_version"),
        "driver_mode": hw.get("driver_mode") or hw.get("nvidia_kernel_flavor"),
        "gpu_count": int(hw.get("gpu_count") or len(hw.get("bare_gpus") or hw.get("gpus") or [])),
        "compute_gpu_count": int(hw.get("compute_gpu_count") or len(hw.get("gpus") or [])),
        "v100_compat": v100_compat,
        "status": "ok" if drv_ok else ("warn" if drv_installed or hw.get("bare_gpus") else "idle"),
        "status_label": (
            f"Driver {hw.get('driver_version')} · 已就绪"
            if drv_ok
            else (
                f"Driver {hw.get('driver_version')} · 需核对兼容"
                if drv_installed
                else ("未安装驱动" if hw.get("bare_gpus") else "无 NVIDIA GPU")
            )
        ),
        "download_url": "https://www.nvidia.cn/drivers/unix/" if ed == "linux" else "https://www.nvidia.cn/drivers/lookup/",
    }

    # Count ONLY genuinely missing essential items (NEVER falsely flag already-installed NVIDIA driver or optional ToDesk!)
    pending_items: list[dict[str, str]] = []
    if ed == "macos":
        if not core_ready:
            pending_items.append({
                "id": "cosmic_turbo",
                "name": "推理核心",
                "reason": "一键部署极速档推理核心",
            })
    else:
        if not core_ready:
            pending_items.append({
                "id": "cosmic_turbo",
                "name": "极速模式",
                "reason": "优先安装极速模式，也可选择中档或极致模式。",
            })
        has_nvidia_hw = bool(hw.get("bare_gpus") or hw.get("gpus"))
        # Only flag driver missing when NVIDIA GPU exists AND driver is genuinely NOT installed or card unavailable
        if has_nvidia_hw and (not drv_installed or bool(hw.get("unavailable_gpus")) or (v100_compat.get("has_volta") and not v100_compat.get("compatible"))):
            pending_items.append({
                "id": "nvidia_driver",
                "name": "NVIDIA 显卡驱动",
                "reason": v100_compat.get("warning") or "检测到 NVIDIA 显卡但驱动未就绪",
            })

    return {
        "edition": ed,
        "doctor": doctor,
        "nvidia_driver": nvidia_driver_status,
        "cuda_toolkit": cuda_env,
        "v100_optimizer": {
            "has_volta": v100_compat["has_volta"],
            "compatible": v100_compat["compatible"],
            "status": v100_compat["status"],
            "recommended_series": v100_compat["recommended_series"],
            "warning": v100_compat["warning"],
            "enforce_eager": bool(getattr(cfg, "v100_enforce_eager", True)),
            "optimizations": v100_compat["optimizations"],
        },
        "cosmic_hyper_probe": hyper_probe,
        "tailscale": get_tailscale_status(cfg),
        "gpu_unlock": gu,
        "volta_revive": vr,
        "todesk": td,
        "addons": addons,
        "companion_tools": get_companion_tools(cfg, edition=ed, hw=hw),
        "pending_required_count": len(pending_items),
        "pending_required_items": pending_items,
        "tasks": ADDON_TASKS.list_recent(),
        "turboquant": {
            "id": "turboquant",
            "name": "Cosmic 显存压缩",
            "installed": tq_installed,
            "enabled": cfg.turboquant_enabled,
            "active_preset": cfg.turboquant_preset,
            "calc_default": calc_turboquant_vram(64, 8, 128, cfg.context_length),
            "note": "内置多档智能显存压缩，轻松胜任超长上下文与多路并发。",
        },
        "speculative": {
            "id": "speculative",
            "name": "Cosmic 极速出字加速",
            "enabled": cfg.speculative_enabled,
            "method": cfg.speculative_method,
            "note": "全自动无损提速，不降低输出质量即可显著加快出字速度。",
        },
    }
