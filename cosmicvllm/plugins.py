from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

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
from .runtimes import dedicated_ready, _restore_linux_sonames, _scrub_runtime_log, clear_runtime_caches, probe_cosmic_hyper_status

TODESK_LINUX_URL = "https://www.todesk.com/linux.html?product=remote&type=individual"
TODESK_WINDOWS_URL = "https://dl.todesk.com/windows/ToDesk_Setup.exe"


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


def _detect_todesk(edition: str) -> dict[str, Any]:
    ed = resolve_edition(edition)
    if ed == "macos":
        candidates = [
            "/Applications/ToDesk.app",
            os.path.expanduser("~/Applications/ToDesk.app"),
        ]
        found = next((p for p in candidates if os.path.exists(p)), None)
        return {
            "installed": bool(found),
            "running": False,
            "binary": found,
            "note": "ToDesk macOS 远程控制端已安装，可随时远程维护 Mac 节点。" if found else "可选安装 ToDesk macOS 客户端，方便随时远控本机桌面。",
        }
    if ed == "windows":
        candidates = [
            r"C:\Program Files\ToDesk\ToDesk.exe",
            r"C:\Program Files (x86)\ToDesk\ToDesk.exe",
        ]
        found = next((p for p in candidates if os.path.isfile(p)), None)
        return {
            "installed": bool(found),
            "running": False,
            "binary": found,
            "note": "ToDesk Windows 远程控制端已安装，可随时远程桌面维护。" if found else "点击一键下载并安装官方 ToDesk 客户端，方便随时远控本机。",
        }
    bins = ["/opt/todesk/bin/ToDesk_Service", "/opt/todesk/bin/ToDesk", "/usr/local/bin/todesk"]
    found = next((p for p in bins if os.path.isfile(p)), None) or shutil.which("todesk")
    running = False
    if found:
        try:
            r = subprocess.run(["systemctl", "is-active", "todeskd.service"], capture_output=True, text=True, timeout=3)
            running = r.stdout.strip() == "active"
        except Exception:
            running = False
    return {
        "installed": bool(found),
        "running": running,
        "binary": found,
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
    ts_bin = cfg.resolved_binaries().get("tailscale")
    port = cfg.gateway_port
    if not ts_bin:
        return {
            "id": "tailscale",
            "name": "Tailscale 私有组网（可选）",
            "installed": False,
            "connected": False,
            "ip": None,
            "hostname": None,
            "peer_count": 0,
            "openai_url": None,
            "anthropic_url": None,
            "install_url": "https://tailscale.com/download",
            "note": "未安装 Tailscale（已提供免登录内置内网穿透，Tailscale 仅作为进阶私有组网选项）。",
        }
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
        "name": "Volta Forever",
        "platform": "Linux" if is_linux else platform.system(),
        "platform_supported": is_linux,
        "hardware_supported": has_volta,
        "required": False,
        "can_install": bool(plan_id),
        "plan_id": plan_id,
        "recommendation": "recommended" if plan_id else "",
        "can_rollback": False,
        "action_label": "已安装" if installed else "安装 Volta Forever" if plan_id else "查看要求",
        "installed": installed,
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
    # This kernel module is host-wide. Never suggest changing the boot configuration
    # on a host with unassigned, incompatible or incompletely identified boards.
    eligible = (is_linux and real_os == "Linux" and not installed and not open_blocked
                and bool(supported_gpus) and len(supported_gpus) == len(gpus)
                and hw.get("gpu_inventory_complete") and driver_ready(hw, ed))
    tier = ""
    if eligible:
        tier = ("recommended" if all(GPU_UNLOCK_SUPPORTED_IDS[g["device_hex"].upper()][2] == "Stable"
                                      for g in supported_gpus) else "experimental")
    primary = supported_gpus[0] if supported_gpus else (gpus[0] if gpus else None)

    return {
        "id": "gpu_unlock",
        "name": "GPU Unlock",
        "installed": installed,
        "required": False,
        "can_install": False,
        "can_rollback": can_rollback,
        "recommendation": tier,
        "action_label": "本机回滚" if can_rollback else "已安装" if installed else "查看安装指南" if tier else "查看要求",
        "repo": "",
        "platform": "Linux" if is_linux else real_os,
        "platform_supported": is_linux,
        "hardware_supported": bool(supported_gpus) and not open_blocked,
        "active": is_active,
        "installed_pending_reboot": pending_reboot,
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
            "检测到本地 GPU Unlock 文件，模块未加载。" if installed else
            "可改善部分张量运算。需要修改内核和启动项，安装前请阅读风险与回滚说明。" if tier == "recommended" else
            "实验性支持，需修改内核和启动项。建议先在测试机验证。" if tier else
            "V100 不支持 GPU Unlock，请使用 Volta Forever。" if hw.get("has_volta_gpu") or any(_is_v100(g) for g in gpus) else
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
            {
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
            },
            {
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
            },
            {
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
            },
            {
                "id": "todesk_addon",
                "name": "ToDesk 远程控制客户端（可选）",
                "category": "远程桌面协作",
                "installed": td["installed"],
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": td["note"],
                "action_label": "已安装" if td["installed"] else "打开 ToDesk macOS 下载",
                "command": "",
                "download_url": "https://www.todesk.com/download.html",
            },
            {
                "id": "tailscale_addon",
                "name": "Tailscale 私有组网客户端（可选）",
                "category": "进阶网络扩展",
                "installed": bool(ts.get("installed")),
                "available_on_edition": True,
                "linux_only": False,
                "requires_sudo": False,
                "summary": "奇点工厂已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
                "action_label": "已安装" if ts.get("installed") else "打开 Tailscale 安装",
                "command": "",
                "download_url": "https://tailscale.com/download",
            },
        ]

    # Optional compatibility engines may provide attention kernels without satisfying the default.
    attention_ready = _default_core_ready(bins, ed) or bool(bins.get("llamacpp"))
    tq_ready = bool(tq_installed or attention_ready)
    cuda_env = detect_cuda_environment(cfg=cfg, hw=hw, edition=ed)
    addons: list[dict[str, Any]] = [
        {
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
            "requires_sudo": component["can_rollback"],
            "summary": component["note"],
            "action_label": component["action_label"] if ed == "linux" else "仅 Linux 可用",
            "command": "",
            "download_url": "",
        } for component in (vr, gu)
    ]
    if ed == "linux":
        for addon in _gpu_tools(hw, cuda_env):
            addon.pop("_variant", None)
            addons.append(addon)
    addons += [
        {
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
        },
        {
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
        },
        {
            "id": "todesk_addon",
            "name": "ToDesk 远程控制客户端",
            "category": "远程桌面协作",
            "installed": td["installed"],
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": td["note"],
            "action_label": "已安装" if td["installed"] else ("官方下载" if ed == "linux" else "安装 ToDesk"),
            "command": "",
            "download_url": TODESK_LINUX_URL if ed == "linux" else "https://www.todesk.com/download.html",
        },
        {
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
        },
        {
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
        },
        {
            "id": "tailscale_addon",
            "name": "Tailscale 私有组网客户端（可选）",
            "category": "进阶网络扩展",
            "installed": bool(ts.get("installed")),
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": "奇点工厂已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
            "action_label": "已安装" if ts.get("installed") else "打开 Tailscale 安装",
            "command": "",
            "download_url": "https://tailscale.com/download",
        },
    ]
    return addons


# Only use the reviewed helper bundled beside this backend, never another
# installation's copy. Pass the exact verified bytes to bash to avoid re-opening it.
_GPU_ROLLBACK_SHA256 = "399ef7671a65a7728a610a7a2148e9884308364bc7e26aab8bd80528a6d8fbc9"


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
        return {"ok": False, "can_install": False, "message": "正在安装 Volta Forever。"}
    try:
        recheck()
        task = ADDON_TASKS.create("volta_revive", "Volta Forever")

        def progress(percent: int, message: str) -> None:
            ADDON_TASKS.update(task["id"], progress=percent, message=message, append_log=message)

        def worker() -> None:
            try:
                install_volta(default_runtimes_dir(), progress, recheck)
                clear_runtime_caches()
                ADDON_TASKS.update(task["id"], status="completed", progress=100,
                                   message="Volta Forever 已安装，下次加载 V100 模型时使用。")
            except ValueError as exc:
                ADDON_TASKS.update(task["id"], status="failed", message=str(exc))
            except Exception:
                ADDON_TASKS.update(task["id"], status="failed", message="安装未完成，请刷新组件状态。")
            finally:
                _VOLTA_LOCK.release()

        threading.Thread(target=worker, name="addon-volta-forever", daemon=True).start()
    except Exception:
        if "task" in locals():
            ADDON_TASKS.update(task["id"], status="failed", message="无法启动安装任务。")
        _VOLTA_LOCK.release()
        return {"ok": False, "can_install": False, "message": "安装条件已变化，请刷新显卡和组件状态。"}
    return {"ok": True, "message": "正在安装 Volta Forever。", "task": task}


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
        return {"ok": False, "can_install": False, "message": "内核组件需手动核对安装说明。"}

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

    if addon_id in ("todesk", "todesk_addon") and ed == "linux":
        # Direct .deb URLs can return a 200 HTML challenge. Never feed this to apt.
        return {"ok": True, "open_url": TODESK_LINUX_URL, "message": "请在 ToDesk 官方页选择 Linux 安装包。"}

    if addon_id == "todesk_addon":
        # Windows ToDesk installer
        if ed == "windows" and real_os == "windows":
            task = ADDON_TASKS.create("todesk_addon", "ToDesk Windows 客户端安装")

            def _td_win() -> None:
                try:
                    tmp_dir = default_data_dir() / "tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    exe_path = tmp_dir / "ToDesk_Setup.exe"
                    ADDON_TASKS.update(task["id"], progress=30, message="正在下载官方 ToDesk 安装包...", append_log=f"下载 {TODESK_WINDOWS_URL}")
                    req = urllib.request.Request(TODESK_WINDOWS_URL, headers={"User-Agent": "CosmicVLLM/3.1.0"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(exe_path, "wb") as f:
                        shutil.copyfileobj(r, f)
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
            return {"ok": True, "task": task, "message": task["message"]}

        return {"ok": True, "open_url": "https://www.todesk.com/download.html", "message": "已为你打开 ToDesk 官方下载页。"}

    if addon_id == "tailscale_addon":
        return {
            "ok": True,
            "open_url": "https://tailscale.com/download",
            "message": "已打开 Tailscale 官方下载入口（日常外网穿透可直接用奇点工厂内置通道，无需配置 Tailscale）。",
        }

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


def get_companion_tools(cfg: CosmicConfig, edition: str | None = None) -> list[dict[str, Any]]:
    """Detect & expose one-click AI ecosystem companion tools (Cosmic Bots, CC Switch, ChatGPT/Codex, ToDesk, Tailscale)."""
    ed = resolve_edition(edition)
    td = _detect_todesk(ed)
    ts = get_tailscale_status(cfg)

    # 1. Cosmic Bots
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

    # 2. CC Switch (AI Coding Tool Config Switcher)
    cc_candidates = (
        ["/Applications/CC Switch.app", os.path.expanduser("~/Applications/CC Switch.app")]
        if ed == "macos"
        else (
            [
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\cc-switch\CC Switch.exe"),
                r"C:\Program Files\CC Switch\CC Switch.exe",
            ]
            if ed == "windows"
            else ["/usr/bin/cc-switch", "/usr/local/bin/cc-switch"]
        )
    )
    cc_found = next((p for p in cc_candidates if p and os.path.exists(p)), None) or shutil.which("cc-switch") or shutil.which("ccswitch")

    # 3. ChatGPT Desktop / OpenAI Codex CLI
    gpt_candidates = (
        ["/Applications/ChatGPT.app", os.path.expanduser("~/Applications/ChatGPT.app")]
        if ed == "macos"
        else (
            [os.path.expandvars(r"%LOCALAPPDATA%\Programs\ChatGPT\ChatGPT.exe")]
            if ed == "windows"
            else []
        )
    )
    codex_bin = shutil.which("codex")
    gpt_found = next((p for p in gpt_candidates if p and os.path.exists(p)), None) or codex_bin

    return [
        {
            "id": "cosmic_bots",
            "name": "奇点智能体",
            "category": "ai_app",
            "installed": bool(cb_found),
            "binary": cb_found,
            "summary": "全端个人 AI 工作台，无缝直连本机奇点工厂算力节点。",
            "action_label": "已安装" if cb_found else "一键下载安装",
            "download_url": "https://cosmicagi.cn/software#cosmic-story",
            "can_auto_install": False,
        },
        {
            "id": "cc_switch",
            "name": "CC Switch",
            "category": "ai_app",
            "installed": bool(cc_found),
            "binary": cc_found,
            "summary": "一键切换 Claude Code / Codex / OpenCode / 本地奇点工厂 API 配置。",
            "action_label": "已安装" if cc_found else "一键安装 / 下载",
            "download_url": "https://github.com/farion1231/cc-switch/releases/latest",
            "can_auto_install": ed == "macos" and bool(shutil.which("brew")),
        },
        {
            "id": "chatgpt_codex",
            "name": "ChatGPT / Codex CLI",
            "category": "ai_app",
            "installed": bool(gpt_found),
            "binary": gpt_found,
            "summary": "ChatGPT 桌面端与 OpenAI Codex CLI 编程助手，支持一键接入本地 API。",
            "action_label": "已安装" if gpt_found else ("一键装 Codex CLI" if shutil.which("npm") else "官方下载"),
            "download_url": "https://chatgpt.com/download",
            "can_auto_install": bool(shutil.which("npm")),
        },
        {
            "id": "todesk",
            "name": "ToDesk 远控",
            "category": "ops_tool",
            "installed": bool(td.get("installed")),
            "binary": td.get("binary"),
            "summary": str(td.get("note") or "远程桌面控制工具，方便随时维护算力机。"),
            "action_label": "已安装" if td.get("installed") else "官方下载",
            "download_url": TODESK_LINUX_URL if ed == "linux" else "https://www.todesk.com/download.html",
            "can_auto_install": False,
        },
        {
            "id": "tailscale",
            "name": "Tailscale 组网",
            "category": "ops_tool",
            "installed": bool(ts.get("installed")),
            "binary": ts.get("ip"),
            "summary": str(ts.get("note") or "安全点对点私有组网，多机直连调用本地大模型。"),
            "action_label": "已连接" if ts.get("connected") else ("已安装" if ts.get("installed") else "一键下载"),
            "download_url": "https://tailscale.com/download",
            "can_auto_install": False,
        },
    ]


def install_companion_tool(tool_id: str, cfg: CosmicConfig, edition: str | None = None, sudo_password: str = "", is_remote: bool = False) -> dict[str, Any]:
    """Install or launch download for a companion tool in the AI Toolbox."""
    ed = resolve_edition(edition)
    tid = (tool_id or "").strip().lower()
    if tid == "todesk":
        return {"ok": True, "tool_id": tid, "message": "请在 ToDesk 官方页选择安装包。",
                "open_url": TODESK_LINUX_URL if ed == "linux" else "https://www.todesk.com/download.html"}

    tools = {t["id"]: t for t in get_companion_tools(cfg, ed)}
    item = tools.get(tid)
    if not item:
        raise ValueError(f"未知工具: {tool_id}")

    if tid == "chatgpt_codex" and shutil.which("npm"):
        task = ADDON_TASKS.create("chatgpt_codex", "安装 OpenAI Codex CLI")
        task_id = task["id"]

        def _worker() -> None:
            try:
                ADDON_TASKS.update(task_id, progress=30, message="正在通过 npm 安装 @openai/codex …")
                r = subprocess.run(
                    [shutil.which("npm") or "npm", "install", "-g", "@openai/codex"],
                    capture_output=True, text=True, errors="replace", timeout=240,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if r.returncode != 0:
                    raise RuntimeError((r.stderr or r.stdout or "npm install 失败")[-240:])
                ADDON_TASKS.update(task_id, status="completed", progress=100, message="Codex CLI 安装完成！", append_log="codex CLI installed")
            except Exception as e:
                ADDON_TASKS.update(task_id, status="failed", progress=0, message=f"安装失败: {e}", append_log=str(e))

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "task": task, "open_url": item["download_url"], "message": "已启动 Codex CLI 一键安装，同时提供 ChatGPT 桌面端官网链接。"}

    if tid == "cc_switch" and ed == "macos" and shutil.which("brew"):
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
        return {"ok": True, "task": task, "open_url": item["download_url"], "message": "已尝试安装 CC Switch，如未安装完成可直接通过打开的官方发布页下载。"}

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
        "companion_tools": get_companion_tools(cfg, edition=ed),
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
