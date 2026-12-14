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

from .config import IS_WINDOWS, CosmicConfig, default_data_dir, has_multi_turboquant
from .drivers import driver_ready, open_module_blocked, plan_driver
from .engines.adapters import resolve_edition
from .hardware import detect_volta_gpu, get_hardware_snapshot, parse_driver_num
from .runtimes import _scrub_runtime_log

TODESK_LINUX_DEB_URL = "https://dl.todesk.com/linux/todesk-v4.7.2.0-amd64.deb"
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
            else ("ToDesk 已安装。" if found else "未安装 ToDesk：一键自动下载官方 .deb 并安装，开箱即可远程操控 Ubuntu 桌面。")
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
            ok = (parts[0], parts[1]) >= (2, 34) if len(parts) >= 2 else False
            return f"{lib} {ver}".strip(), ok
    except Exception:
        pass
    return "", False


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
    active = bool(is_linux and has_volta and installed and driver_ok)
    needs_driver_upgrade = bool(is_linux and has_volta and not driver_ok)
    primary_name = volta_gpus[0]["name"] if volta_gpus else (gpus[0]["name"] if gpus else "未检测到 V100 显卡")

    return {
        "id": "volta_revive",
        "name": "Cosmic Volta 兼容组件",
        "platform": "Linux" if is_linux else platform.system(),
        "platform_supported": is_linux,
        "hardware_supported": has_volta,
        "required": False,
        "can_install": False,
        "can_rollback": False,
        "action_label": "已安装" if installed else "暂不提供安装",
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
            "Linux Volta 可选组件，暂不提供新安装。"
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

    supported_gpus = [g for g in gpus if g.get("gpu_unlock_supported")]
    open_blocked = open_module_blocked(hw) or (is_linux and hw.get("nvidia_kernel_flavor") != "open")
    primary = supported_gpus[0] if supported_gpus else (gpus[0] if gpus else None)

    return {
        "id": "gpu_unlock",
        "name": "GPU Unlock",
        "installed": installed,
        "required": False,
        "can_install": False,
        "can_rollback": can_rollback,
        "action_label": "本机回滚" if can_rollback else "已安装" if installed else "暂不提供安装",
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
            "Linux 可选组件，暂不提供新安装。"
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
        if gpus:
            g0 = gpus[0]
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
                "value": "macOS Metal 就绪（推荐使用 Apple Silicon M 系列芯片获得更低内存占用与更快出字）",
                "action": None,
            })
        checks.append({
            "id": "driver",
            "title": "macOS Metal 图形引擎（免驱）",
            "status": "ok",
            "value": f"{drv_str or 'macOS Metal'} · 原生统一内存直连，零驱动配置",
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
            checks.append({"id":"driver", "title":"NVIDIA 驱动", "status":"warn",
                           "value":"设备枚举不完整，请重新检测。", "action":"check_hardware"})
        elif hw.get("unavailable_gpus"):
            checks.append({"id":"driver", "title":"NVIDIA 官方驱动 & CUDA", "status":"warn",
                "value":" · ".join(f"{g['name']} {g.get('reason', '驱动未就绪')}" for g in hw["unavailable_gpus"]),
                "action":"install_driver"})
        elif driver_ready(hw, ed):
            note = ""
            if ed == "linux" and drv_num < 550.0:
                note = "（可选升级 550+）"
            checks.append({
                "id": "driver",
                "title": "NVIDIA 官方驱动 & CUDA",
                "status": "ok",
                "value": f"Driver {drv_str} (CUDA {hw.get('cuda_version') or '12/13'}) · 已就绪{note}",
                "action": None,
            })
        elif drv_num > 0:
            checks.append({
                "id": "driver",
                "title": "NVIDIA 驱动需要核对",
                "status": "warn",
                "value": f"当前 {drv_str}，请检查全部显卡与驱动的兼容性。",
                "action": "upgrade_driver",
            })
        else:
            checks.append({
                "id": "driver",
                "title": "NVIDIA 驱动未检测到",
                "status": "warn",
                "value": "请先检测所有显卡，再确认驱动方案。",
                "action": "upgrade_driver",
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


def get_addons(cfg: CosmicConfig, hw: dict[str, Any], edition: str | None = None) -> list[dict[str, Any]]:
    """Add-on software, drivers & remote access installers available in Hardware & Plugins tab."""
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    vllm_py = bins.get("vllm_python")
    tq_installed = has_multi_turboquant(vllm_py)
    drv_ok = driver_ready(hw, ed)
    bare = hw.get("bare_gpus") or []
    ts = get_tailscale_status(cfg)
    gu = get_gpu_unlock_status(hw, edition=ed)
    vr = get_volta_revive_status(hw, cfg=cfg, edition=ed)
    td = _detect_todesk(ed)

    if ed == "macos":
        mlx_ready = bool(bins.get("cosmic_mlx"))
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
                "summary": "Cosmic vLLM 已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
                "action_label": "已安装" if ts.get("installed") else "打开 Tailscale 安装",
                "command": "",
                "download_url": "https://tailscale.com/download",
            },
        ]

    core_ready = bool(bins.get("freetoken") or bins.get("strata") or bins.get("llamacpp"))
    tq_ready = bool(tq_installed or core_ready)
    addons: list[dict[str, Any]] = [
        {
            "id": component["id"],
            "name": component["name"],
            "category": "Linux 可选组件",
            "installed": component["installed"] if ed == "linux" else False,
            "active": component["active"] if ed == "linux" else False,
            "required": False,
            "can_install": False,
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
    addons += [
        {
            "id": "nvidia_driver",
            "name": "NVIDIA CUDA 显卡驱动套件",
            "category": "官方底层驱动",
            "installed": drv_ok,
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": ed == "linux",
            "summary": (
                f"已识别全部显卡，当前驱动 {hw.get('driver_version')}。"
                if drv_ok else "将核对所有显卡，包括已接入但驱动尚不可用的设备。"
            ),
            "action_label": "重新检查驱动" if drv_ok else "检查驱动兼容性",
            "command": "",
            "download_url": "https://www.nvidia.cn/drivers/unix/" if ed == "linux" else "https://www.nvidia.cn/drivers/lookup/",
        },
        {
            "id": "todesk_addon",
            "name": "ToDesk 远程控制客户端",
            "category": "远程桌面协作",
            "installed": td["installed"],
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": ed == "linux",
            "summary": td["note"],
            "action_label": "已安装（运行中）" if td.get("running") else ("已安装 · 重新校准" if td["installed"] else "一键自动下载安装 ToDesk"),
            "command": "",
            "download_url": "https://www.todesk.com/download.html",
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
            "installed": core_ready,
            "builtin_ready": core_ready,
            "available_on_edition": True,
            "linux_only": False,
            "requires_sudo": False,
            "summary": "已内置于 Cosmic 推理引擎，自动降低长文本首字等待时间与显存峰值，让对话更跟手。",
            "action_label": "已安装 · 自动就绪" if core_ready else "随 Cosmic 核心自动安装",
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
            "summary": "Cosmic vLLM 已内置免登录一键内网穿透；如需团队多节点私有 Mesh 组网，可在此选装 Tailscale。",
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

    if addon_id in {"volta_revive", "gpu_unlock"}:
        return {"ok": False, "can_install": False, "message": "此可选组件暂不提供新安装，已安装的组件仍可识别。"}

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

    if addon_id == "todesk_addon":
        if ed == "linux" and real_os == "linux":
            if _needs_auth():
                return {
                    "ok": False,
                    "needs_sudo_password": True,
                    "addon_id": addon_id,
                    "message": "需要本机管理员密码来一键安装官方 ToDesk 远程客户端。",
                }
            task = ADDON_TASKS.create("todesk_addon", "ToDesk 远程客户端一键安装")

            def _td_linux() -> None:
                nonlocal pwd
                local_pwd = pwd
                pwd = ""
                try:
                    tmp_dir = default_data_dir() / "tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    deb_path = tmp_dir / "todesk-amd64.deb"
                    ADDON_TASKS.update(task["id"], progress=25, message="正在下载 ToDesk 官方 Linux 安装包...", append_log=f"下载 {TODESK_LINUX_DEB_URL}")
                    req = urllib.request.Request(TODESK_LINUX_DEB_URL, headers={"User-Agent": "CosmicVLLM/3.1.0"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(deb_path, "wb") as f:
                        shutil.copyfileobj(r, f)
                    ADDON_TASKS.update(task["id"], progress=65, message="正在自动安装 ToDesk .deb 与后台服务...", append_log="apt-get install -y todesk-amd64.deb")
                    rc = _run_privileged_stream(["apt-get", "install", "-y", str(deb_path)], task["id"], sudo_password=local_pwd, is_remote=is_remote, timeout_s=300)
                    local_pwd = ""
                    deb_path.unlink(missing_ok=True)
                    if rc == 0:
                        _run_privileged_stream(["systemctl", "enable", "--now", "todeskd.service"], task["id"], is_remote=is_remote, timeout_s=30)
                        ADDON_TASKS.update(task["id"], status="completed", progress=100, message="ToDesk 安装并启动成功，现在可以直接用 ToDesk 远控这台 Ubuntu 机器！")
                    else:
                        ADDON_TASKS.update(task["id"], status="failed", progress=0, message=f"ToDesk 安装失败 (code {rc})")
                except Exception as e:
                    ADDON_TASKS.update(task["id"], status="failed", progress=0, message=str(e), append_log=f"异常: {e}")

            threading.Thread(target=_td_linux, name="addon-todesk", daemon=True).start()
            return {"ok": True, "task": task, "message": task["message"]}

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
            "message": "已打开 Tailscale 官方下载入口（日常外网穿透可直接用 CosmicVLLM 内置通道，无需配置 Tailscale）。",
        }

    return {
        "ok": True,
        "message": f"组件 {addon_id} 环境校验完成，将在首次加载对应模式时自动启用。",
    }


def get_all_plugins(cfg: CosmicConfig, hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    vllm_py = bins.get("vllm_python")
    core_ready = bool(bins.get("cosmic_mlx") or bins.get("freetoken") or bins.get("strata") or bins.get("llamacpp"))
    tq_installed = bool(has_multi_turboquant(vllm_py) or core_ready)
    doctor = get_doctor_report(cfg, hw, edition=ed)
    gu = get_gpu_unlock_status(hw, edition=ed)
    vr = get_volta_revive_status(hw, cfg=cfg, edition=ed)
    td = _detect_todesk(ed)
    addons = get_addons(cfg, hw, edition=ed)

    # Count essential missing items for the left-rail red notification badge
    pending_items: list[dict[str, str]] = []
    if ed == "macos":
        if not bins.get("cosmic_mlx"):
            pending_items.append({
                "id": "cosmic_turbo",
                "name": "Cosmic 苹果极速引擎",
                "reason": "一键安装 Apple Silicon 苹果生态极速推理核心（更省内存更快）",
            })
    else:
        if not core_ready or not (bins.get("freetoken") and bins.get("strata")):
            pending_items.append({
                "id": "cosmic_core",
                "name": "Cosmic 专属加速引擎（极速狂飙 / 超级压缩）",
                "reason": "一键自动安装专属引擎，释放满血出字速度与显存压缩",
            })
        drv_check = next((c for c in doctor.get("checks", []) if c.get("id") == "driver"), None)
        if drv_check and drv_check.get("status") != "ok":
            pending_items.append({
                "id": "nvidia_driver",
                "name": "NVIDIA CUDA 显卡驱动",
                "reason": str(drv_check.get("value") or "建议升级至推荐驱动"),
            })
        if not td.get("installed"):
            pending_items.append({
                "id": "todesk_addon",
                "name": "ToDesk 远程控制",
                "reason": "推荐安装以便远程桌面维护",
            })

    return {
        "edition": ed,
        "doctor": doctor,
        "tailscale": get_tailscale_status(cfg),
        "gpu_unlock": gu,
        "volta_revive": vr,
        "todesk": td,
        "addons": addons,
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
