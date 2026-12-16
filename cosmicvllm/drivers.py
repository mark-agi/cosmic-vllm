"""Read-only, whole-host NVIDIA driver planning. Never pick from the first GPU."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from typing import Any

from .gpu_ids import EITHER_MODULE, OPEN_ONLY, PROPRIETARY_ONLY
from .hardware import check_v100_driver_compatibility

_OPEN_SUPPORTED = OPEN_ONLY | EITHER_MODULE
_KNOWN = PROPRIETARY_ONLY | _OPEN_SUPPORTED
_PACKAGE = re.compile(r"nvidia-driver-(\d{3})(-server)?(-open)?")
_VERSION = re.compile(r"(?:\d+:)?(\d{3})\.[0-9][\w.+~-]*", re.ASCII)
# Only unconditional NVIDIA display-controller aliases count. A subsystem-specific
# alias is not evidence that every board with the same device ID is supported.
_ALIAS = re.compile(r"pci:v000010DEd0000([0-9A-F]{4})sv\*sd\*bc03sc\*i\*(?=[,\s)]|$)", re.I)
_REPLACEABLE = re.compile(
    r"(?:nvidia-(?:driver|dkms|kernel-source|kernel-common|compute-utils|utils|firmware|headless(?:-no-dkms)?)"
    r"|libnvidia-[a-z0-9-]+|xserver-xorg-video-nvidia)-\d{3}(?:-server)?(?:-open)?(?::\w+)?"
)


def _device(card: dict) -> str:
    value = str(card.get("device_hex") or card.get("pci_device_id") or "").upper().removeprefix("0X")
    return value[:4] if len(value) == 8 and value.endswith("10DE") else value


def _cards(hw: dict) -> list[dict]:
    return hw.get("bare_gpus") or hw.get("gpus") or []


def open_module_blocked(hw: dict) -> bool:
    return (bool(hw.get("has_volta_gpu")) or hw.get("gpu_inventory_complete") is False
            or any(_device(c) not in _OPEN_SUPPORTED for c in _cards(hw)))


def _branch(hw: dict) -> int:
    match = re.match(r"^(\d+)(?:\.|$)", str(hw.get("driver_version") or ""))
    return int(match[1]) if match else 0


def driver_ready(hw: dict, edition: str) -> bool:
    cards = _cards(hw)
    if (not cards or hw.get("gpu_inventory_complete") is False or hw.get("unavailable_gpus")
            or hw.get("gpu_driver_degraded") or len(cards) != len(hw.get("gpus") or [])
            or any(c.get("compute_available") is False for c in cards)):
        return False
    branch = _branch(hw)
    if edition != "linux":
        # Windows: CUDA 12 drivers start at R525; Volta (V100 sm_70) requires <= R580
        if hw.get("has_volta_gpu"):
            return 525 <= branch <= 580
        return branch >= 525
    ids = {_device(c) for c in cards}
    flavor = hw.get("nvidia_kernel_flavor")
    if ids & PROPRIETARY_ONLY and (branch > 580 or flavor == "open" or ids & OPEN_ONLY):
        return False
    if ids & OPEN_ONLY and flavor == "proprietary":
        return False
    return branch >= (580 if hw.get("has_volta_gpu") else 535)


def _read(args: list[str]) -> str:
    return subprocess.check_output(args, encoding="utf-8", errors="replace", timeout=12,
                                   stderr=subprocess.DEVNULL, env={**os.environ, "LC_ALL": "C"})


@dataclass(frozen=True)
class Candidate:
    package: str
    version: str
    branch: int
    is_open: bool
    server: bool

    @property
    def spec(self) -> str:
        return f"{self.package}={self.version}"


def _catalog() -> str:
    names = [p for p in _read(["/usr/bin/apt-cache", "pkgnames", "nvidia-driver-"]).splitlines()
             if _PACKAGE.fullmatch(p)]
    if not names:
        return ""
    return _read(["/usr/bin/apt-cache", "--no-all-versions", "show", *sorted(set(names))])


def compatible(hw: dict, catalog: str) -> list[Candidate]:
    ids = {_device(c) for c in _cards(hw)}
    if not ids or ids - _KNOWN:
        return []
    candidates = []
    for paragraph in catalog.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in paragraph.splitlines()
                      if ": " in line and not line.startswith((" ", "\t")))
        name, version = fields.get("Package", ""), fields.get("Version", "")
        pkg, ver = _PACKAGE.fullmatch(name), _VERSION.fullmatch(version)
        if not pkg or not ver or pkg[1] != ver[1] or "transitional" in paragraph.lower():
            continue
        branch, is_open = int(pkg[1]), bool(pkg[3])
        if branch < (580 if hw.get("has_volta_gpu") else 535):
            continue
        if (ids & PROPRIETARY_ONLY and (is_open or branch > 580)) or (ids & OPEN_ONLY and not is_open):
            continue
        aliases = {v.upper() for v in _ALIAS.findall(fields.get("Modaliases", ""))}
        if ids <= aliases:
            candidates.append(Candidate(name, version, branch, is_open, bool(pkg[2])))
    # Prefer an in-branch module swap. Avoid changing both the module and the
    # driver ABI at once. Then prefer current releases and the open module.
    return sorted(candidates, key=lambda c: (c.branch == _branch(hw), c.branch,
                                             c.is_open, not c.server), reverse=True)


def _simulate(candidate: Candidate) -> tuple[list[str], list[str]]:
    result = _read(["/usr/bin/apt-get", "-s", "install", candidate.spec])
    actions, changes = [], []
    if "DOWNGRADED" in result:
        raise ValueError("downgrade")
    for line in result.splitlines():
        if not line.startswith(("Remv ", "Inst ", "Purg ", "Conf ")):
            continue
        op, package, *_ = line.split()
        if op == "Purg" or (op == "Remv" and not _REPLACEABLE.fullmatch(package)):
            raise ValueError("unsafe removal")
        actions.append(line)
        if op != "Conf":
            changes.append(("- " if op == "Remv" else "+ ") + package)
    if not actions and not re.search(r"^0 upgraded, 0 newly installed, 0 to remove", result, re.M):
        raise ValueError("missing simulation")
    if actions and "+ " + candidate.package not in changes:
        raise ValueError("unexpected resolution")
    return actions, changes


def _fingerprint(hw: dict, spec: str, actions: list[str]) -> str:
    cards = sorted(tuple(str(c.get(k) or "") for k in
                         ("pci_bus_id", "gpu_uuid", "device_hex", "pci_device_id", "compute_available"))
                   for c in _cards(hw))
    payload = [cards, hw.get("driver_version"), hw.get("nvidia_kernel_flavor"), spec, sorted(actions)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def plan_driver(hw: dict[str, Any], edition: str) -> dict[str, Any]:
    cards, active = _cards(hw), hw.get("gpus") or []
    ids = {_device(c) for c in cards}
    names = "、".join(str(c.get("name") or _device(c)) for c in cards)
    version = hw.get("driver_version")
    prefix = f"{names}。{len(cards)} 张显卡，{len(active)} 张驱动可见。" if cards else ""
    v100_compat = check_v100_driver_compatibility(hw, edition)
    report = dict(ok=False, status="blocked", driver_installed=bool(version and (active or hw.get("driver_installed"))),
                  driver_version=version, cuda_version=hw.get("cuda_version"),
                  driver_mode=hw.get("driver_mode") or hw.get("nvidia_kernel_flavor"),
                  v100_compat=v100_compat,
                  gpus=cards,
                  recommended_package="", recommended_version="", available_packages=[],
                  can_install=False, plan_id="", changes=[], upgrade_suggested=True)

    def finish(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        report.update(status=status, message=prefix + reason, **extra)
        return report

    if hw.get("gpu_inventory_complete") is False or hw.get("gpu_driver_degraded"):
        return finish("blocked", "设备枚举不完整，请重新检测。已暂停驱动变更。")
    if not cards:
        return finish("empty", "未检测到 NVIDIA 显卡。", upgrade_suggested=False)
    if edition == "linux" and ids & PROPRIETARY_ONLY and ids & OPEN_ONLY:
        return finish("blocked", "这组显卡分别需要专有和开放内核模块，没有共同的 Linux 驱动。请分机部署。")
    if driver_ready(hw, edition):
        ok_msg = f"NVIDIA 显卡驱动 {version} 已就绪。"
        if v100_compat.get("has_volta") and v100_compat.get("compatible"):
            ok_msg += " V100 (Volta sm_70) 兼容检查通过。"
        return finish("ready", ok_msg, ok=True, upgrade_suggested=False)
    if edition != "linux":
        if v100_compat.get("has_volta") and v100_compat.get("warning"):
            return finish("manual", v100_compat["warning"], recommended_package=v100_compat.get("recommended_series", ""))
        if version and not hw.get("unavailable_gpus"):
            return finish("manual", f"当前 Windows 驱动 {version} 偏旧，建议升级至 R550 / R566 / R572+ 官方驱动。")
        return finish("manual", "检测到未就绪显卡，请下载安装匹配的 Windows NVIDIA 官方驱动（R550 / R566 / R572+）。")
    if ids - _KNOWN:
        return finish("blocked", "存在未核验的 PCI 设备型号，无法确认共同驱动。")
    if hw.get("unavailable_gpus") and len(cards) < len(active) + len(hw["unavailable_gpus"]):
        return finish("blocked", "显卡清单不一致，请重新检测。")
    if hw.get("nvidia_kernel_flavor") == "open" and ids & PROPRIETARY_ONLY:
        prefix += "当前开放模块不支持其中的旧卡。"
    try:
        catalog = _catalog() if platform.system() == "Linux" else ""
    except (OSError, subprocess.SubprocessError):
        catalog = ""
    if not catalog:
        hint = "nvidia-driver-580" if ids & PROPRIETARY_ONLY else ""
        return finish("review", "本地软件源未返回驱动包列表，建议执行 apt update 后重试。", recommended_package=hint)
    options = compatible(hw, catalog)
    report["available_packages"] = [c.package for c in options]
    if not options:
        return finish("blocked", "本机软件源中没有通过全部显卡兼容检查的驱动。")
    if hw.get("gpu_inventory_complete") is not True:
        return finish("review", "需完成一次全机检测后才能安装。")
    for candidate in options[:4]:
        try:
            actions, changes = _simulate(candidate)
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        report.update(recommended_package=candidate.package, recommended_version=candidate.version)
        if not actions:
            if hw.get("nvidia_kernel_flavor") == ("proprietary" if candidate.is_open else "open"):
                return finish("reboot", "目标包已安装，当前模块尚未切换。保存工作后重启并复检。")
            return finish("review", "匹配的驱动包已安装但内核模块未激活，请检查 dkms / nvidia 内核模块状态。")
        return finish("available", "已核对全部设备并预演安装，切换后需重启复检。",
                      can_install=True, changes=changes, plan_id=_fingerprint(hw, candidate.spec, actions))
    return finish("blocked", "无法安全预演驱动切换，请检查软件源、依赖和待处理的系统更新。")
