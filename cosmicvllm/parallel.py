"""Resolve physical devices before budgeting VRAM and creating an engine process."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
from typing import Any


def parse_selection(value: str | None) -> list[int]:
    raw = (value or "").strip()
    if not raw:
        return []
    if not re.fullmatch(r"\d{1,4}(?:\s*,\s*\d{1,4})*", raw):
        raise ValueError("GPU 编号必须是由逗号分隔的非负整数。")
    ids = [int(v) for v in raw.split(",")]
    if len(set(ids)) != len(ids):
        raise ValueError("不能重复选择同一张显卡。")
    return ids


def selected_hardware(hw: dict, value: str | None) -> dict:
    gpus = hw.get("gpus") or []
    if hw.get("is_apple_silicon"):
        if value:
            raise ValueError("Apple 统一内存不使用 CUDA 设备编号。")
        return hw
    devices = {int(g.get("index", i)): g for i, g in enumerate(gpus)}
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None:
        # CUDA interprets this as an ordered list, not simply an allowlist.
        # CUDA stops enumerating at the first invalid token. Skipping it
        # would let a launch see cards reserved for another process.
        by_index = {str(i): i for i in devices}
        by_uuid = {i: str(g.get("gpu_uuid") or "") for i, g in devices.items()}
        include = {}
        full_list = (hw.get("gpu_inventory_complete") is True and not hw.get("gpu_driver_degraded")
                     and not hw.get("unavailable_gpus") and all(by_uuid.values()))
        for part in allowed.split(","):
            key = part.strip()
            idx = by_index.get(key)
            if idx is None and re.fullmatch(r"GPU-[a-zA-Z0-9][a-zA-Z0-9-]*", key):
                # Only resolve a short identifier against a verified complete inventory.
                matches = [i for i, uid in by_uuid.items() if uid == key or
                           (full_list and uid.startswith(key) and re.fullmatch(r"GPU-[0-9a-fA-F-]+", key))]
                if len(matches) == 1:
                    idx = matches[0]
            if idx is None:
                break
            if idx in include:
                include.clear()  # Ambiguous repeats have no reliable CUDA ordinal.
                break
            include[idx] = devices[idx]
        devices = include
    selected = parse_selection(value)
    if any(i not in devices for i in selected):
        raise ValueError("选中的显卡不可计算，请刷新硬件列表并检查驱动。")
    cards = [devices[i] for i in selected] if selected else list(devices.values())
    if not selected and allowed is None and not gpus:
        return {**hw, "has_volta_gpu": False}
    return {**hw, "gpus":cards, "compute_gpu_count":len(cards),
            "has_volta_gpu":any(g.get("volta_revive_supported") for g in cards),
            **{f"{key}_vram_gib":round(sum(float(g.get(f"vram_{key}_mib") or 0) for g in cards)/1024, 2)
               for key in ("total", "used", "free")}}


def _gpu_identity(card: dict, *, use_uuid: bool = True) -> dict[str, str]:
    uuid = str(card.get("gpu_uuid") or "").strip().lower()
    if use_uuid and uuid.startswith("gpu-") and len(uuid) > 4:
        return {"uuid": uuid}
    # Some drivers omit the UUID. A model alone cannot distinguish identical cards.
    bus = str(card.get("pci_bus_id") or "").strip().lower()
    device = str(card.get("device_hex") or card.get("name") or "").strip().lower()
    return {"bus": bus, "device": device} if bus and device else {}


def gpu_bindings(selected_hw: dict, gpu_ids: str | None) -> list[dict[str, str]]:
    """Persist the explicit selection in launch order, never pin automatic placement."""
    if not parse_selection(gpu_ids):
        return []
    return [_gpu_identity(card) for card in selected_hw["gpus"]]


def restore_gpu_ids(hw: dict, last: dict) -> str | None:
    """Resolve physical identities against a fresh snapshot before applying visibility limits."""
    old_ids = parse_selection(last.get("gpu_ids"))
    bindings = last.get("gpu_bindings")
    if not old_ids and not bindings:
        return None
    if not isinstance(bindings, list) or len(bindings) != len(old_ids):
        raise ValueError("旧配置缺少完整的显卡身份记录，无法确认原显卡。")
    if hw.get("gpu_driver_degraded") or hw.get("gpu_inventory_complete") is False:
        raise ValueError("驱动探测异常，无法确认当前显卡列表。")
    cards = hw.get("gpus") or []
    indices = [int(card.get("index", i)) for i, card in enumerate(cards)]
    if len(set(indices)) != len(indices):
        raise ValueError("驱动报告了重复的显卡编号。")
    resolved = []
    for previous, binding in zip(old_ids, bindings):
        if not isinstance(binding, dict) or not binding:
            raise ValueError(f"原显卡 {previous} 缺少可验证的 UUID 或 PCI 槽位和型号。")
        matches = [index for index, card in zip(indices, cards)
                   if _gpu_identity(card, use_uuid="uuid" in binding) == binding]
        if len(matches) != 1 or matches[0] in resolved:
            raise ValueError(f"原显卡 {previous} 已更换、不可用或无法唯一识别。")
        resolved.append(matches[0])
    return ",".join(map(str, resolved))


def launch_cards(hw: dict) -> list[dict]:
    return [{k:g.get(k) for k in ("index", "gpu_uuid", "vram_free_mib", "vram_total_mib", "name",
                                  "device_hex", "pci_bus_id", "volta_revive_supported",
                                  "utilization_pct", "pcie_gen", "pcie_width")}
            for g in hw.get("gpus", []) if not g.get("unified_memory")]


def is_heterogeneous_gpus(cards: list[dict]) -> bool:
    """Return True when 2+ selected GPUs have different models, architectures, or VRAM sizes."""
    if len(cards) < 2:
        return False
    names = {re.sub(r"\s+", " ", str(g.get("name") or "")).strip().lower() for g in cards if g.get("name")}
    if len(names) > 1:
        return True
    devs = {str(g.get("device_hex") or "").upper() for g in cards if g.get("device_hex")}
    if len(devs) > 1:
        return True
    vrams = [float(g.get("vram_total_mib") or 0.0) for g in cards if float(g.get("vram_total_mib") or 0.0) > 0]
    if len(vrams) >= 2 and (max(vrams) - min(vrams)) > 512.0:
        return True
    return False


def _split_percents(budgets: list[int]) -> list[int]:
    """Largest remainder, with ties settled in the selected card order."""
    total = sum(budgets)
    if not total:
        return [0] * len(budgets)
    shares = [divmod(v * 100, total) for v in budgets]
    values = [s[0] for s in shares]
    for i in sorted(range(len(values)), key=lambda i: -shares[i][1])[:100 - sum(values)]:
        values[i] += 1
    return values


def compute_heterogeneous_split(cards: list[dict], *, reserve_mib: int = 768) -> dict[str, Any]:
    """Compute proportional VRAM tensor-split, CUDA_VISIBLE_DEVICES & max_memory for same or mixed GPUs."""
    if not cards:
        return {
            "gpu_count": 0,
            "heterogeneous": False,
            "has_volta": False,
            "cuda_visible_devices": "",
            "tensor_split_mib": [],
            "tensor_split_arg": "",
            "tensor_split_ratios": [],
            "tensor_split_percent": [],
            "max_memory": {},
            "total_vram_gib": 0.0,
            "free_vram_gib": 0.0,
            "warnings": ["未选中可用显卡"],
        }
    hetero = is_heterogeneous_gpus(cards)
    has_volta = any(
        bool(g.get("volta_revive_supported"))
        or any(k in str(g.get("name") or "").lower() for k in ("v100", "gv100", "titan v"))
        for g in cards
    )
    has_blackwell = any(
        any(k in str(g.get("name") or "").lower() for k in ("b100", "b200", "gb200", "5090", "5080", "5070", "5060"))
        for g in cards
    )
    uuids = [str(g.get("gpu_uuid") or "").strip() for g in cards]
    if uuids and all(u.lower().startswith("gpu-") for u in uuids) and len(set(uuids)) == len(cards):
        cuda_vis = ",".join(uuids)
    else:
        cuda_vis = ",".join(str(g.get("index", i)) for i, g in enumerate(cards))

    usable_mibs: list[int] = []
    max_memory: dict[str, str] = {}
    for local_idx, g in enumerate(cards):
        free_m = float(g.get("vram_free_mib") or 0.0)
        tot_m = float(g.get("vram_total_mib") or 0.0)
        # Unknown or exhausted free memory is never a full card. Use the
        # same headroom as layer_args and keep tiny budgets exact in MiB.
        w = max(0, int(min(free_m, tot_m) - max(0, reserve_mib))) if free_m > 0 and tot_m > 0 else 0
        usable_mibs.append(w)
        max_memory[str(local_idx)] = f"{w // 1024}GiB" if w and w % 1024 == 0 else f"{w}MiB"

    total_w = max(1, sum(usable_mibs))
    ratios = [round(w / total_w, 3) for w in usable_mibs]
    percent = _split_percents(usable_mibs)
    warnings: list[str] = []
    if not all(usable_mibs):
        warnings.append("部分显卡的可用显存不足或未知，无法生成可靠的分层比例。")
    if hetero and all(usable_mibs):
        vram_vals = [float(g.get("vram_total_mib") or 0.0) for g in cards]
        if vram_vals and max(vram_vals) - min(vram_vals) > 512.0:
            warnings.append(
                f"检测到异构混搭显存（{ ' + '.join(f'{round(v/1024, 1)}G' for v in vram_vals) }），"
                f"建议按 {', '.join(f'{value}%' for value in percent)} 分层，实际分配取决于模型结构。"
            )
        if has_volta:
            warnings.append("混搭中包含 V100，加载时需使用 FP16，并避开仅支持新架构的算子。")
        if has_volta and has_blackwell:
            warnings.append("Volta (sm_70) 与 Blackwell (sm_100/sm_120) 架构跨度极大，建议使用 GGUF 比例分层而非并发张量并行 (TP)。")

    return {
        "gpu_count": len(cards),
        "heterogeneous": hetero,
        "has_volta": has_volta,
        "has_blackwell": has_blackwell,
        "cuda_visible_devices": cuda_vis,
        "tensor_split_mib": usable_mibs,
        "tensor_split_arg": ",".join(str(x) for x in usable_mibs) if len(cards) > 1 and min(usable_mibs) > 0 else "",
        "tensor_split_ratios": ratios,
        "tensor_split_percent": percent,
        "max_memory": max_memory,
        "total_vram_gib": round(sum(float(g.get("vram_total_mib") or 0.0) for g in cards) / 1024.0, 2),
        "free_vram_gib": round(sum(float(g.get("vram_free_mib") or 0.0) for g in cards) / 1024.0, 2),
        "warnings": warnings,
    }


def _check_live_cards(cards: list[dict]) -> tuple[list[dict], str]:
    """Correlate a second driver reading to the physical IDs that the plan used."""
    from .hardware import _resolve_nvidia_smi
    try:
        expected = {int(g["index"]): str(g.get("gpu_uuid") or "").lower() for g in cards}
        if len(expected) != len(cards) or min(expected) < 0:
            return [], "设备编号冲突，请刷新硬件列表。"
        known = [v for v in expected.values() if v]
        if len(set(known)) != len(known):
            return [], "显卡标识重复，请刷新硬件列表。"
        binary = _resolve_nvidia_smi()
        if not binary:
            return [], "找不到 NVIDIA 驱动工具，无法核实所选显卡是否在线。"
        run = subprocess.run(
            [binary, "-i", ",".join(map(str, expected)), "--query-gpu=index,uuid,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=4,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if run.returncode != 0:
            return [], "驱动无法读取所选显卡，请刷新后重试。"
        pending = expected.copy()
        live: dict[int, int] = {}
        seen: set[str] = set()
        for line in run.stdout.strip().splitlines():
            idx, uid, memory = (v.strip() for v in line.split(","))
            wanted = pending.pop(int(idx))
            if (not uid.lower().startswith("gpu-") or len(uid) <= 4 or uid.lower() in seen
                    or (wanted and uid.lower() != wanted)):
                return [], "显卡标识已变化，请刷新后重新选择。"
            seen.add(uid.lower())
            live[int(idx)] = int(memory)
            if live[int(idx)] <= 768:
                return [], f"GPU {idx} 当前空闲显存不足，请刷新后重试。"
        if pending:
            return [], "部分显卡未响应，请刷新后核对在线状态。"
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return [], "驱动返回的设备信息不完整，请刷新后重试。"
    # Another process may have allocated memory after the first snapshot.
    # Never increase a budget on a transient spike, change CUDA order, or
    # modify a cached inventory. Do this only after every ID was verified.
    refreshed = []
    for card in cards:
        available = min(live[int(card["index"])], float(card.get("vram_free_mib") or 0),
                        float(card.get("vram_total_mib") or 0))
        refreshed.append({**card, "vram_free_mib": max(0, available)})
    return refreshed, f"驱动已确认 {len(cards)} 张所选显卡在线。"


def test_multi_gpu_configuration(
    hw: dict[str, Any],
    gpu_ids: str | None = None,
    engine: str = "standard",
) -> dict[str, Any]:
    """Verify multi-GPU & mixed/heterogeneous GPU readiness, proportional split, and live device health."""
    if hw.get("is_apple_silicon"):
        return {
            "ok": True,
            "heterogeneous": False,
            "gpu_count": 1,
            "total_vram_gib": float(hw.get("total_vram_gib") or 0.0),
            "free_vram_gib": float(hw.get("free_vram_gib") or 0.0),
            "selected_gpus": hw.get("gpus") or [],
            "cuda_visible_devices": "",
            "tensor_split": "",
            "max_memory": {},
            "recommended_strategy": "Apple Metal 统一内存直连",
            "checks": [{"name": "Apple Silicon Metal", "ok": True, "detail": "统一内存原生加速已就绪"}],
            "warnings": [],
            "summary": "Apple Silicon 统一内存已就绪。",
        }

    all_gpus = hw.get("gpus") or []
    if not all_gpus or hw.get("gpu_driver_degraded"):
        return {
            "ok": False,
            "heterogeneous": False,
            "gpu_count": 0,
            "total_vram_gib": 0.0,
            "free_vram_gib": 0.0,
            "selected_gpus": [],
            "cuda_visible_devices": "",
            "tensor_split": "",
            "max_memory": {},
            "recommended_strategy": "已阻止回退 CPU",
            "checks": [{"name": "GPU 可用性", "ok": False, "detail": "未检测到可用 GPU 加速环境，已阻止回退至 CPU，请先检查显卡驱动/CUDA"}],
            "warnings": ["未检测到可用 GPU 加速环境，已阻止回退至 CPU，请先检查显卡驱动/CUDA"],
            "summary": "未检测到可用 GPU 加速环境，已阻止回退至 CPU，请先检查显卡驱动/CUDA",
        }

    try:
        sub_hw = selected_hardware(hw, gpu_ids)
    except ValueError as exc:
        return {
            "ok": False,
            "heterogeneous": False,
            "gpu_count": 0,
            "total_vram_gib": 0.0,
            "free_vram_gib": 0.0,
            "selected_gpus": [],
            "cuda_visible_devices": "",
            "tensor_split": "",
            "max_memory": {},
            "recommended_strategy": "",
            "checks": [{"name": "显卡编号校验", "ok": False, "detail": str(exc)}],
            "warnings": [str(exc)],
            "summary": str(exc),
        }

    cards = launch_cards(sub_hw)
    confirmed, detail = _check_live_cards(cards) if cards else ([], "当前进程没有可用的推理卡，请检查显卡可见范围。")
    if confirmed:
        cards = confirmed
    split = compute_heterogeneous_split(cards)
    checks: list[dict[str, Any]] = []
    warnings = list(split["warnings"])

    checks.append({
        "name": "显存总量与空闲",
        "ok": split["free_vram_gib"] >= 0.8,
        "detail": f"共 {len(cards)} 张卡 · 空闲 {split['free_vram_gib']:.1f} / 总计 {split['total_vram_gib']:.1f} GiB",
    })
    if len(cards) > 1 and confirmed:
        low_cards = [f"GPU {c['index']} ({round(float(c.get('vram_free_mib') or 0)/1024, 1)}G)" for c in cards if float(c.get("vram_free_mib") or 0) <= 768]
        checks.append({
            "name": "按显存比例自动分层",
            "ok": not low_cards,
            "detail": (
                f"部分显卡空闲显存过低：{', '.join(low_cards)}，请选用空闲显卡或稍后再试"
                if low_cards
                else f"--tensor-split {split['tensor_split_arg']}（比例 {' : '.join(str(value) + '%' for value in split['tensor_split_percent'])}）"
            ),
        })
        if low_cards:
            warnings.append(f"以下显卡空闲显存不足 0.8 GiB：{', '.join(low_cards)}")

    # This is an inventory check. It cannot demonstrate inference or peer bandwidth.
    checks.append({"name": "核对在线显卡", "ok": bool(confirmed), "detail": detail})
    if not confirmed:
        warnings = [detail]

    if split["has_volta"]:
        checks.append({
            "name": "V100 (Volta sm_70) 兼容保护",
            "ok": True,
            "detail": "建议使用 FP16，避免 BF16 与 FA2",
        })

    all_ok = all(c["ok"] for c in checks) and bool(cards) and all(split["tensor_split_mib"])
    if not all_ok:
        strat = "请重新检查所选显卡"
    elif len(cards) == 1:
        strat = f"单卡（GPU {cards[0]['index']} · {cards[0]['name']}）"
    elif split["heterogeneous"]:
        strat = f"异构多卡比例分层（GGUF --tensor-split {split['tensor_split_arg']} + max_memory）"
    elif engine == "vllm":
        strat = f"对称多卡张量并行（TP={len(cards)} · CUDA_VISIBLE_DEVICES={split['cuda_visible_devices']}）"
    elif engine == "cosmic_turbo":
        strat = f"极速多卡张量并行（TP={len(cards)} · CUDA_VISIBLE_DEVICES={split['cuda_visible_devices']}）"
    elif engine == "cosmic_compress":
        strat = f"均衡多卡协作（{len(cards)} 卡 · --gpu {','.join(str(c['index']) for c in cards)}）"
    else:
        strat = f"多卡显存比例分层（{len(cards)} 卡 · --tensor-split {split['tensor_split_arg']}）"

    summary = (
        f"硬件检查通过 · {len(cards)} 张显卡在线 · {strat}"
        if all_ok
        else f"硬件检查未通过 · {warnings[0] if warnings else '请检查选中显卡状态'}"
    )
    return {
        "ok": all_ok,
        "heterogeneous": split["heterogeneous"],
        "has_volta": split["has_volta"],
        "gpu_count": len(cards),
        "total_vram_gib": split["total_vram_gib"],
        "free_vram_gib": split["free_vram_gib"],
        "selected_gpus": [
            {
                "index": c["index"],
                "name": c["name"],
                "vram_total_gib": round(float(c.get("vram_total_mib") or 0) / 1024.0, 1),
                "vram_free_gib": round(float(c.get("vram_free_mib") or 0) / 1024.0, 1),
                "gpu_uuid": c.get("gpu_uuid") or "",
                "volta": bool(c.get("volta_revive_supported")),
            }
            for c in cards
        ],
        "cuda_visible_devices": split["cuda_visible_devices"] if all_ok else "",
        "tensor_split": split["tensor_split_arg"] if all_ok else "",
        "tensor_split_ratios": split["tensor_split_ratios"] if all_ok else [],
        "tensor_split_percent": split["tensor_split_percent"] if all_ok else [],
        "max_memory": split["max_memory"] if all_ok else {},
        "recommended_strategy": strat,
        "checks": checks,
        "warnings": warnings,
        "summary": summary,
    }


_PLACEMENT_ARG = re.compile(r"(?:^|\s)(?:--(?:split-mode|tensor-split|device|main-gpu)|-sm|-ts|-dev|-mg)(?:=|\s|$)")


def _unique_uuids(cards: list[dict]) -> bool:
    uuids = {str(g.get("gpu_uuid") or "").lower() for g in cards}
    return len(uuids) == len(cards) and all(re.fullmatch(r"gpu-[a-z0-9][a-z0-9-]*", u) for u in uuids)


def auto_gpu_order(model: dict, options: dict) -> list[dict] | None:
    """Order the local CUDA launch once, keeping all eligible cards available."""
    cards = model.get("host_cards") or []
    if (len(cards) < 2 or model.get("explicit_gpu_ids") or "CUDA_VISIBLE_DEVICES" in os.environ
            or str(options.get("pipeline_parallel_size", 1)) != "1"
            or options.get("distributed_executor_backend") == "ray"
            or _PLACEMENT_ARG.search(str(options.get("extra_args") or ""))
            or not _unique_uuids(cards)):
        return None

    def priority(card: dict) -> tuple:
        # Ignore sub-GiB variations until after current load, capacity and link width.
        free = float(card.get("vram_free_mib") or 0)
        busy = float(card.get("utilization_pct") or 0)
        return (free // 1024, -(busy // 10), float(card.get("vram_total_mib") or 0),
                int(card.get("pcie_gen") or 0), int(card.get("pcie_width") or 0), free, -busy)

    return sorted(cards, key=priority, reverse=True)


def compute_hybrid_memory_budget(
    cards: list[dict[str, Any]],
    model: dict[str, Any] | None = None,
    *,
    total_ram_gib: float = 0.0,
    free_ram_gib: float = 0.0,
    ctx: int = 8192,
    reserve_vram_mib: int = 768,
) -> dict[str, Any]:
    """Compute unified multi-GPU VRAM pool + safe host RAM ceiling to prevent OOM and guide parallel splitting."""
    mdl = model or {}
    split = compute_heterogeneous_split(cards, reserve_mib=reserve_vram_mib) if cards else {
        "gpu_count": 0, "heterogeneous": False, "tensor_split_mib": [], "tensor_split_arg": "",
        "max_memory": {}, "total_vram_gib": 0.0, "free_vram_gib": 0.0, "warnings": [],
    }
    usable_per_gpu_gib = [round(m / 1024.0, 2) for m in (split.get("tensor_split_mib") or [])]
    total_usable_vram_gib = round(sum(usable_per_gpu_gib), 2)
    max_single_gpu_usable_gib = round(max(usable_per_gpu_gib, default=0.0), 2)

    tot_ram = float(total_ram_gib or mdl.get("host_total_ram_gib") or 0.0)
    avail_ram = float(free_ram_gib or mdl.get("host_free_ram_gib") or 0.0)
    if avail_ram > 0:
        os_reserve = max(4.0, tot_ram * 0.12) if tot_ram > 0 else 4.0
        safe_ram_gib = round(max(0.0, avail_ram - os_reserve), 2)
    elif tot_ram > 0:
        safe_ram_gib = round(max(0.0, tot_ram * 0.65 - 4.0), 2)
    else:
        safe_ram_gib = 0.0

    size_gib = float(mdl.get("size_gib") or 0.0)
    is_moe = bool(mdl.get("is_moe") or mdl.get("expert_count"))
    # Conservative runtime workspace + KV overhead estimate
    kv_est_gib = round(max(0.8, (max(2048, int(ctx or 8192)) / 8192.0) * (1.2 if is_moe else 1.6)), 2)
    workspace_gib = 1.6 if is_moe else 1.2
    estimated_need_gib = round(size_gib + kv_est_gib + workspace_gib, 2) if size_gib > 0 else 0.0

    gpu_count = len(cards)
    hetero = bool(split.get("heterogeneous"))
    fits_multi_gpu_vram = bool(gpu_count >= 2 and estimated_need_gib > 0 and estimated_need_gib <= total_usable_vram_gib)
    fits_single_gpu_vram = bool(gpu_count >= 1 and estimated_need_gib > 0 and estimated_need_gib <= max_single_gpu_usable_gib)
    single_gpu_overflow_gib = round(max(0.0, estimated_need_gib - max_single_gpu_usable_gib), 2) if estimated_need_gib > 0 else 0.0
    multi_gpu_overflow_gib = round(max(0.0, estimated_need_gib - total_usable_vram_gib), 2) if estimated_need_gib > 0 else 0.0

    # Detect the exact trap where single-GPU fallback spills MoE experts into a tight host RAM (e.g. 31 GiB) and OOM-kills.
    host_ram_tight = bool(tot_ram > 0 and safe_ram_gib < max(24.0, size_gib * 0.80))
    single_gpu_oom_risk = bool(
        gpu_count >= 1
        and size_gib > 0
        and tot_ram > 0
        and (
            (not fits_single_gpu_vram and single_gpu_overflow_gib > max(0.0, safe_ram_gib * 0.85))
            or (is_moe and size_gib >= max_single_gpu_usable_gib * 0.80 and safe_ram_gib < max(24.0, size_gib * 0.80))
        )
    )

    if gpu_count >= 2 and (fits_multi_gpu_vram or estimated_need_gib == 0):
        placement = "multi_gpu_full_vram"
    elif gpu_count >= 1 and fits_single_gpu_vram:
        placement = "single_gpu_full_vram"
    elif gpu_count >= 1 and multi_gpu_overflow_gib <= safe_ram_gib:
        placement = "hybrid_multi_gpu_ram" if gpu_count >= 2 else "hybrid_single_gpu_ram"
    else:
        placement = "oom_risk"

    if gpu_count < 2:
        recommended_split_mode = "none"
    elif hetero:
        recommended_split_mode = "layer"
    else:
        # Homogeneous multi-GPU (e.g. 2x A100, 2x V100, 2x 4090): row split aggregates full HBM bandwidth in parallel.
        recommended_split_mode = "row"

    safe_host_moe_cache_mib = 0 if (fits_multi_gpu_vram or host_ram_tight or safe_ram_gib < 4.0) else int(min(safe_ram_gib * 0.75, 64.0) * 1024)
    return {
        "gpu_count": gpu_count,
        "heterogeneous": hetero,
        "usable_vram_gib_per_gpu": usable_per_gpu_gib,
        "total_usable_vram_gib": total_usable_vram_gib,
        "max_single_gpu_usable_gib": max_single_gpu_usable_gib,
        "total_ram_gib": round(tot_ram, 2),
        "free_ram_gib": round(avail_ram, 2),
        "safe_ram_gib": safe_ram_gib,
        "model_size_gib": round(size_gib, 2),
        "estimated_need_gib": estimated_need_gib,
        "fits_multi_gpu_vram": fits_multi_gpu_vram,
        "fits_single_gpu_vram": fits_single_gpu_vram,
        "single_gpu_overflow_gib": single_gpu_overflow_gib,
        "multi_gpu_overflow_gib": multi_gpu_overflow_gib,
        "host_ram_tight": host_ram_tight,
        "single_gpu_oom_risk": single_gpu_oom_risk,
        "placement": placement,
        "recommended_split_mode": recommended_split_mode,
        "safe_host_moe_cache_mib": safe_host_moe_cache_mib,
        "tensor_split_arg": split.get("tensor_split_arg", ""),
        "max_memory": split.get("max_memory") or {},
    }


def layer_args(
    cards: list[dict],
    caps: set[str],
    extra: str,
    explicit: bool,
    *,
    split_mode: str = "auto",
) -> list[str]:
    if len(cards) < 2:
        return []
    if _PLACEMENT_ARG.search(extra):
        if explicit:
            raise ValueError("手动分层参数与多卡选择冲突，请只保留一种配置。")
        return []
    if not explicit:
        # Leave placement to the backend when its device order cannot be verified.
        if not _unique_uuids(cards):
            return []
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is not None and [s.strip() for s in mask.split(",")] != [g["gpu_uuid"] for g in cards]:
            return []
    if not {"--split-mode", "--tensor-split"} <= caps:
        if explicit:
            raise ValueError("当前引擎没有报告多卡分层能力，请升级 Cosmic 原生推理核或选择单卡。")
        return []
    # Leave space on each card for CUDA state, compute buffers, and the desktop.
    weights = [int(g.get("vram_free_mib") or 0) - 768 for g in cards]
    if min(weights) <= 0:
        if explicit:
            raise ValueError("选中的显卡可用显存过低，请释放显存或手动选择其他显卡。")
        return []
    req_mode = (split_mode or "auto").strip().lower()
    if req_mode in ("row", "layer"):
        chosen_mode = req_mode
    else:
        # Homogeneous multi-GPU uses true tensor-parallel row split to double/aggregate HBM bandwidth;
        # heterogeneous mixed cards keep layer split for cross-arch / mismatched-VRAM stability.
        chosen_mode = "layer" if is_heterogeneous_gpus(cards) else "row"
    return ["--split-mode", chosen_mode, "--tensor-split", ",".join(str(n) for n in weights)]


def positive_degree(raw: Any, name: str) -> int:
    if not re.fullmatch(r"[1-9]\d?", str(raw)) or int(raw) > 64:
        raise ValueError(f"{name}必须为 1 至 64 的整数。")
    return int(raw)


def _ray_capacity(python: str, env: dict[str, str]) -> dict:
    # Attach only to a locally managed cluster. Never bootstrap nodes or accept
    # a connection string, code, or shell command from the model-load request.
    check = """import json, ray
ray.init(address='auto', logging_level='ERROR', log_to_driver=False)
try:
    nodes = [int(n['Resources'].get('GPU',0)) for n in ray.nodes() if n['Alive']]
    print(json.dumps({'nodes':nodes,'free':int(ray.available_resources().get('GPU',0))}))
finally:
    ray.shutdown()
"""
    try:
        result = subprocess.run([python, "-c", check], capture_output=True, text=True,
                                timeout=20, env=env, check=True)
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError("未连接已运行的本地 Ray 集群，请先在私网配置节点。") from exc


def vllm_parallel(python: str, model: dict, options: dict, caps: set[str], env: dict) -> tuple[list[str], int, int]:
    tp = positive_degree(options.get("tensor_parallel_size", 1), "张量并行度")
    pp = positive_degree(options.get("pipeline_parallel_size", 1), "流水线并行度")
    cards = model.get("host_cards")
    if re.search(r"(?:^|\s)(?:--(?:tensor-parallel-size|pipeline-parallel-size|distributed-executor-backend)|-tp|-pp)(?:=|\s|$)", str(options.get("extra_args") or "")):
        raise ValueError("请在并行设置中指定卡数和节点数，避免重复传参。")
    if cards is not None and tp > len(cards):
        raise ValueError("张量并行度超过本机选中的可用显卡数。")
    if model.get("explicit_gpu_ids") and cards and tp != len(cards):
        raise ValueError("张量并行度需要与选中的 GPU 数量一致。")
    args = ["--tensor-parallel-size", str(tp)] if tp > 1 else []
    if pp > 1:
        if model.get("explicit_gpu_ids"):
            raise ValueError("多机模式由 Ray 分配每个节点的显卡，请取消本机绑定。")
        if not {"--pipeline-parallel-size", "--distributed-executor-backend"} <= caps:
            raise ValueError("当前并发推理核未报告分布式流水线并行能力。")
        try:
            ip = ipaddress.ip_address(env.get("VLLM_HOST_IP", ""))
        except ValueError as exc:
            raise ValueError("多机运行需在主机配置私网 VLLM_HOST_IP。") from exc
        if (not ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified or
                ip.is_multicast or ip.is_reserved):
            raise ValueError("多机推理仅允许已配置的私网节点。")
        env["RAY_ADDRESS"] = "auto"
        capacity = _ray_capacity(python, env)
        if sum(n >= tp for n in capacity["nodes"]) < pp or capacity["free"] < tp * pp:
            raise ValueError(f"集群不足，需要 {pp} 台节点，每台 {tp} 张可用 GPU。")
        args += ["--pipeline-parallel-size", str(pp), "--distributed-executor-backend", "ray"]
    return args, tp, pp


def resolve_multi_gpu_plan(
    engine_id: str,
    cards: list[dict[str, Any]],
    model: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified TP/PP/tensor-split/--gpu plan across vllm, cosmic_turbo, cosmic_compress, and standard."""
    mdl = model or {}
    opts = options or {}
    split = compute_heterogeneous_split(cards)
    hybrid = compute_hybrid_memory_budget(
        cards,
        mdl,
        total_ram_gib=float(mdl.get("host_total_ram_gib") or 0.0),
        free_ram_gib=float(mdl.get("host_free_ram_gib") or 0.0),
        ctx=int(mdl.get("planning_context") or opts.get("ctx_size") or 8192),
    )
    gpu_count = len(cards)
    fmt = str(mdl.get("format") or "gguf").strip().lower()
    arch = str(mdl.get("architecture") or "").strip().lower()
    pinned = bool(mdl.get("explicit_gpu_ids"))
    warnings = list(split["warnings"])

    if gpu_count <= 1:
        return {
            "engine_id": engine_id,
            "gpu_count": gpu_count,
            "mode": "single",
            "split_mode": "none",
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "gpu_indices_arg": ",".join(str(c.get("index", i)) for i, c in enumerate(cards)),
            "tensor_split_arg": "",
            "cuda_visible_devices": split["cuda_visible_devices"],
            "max_memory": split["max_memory"],
            "hybrid_budget": hybrid,
            "heterogeneous": False,
            "warnings": warnings,
        }

    if engine_id == "vllm":
        tp = int(opts.get("tensor_parallel_size") or gpu_count)
        pp = int(opts.get("pipeline_parallel_size") or 1)
        return {
            "engine_id": engine_id,
            "gpu_count": gpu_count,
            "mode": "pp" if pp > 1 else "tp",
            "split_mode": "tp",
            "tensor_parallel_size": max(1, min(tp, gpu_count)),
            "pipeline_parallel_size": max(1, pp),
            "gpu_indices_arg": ",".join(str(c.get("index", i)) for i, c in enumerate(cards)),
            "tensor_split_arg": "",
            "cuda_visible_devices": split["cuda_visible_devices"],
            "max_memory": split["max_memory"],
            "hybrid_budget": hybrid,
            "heterogeneous": split["heterogeneous"],
            "warnings": warnings,
        }

    if engine_id == "cosmic_turbo":
        non_shardable_gguf = fmt == "gguf" and arch in ("qwen4exp", "gemma4")
        if non_shardable_gguf:
            tp = 1
            mode = "single"
        else:
            size_gib = float(mdl.get("size_gib") or 0.0)
            single_free_gib = max((float(c.get("vram_free_mib") or 0.0) / 1024.0 for c in cards), default=0.0)
            use_tp = pinned or (fmt in ("safetensors", "gptq", "awq", "fp8") and (size_gib <= 0 or size_gib > max(0.0, single_free_gib - 2.0)))
            tp = gpu_count if use_tp else 1
            mode = "tp" if tp > 1 else "single"
        return {
            "engine_id": engine_id,
            "gpu_count": gpu_count,
            "mode": mode,
            "split_mode": "tp" if tp > 1 else "single",
            "tensor_parallel_size": tp,
            "pipeline_parallel_size": 1,
            "gpu_indices_arg": ",".join(str(c.get("index", i)) for i, c in enumerate(cards)),
            "tensor_split_arg": "",
            "cuda_visible_devices": split["cuda_visible_devices"],
            "max_memory": split["max_memory"],
            "hybrid_budget": hybrid,
            "heterogeneous": split["heterogeneous"],
            "warnings": warnings,
        }

    if engine_id in ("cosmic_compress", "cosmic_universe"):
        return {
            "engine_id": engine_id,
            "gpu_count": gpu_count,
            "mode": "hybrid_gpu_list",
            "split_mode": hybrid["recommended_split_mode"],
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "gpu_indices_arg": ",".join(str(c.get("index", i)) for i, c in enumerate(cards)),
            "tensor_split_arg": split["tensor_split_arg"],
            "cuda_visible_devices": split["cuda_visible_devices"],
            "max_memory": split["max_memory"],
            "hybrid_budget": hybrid,
            "heterogeneous": split["heterogeneous"],
            "warnings": warnings,
        }

    return {
        "engine_id": engine_id,
        "gpu_count": gpu_count,
        "mode": "tensor_split" if split["tensor_split_arg"] else "single",
        "split_mode": hybrid["recommended_split_mode"],
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "gpu_indices_arg": ",".join(str(c.get("index", i)) for i, c in enumerate(cards)),
        "tensor_split_arg": split["tensor_split_arg"],
        "cuda_visible_devices": split["cuda_visible_devices"],
        "max_memory": split["max_memory"],
        "hybrid_budget": hybrid,
        "heterogeneous": split["heterogeneous"],
        "warnings": warnings,
    }
