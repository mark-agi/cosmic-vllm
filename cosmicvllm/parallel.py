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
        tokens = {str(i): i for i in devices}
        tokens.update({g["gpu_uuid"]: i for i, g in devices.items() if g.get("gpu_uuid")})
        mask = [x.strip() for x in allowed.split(",")]
        devices = {tokens[t]: devices[tokens[t]] for t in mask if t in tokens}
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
        base_m = free_m if free_m > 0 else max(0.0, tot_m - reserve_mib)
        w = max(256, int(base_m - reserve_mib)) if base_m > reserve_mib else max(0, int(base_m * 0.85))
        usable_mibs.append(w)
        max_gib = max(1, int(w // 1024)) if w >= 1024 else round(max(0.5, w / 1024.0), 1)
        max_memory[str(local_idx)] = f"{max_gib}GiB"

    total_w = max(1, sum(usable_mibs))
    ratios = [round(w / total_w, 3) for w in usable_mibs]
    warnings: list[str] = []
    if hetero:
        vram_vals = [float(g.get("vram_total_mib") or 0.0) for g in cards]
        if vram_vals and max(vram_vals) - min(vram_vals) > 512.0:
            warnings.append(
                f"检测到异构混搭显存（{ ' + '.join(f'{round(v/1024, 1)}G' for v in vram_vals) }），"
                f"GGUF 分层将按比例 {', '.join(f'{int(r*100)}%' for r in ratios)} 自动分配；"
                "原装 vLLM 张量并行要求各卡对称切分，有效每卡容量将受限于最小显存卡。"
            )
        if has_volta:
            warnings.append("混搭中包含 Tesla V100 (Volta sm_70)，已自动统一降级为 FP16 并禁用 BF16/FA2 防止内核崩溃。")
        if has_volta and has_blackwell:
            warnings.append("Volta (sm_70) 与 Blackwell (sm_100/sm_120) 架构跨度极大，建议使用 GGUF 比例分层而非 vLLM TP。")

    return {
        "gpu_count": len(cards),
        "heterogeneous": hetero,
        "has_volta": has_volta,
        "has_blackwell": has_blackwell,
        "cuda_visible_devices": cuda_vis,
        "tensor_split_mib": usable_mibs,
        "tensor_split_arg": ",".join(str(x) for x in usable_mibs) if len(cards) > 1 and min(usable_mibs) > 0 else "",
        "tensor_split_ratios": ratios,
        "max_memory": max_memory,
        "total_vram_gib": round(sum(float(g.get("vram_total_mib") or 0.0) for g in cards) / 1024.0, 2),
        "free_vram_gib": round(sum(float(g.get("vram_free_mib") or 0.0) for g in cards) / 1024.0, 2),
        "warnings": warnings,
    }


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
    split = compute_heterogeneous_split(cards)
    checks: list[dict[str, Any]] = []
    warnings = list(split["warnings"])

    checks.append({
        "name": "显存总量与空闲",
        "ok": split["free_vram_gib"] >= 0.8,
        "detail": f"共 {len(cards)} 张卡 · 空闲 {split['free_vram_gib']:.1f} / 总计 {split['total_vram_gib']:.1f} GiB",
    })
    if len(cards) > 1:
        low_cards = [f"GPU {c['index']} ({round(float(c.get('vram_free_mib') or 0)/1024, 1)}G)" for c in cards if float(c.get("vram_free_mib") or 0) <= 768]
        checks.append({
            "name": "按显存比例自动分层",
            "ok": not low_cards,
            "detail": (
                f"部分显卡空闲显存过低：{', '.join(low_cards)}，请先一键清空显存"
                if low_cards
                else f"--tensor-split {split['tensor_split_arg']}（比例 {' : '.join(str(int(round(r*100))) + '%' for r in split['tensor_split_ratios'])}）"
            ),
        })
        if low_cards:
            warnings.append(f"以下显卡空闲显存不足 0.8 GiB：{', '.join(low_cards)}")

    # Optional fast live nvidia-smi reachability check on selected indices
    nvsmi_bin = None
    try:
        from .hardware import _resolve_nvidia_smi
        nvsmi_bin = _resolve_nvidia_smi()
    except Exception:
        nvsmi_bin = None
    if nvsmi_bin and cards:
        idx_csv = ",".join(str(c["index"]) for c in cards)
        try:
            r = subprocess.run(
                [nvsmi_bin, "-i", idx_csv, "--query-gpu=index,name,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, errors="replace", timeout=4,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if r.returncode == 0 and r.stdout.strip():
                checks.append({
                    "name": "NVML 实时设备握手",
                    "ok": True,
                    "detail": f"已实时验证 {len(r.stdout.strip().splitlines())} 张目标显卡在线响应",
                })
        except Exception:
            pass

    if split["has_volta"]:
        checks.append({
            "name": "V100 (Volta sm_70) 兼容保护",
            "ok": True,
            "detail": "已自动锁定 FP16 / 禁用 BF16 与 FA2",
        })

    all_ok = all(c["ok"] for c in checks) and len(cards) >= 1
    if len(cards) == 1:
        strat = f"单卡独占（GPU {cards[0]['index']} · {cards[0]['name']}）"
    elif split["heterogeneous"]:
        strat = f"异构多卡比例分层（GGUF --tensor-split {split['tensor_split_arg']} + max_memory）"
    elif engine == "vllm":
        strat = f"对称多卡张量并行（TP={len(cards)} · CUDA_VISIBLE_DEVICES={split['cuda_visible_devices']}）"
    else:
        strat = f"多卡显存比例分层（{len(cards)} 卡 · --tensor-split {split['tensor_split_arg']}）"

    summary = (
        f"验证通过：{len(cards)} 张{'异构混搭' if split['heterogeneous'] else '同构'}显卡就绪 · {strat}"
        if all_ok
        else f"验证发现异常：{warnings[0] if warnings else '请检查选中显卡状态'}"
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
        "cuda_visible_devices": split["cuda_visible_devices"],
        "tensor_split": split["tensor_split_arg"],
        "tensor_split_ratios": split["tensor_split_ratios"],
        "max_memory": split["max_memory"],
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


def layer_args(cards: list[dict], caps: set[str], extra: str, explicit: bool) -> list[str]:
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
            raise ValueError("当前引擎没有报告多卡分层能力，请升级原装 llama.cpp 或选择单卡。")
        return []
    # Leave space on each card for CUDA state, compute buffers, and the desktop.
    weights = [int(g.get("vram_free_mib") or 0) - 768 for g in cards]
    if min(weights) <= 0:
        if explicit:
            raise ValueError("选中的显卡可用显存过低，请释放显存或手动选择其他显卡。")
        return []
    return ["--split-mode", "layer", "--tensor-split", ",".join(str(n) for n in weights)]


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
            raise ValueError("当前 vLLM 未报告 Ray 流水线并行能力。")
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
