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
                                  "volta_revive_supported", "utilization_pct", "pcie_gen", "pcie_width")}
            for g in hw.get("gpus", []) if not g.get("unified_memory")]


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
            raise ValueError("当前引擎没有报告多卡分层能力，请升级通用引擎或选择单卡。")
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
