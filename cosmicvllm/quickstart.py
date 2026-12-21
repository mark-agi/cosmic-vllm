"""Local chat presets. No downloads, device remapping, installs or launches here.

The catalog is advisory. A start always recomputes the choice from the user's
current library and physical GPU bindings, then uses the normal supervisor.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from .engines import adapters
from .parallel import launch_cards, selected_hardware

MODES = {
    "max_speed": ("极速", 4096, "优先把权重放进单卡，适合连续生成"),
    "balanced": ("中档", 8192, "优先兼顾模型规模和交互速度"),
    "memory_tier": ("极致", 16384, "优先容纳更大模型，必要时借用内存"),
}
_NON_CHAT = re.compile(r"(?i)(?:^|[-_. /\s])(?:mmproj|embed(?:ding)?s?|rerank(?:er)?|whisper|clip|vision-tower|vae|diffusion|tts|lora|projector)(?:[-_. /\s]|$)")
_BILLIONS = re.compile(r"(?<![a-z0-9])(?:(\d+)\s*x\s*)?(\d+(?:\.\d+)?)\s*b(?![a-z])", re.I)


def _positive(value: Any) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if math.isfinite(n) and n > 0 else 0


def _sizes(m: dict) -> tuple[float, float]:
    text = f"{m.get('params') or ''} {m.get('name') or ''}"
    match = _BILLIONS.search(text)
    total = (float(match[2]) * int(match[1] or 1) if match else _positive(m.get("size_gib")))
    total = min(10000, max(.1, total))
    active = re.search(r"(?<![a-z0-9])a(\d+(?:\.\d+)?)b\b", text, re.I)
    return total, min(total, float(active[1])) if active else total


def _chat(m: dict) -> bool:
    if not m.get("id") or not m.get("name") or not _positive(m.get("size_gib")):
        return False
    if m.get("complete_shards") is False or m.get("is_downloading") or m.get("is_embedding"):
        return False
    if m.get("capability") not in (None, "", "chat", "text", "vision", "multimodal"):
        return False
    if m.get("format") not in ("gguf", "mlx", "safetensors", "ninfer"):
        return False
    return not _NON_CHAT.search(f"{m['name']} {m.get('architecture') or ''}")


@dataclass(frozen=True)
class Selection:
    public: dict
    options: dict
    score: tuple
    single_resident: bool = False


def _placements(hw: dict) -> list[list[dict]]:
    cards = launch_cards(selected_hardware(hw, None))
    if hw.get("is_apple_silicon") or not cards:
        return [[]]
    # Include singles and free-memory prefixes. A busy or older card must not
    # slow down a model which fits comfortably on another GPU.
    def free(card: dict) -> float:
        return _positive(card.get("vram_free_mib"))
    cards = sorted(cards, key=free, reverse=True)
    viable = [c for c in cards if free(c) >= 1536 and c.get("index") is not None]
    return [[card] for card in viable] + [viable[:i] for i in range(2, len(viable) + 1)]


def _small_unified(model: dict, ctx: int) -> bool:
    return ctx == 2048 and float(model["size_gib"]) <= 1.25 and model.get("format") == "gguf"


def _buffers_gib(model: dict, ctx: int) -> float:
    kv = adapters._estimate_kv_gib(ctx, "q8_0", int(min(4096, _positive(model.get("block_count")) or 32)),
                                    int(min(4096, _positive(model.get("kv_heads")) or 8)), bool(model.get("is_hybrid_ssm")), 1)
    return .7 + kv


def _apple_floor_gib(model: dict) -> float:
    """Inverse of the 2K placement check. Round up to a useful target for the user."""
    footprint = float(model["size_gib"]) + _buffers_gib(model, 2048)
    required = footprint + .5 if _small_unified(model, 2048) else max(footprint + 1.25, footprint / .9)
    return math.ceil(required * 10 - 1e-9) / 10


def _placement(cards: list[dict], hw: dict, model: dict, mode: str, ctx: int) -> dict | None:
    apple = bool(hw.get("is_apple_silicon"))
    size = float(model["size_gib"])
    ram = _positive((hw.get("ram") or {}).get("available_gib"))
    free_host = max(0., ram - max(1.25, ram * .1))
    free_gpu = sum(max(0., _positive(c["vram_free_mib"]) / 1024 - .8) for c in cards)
    # Unified memory includes system RAM. Counting it twice can crash a Mac.
    capacity = free_host if apple else free_gpu
    # On a small Mac a second, short-context option can fit even with the
    # desktop open. Reserve 512 MiB in addition to compute and KV buffers.
    compact = apple and _small_unified(model, ctx)
    if compact:
        capacity = max(capacity, ram - .5)
    if apple:
        budget = _positive(hw.get("total_vram_gib"))
        if budget > 0:
            capacity = min(capacity, budget)
    overhead = _buffers_gib(model, ctx)
    # 15.7 GiB minus a 10% reserve must admit 14.13 GiB. Ignore sub-byte rounding noise.
    resident = round(size + overhead, 10) <= round(capacity, 10)
    if apple and not resident:
        return None
    if not resident and (model.get("format") != "gguf" or size + overhead > free_gpu + free_host):
        return None
    if cards and not resident and free_gpu < 1.0:
        return None
    cpu = not cards and not apple
    names = [str(g.get("name") or "GPU") for g in cards]
    return dict(apple=apple, cpu=cpu, resident=resident,
                compact=compact and size + overhead > free_host,
                name="统一内存" if apple else ("CPU · 内存" if cpu else " + ".join(names)),
                policy="统一内存" if apple else ("仅 CPU" if cpu else
                       ("单卡显存" if len(cards) == 1 else "多卡显存") if resident else "显存 + 内存"),
                free=capacity, span=len(cards), ids=",".join(str(c["index"]) for c in cards),
                load=int(max([_positive(c.get("utilization_pct")) for c in cards] or [0]) // 20) * 20)


def _engines(m: dict, mode: str, placement: dict, linux: bool) -> list[str]:
    if placement["cpu"]:
        return ["standard"] if m["format"] == "gguf" else []
    if m["format"] == "ninfer":
        return ["cosmic_hyper"] if placement["span"] == 1 else []
    if m["format"] == "mlx" or placement["apple"] and m["format"] == "safetensors":
        return ["auto"] if placement["apple"] else []
    if m["format"] == "safetensors":
        return ["cosmic_turbo", "vllm"] if placement["resident"] else []
    if placement["apple"]:
        return ["standard"]
    # Validate each candidate for these exact devices, including the
    # Volta launcher. Multi-card Turbo also needs explicit parallel support.
    tiers = {
        "max_speed": ["cosmic_turbo", "cosmic_compress"],
        "balanced": ["cosmic_compress", "cosmic_turbo"],
        "memory_tier": ["cosmic_universe", "cosmic_compress", "cosmic_turbo"],
    }[mode]
    cards = m.get("host_cards") or []
    twin = len(cards) == 2 and len({c.get("name") for c in cards}) == 1
    # Large split Qwen4 includes its separate host-resident N-gram table.
    # Never infer TP support from the presence of a second device alone.
    split_qwen = (linux and m.get("architecture") == "qwen4exp"
                  and m.get("is_moe") and m.get("complete_shards") is True
                  and m.get("shards") == 2 and (twin or placement["span"] == 1))
    if (placement["span"] > 1 and not twin) or (not placement["resident"] and not split_qwen):
        tiers = [k for k in tiers if k != "cosmic_turbo"]
    # Compatibility choices remain separately labelled and opt-in.
    return tiers + ["standard"]


def _rank(mode: str, model: dict, p: dict, ctx: int) -> tuple:
    total, active = _sizes(model)
    size = float(model["size_gib"])
    # Parameter count and retained precision are tie-breakers, not IQ scores.
    # A much larger sparse model may do less per-token work than a dense one.
    resident = p["resident"]
    load = p["load"]
    extra = max(0, p["span"] - 1)
    speed_cost = math.log2(1 + active) + 0.42 * extra + 0.012 * load
    if not resident:
        speed_cost += 4 + 3 * max(0., (size - p["free"]) / size)
    quality = math.log2(total + 1) + .10 * min(2., size / total)
    if mode == "max_speed":
        # Small models on Volta have slower decode than on the measured
        # Ampere/Ada cards. Only apply this tie-break when both cards fit.
        recent = bool(re.search(r"\bRTX\s*(?:[345]\d\d\d|[345]\d\d\d\s*Ada)\b", p["name"], re.I))
        return (not p["cpu"], resident, -speed_cost, ctx, quality, recent, p["free"])
    if mode == "balanced":
        return (not p["cpu"], quality - .46 * speed_cost + .34 * math.log2(ctx / 4096),
                resident, -extra, -load, p["free"])
    return (quality, ctx, resident, -extra, -load, p["free"])


def _prefer_small_dense_on_ada(ranked: list[Selection], models: list[dict],
                               placements: list[list[dict]]) -> Selection:
    """Prefer measured decode speed over spare VRAM for small resident models."""
    best = ranked[0]
    if (best.options["mode"] == "max_speed" or best.options["engine"] != "standard"
            or not best.single_resident or "V100" not in best.public["device"].upper()):
        return best
    model = next(m for m in models if m["id"] == best.options["model_id"])
    if (model["format"] != "gguf" or model.get("is_moe") is not False or model.get("expert_count")
            or float(model["size_gib"]) > 1.5 or _sizes(model)[0] > 2):
        return best

    cards = {str(group[0]["index"]): group[0] for group in placements if len(group) == 1}
    for alt in ranked[1:]:
        card = cards.get(alt.options["gpu_ids"])
        if not card or not alt.single_resident:
            continue
        if any(alt.options[k] != best.options[k] for k in ("model_id", "context_length")):
            continue
        # Keep loaded cards and laptop GPUs out of the desktop latency preference.
        name = str(card.get("name", ""))
        if (not re.search(r"\bRTX\s*40[789]0\b", name, re.I) or "laptop" in name.lower()
                or _positive(card.get("utilization_pct")) >= 10
                or _positive(card["vram_free_mib"]) < 6144):
            continue
        return alt
    return best


def recommendations(models: list[dict], hw: dict, cfg: Any, model_id: str | None = None,
                    *, revalidate: str | None = None,
                    memory_targets: dict[str, float] | None = None) -> list[Selection]:
    candidates = [m for m in models if (not model_id or model_id == m.get("id")) and _chat(m)]
    if not candidates:
        return []
    placements = _placements(hw)
    if not placements:
        return []
    installed = {item["id"]: item for item in adapters.detect_all_engines(cfg)}
    bins = cfg.resolved_binaries()
    linux = adapters.resolve_edition() == "linux"
    results = []
    checks: dict[tuple, str | None] = {}
    for mode, (label, requested, note) in MODES.items():
        options = []
        for raw in candidates:
            model_id_ = raw["id"]
            bound = int(_positive(raw.get("max_context"))) or requested
            if bound < 2048:
                continue
            for cards in placements:
                model = {**raw, "host_cards": cards, "explicit_gpu_ids": bool(cards),
                         "host_gpu_name": cards[0]["name"] if cards else ""}
                for ctx in dict.fromkeys((min(requested, bound), min(4096, bound), 2048)):
                    placement = _placement(cards, hw, model, mode, ctx)
                    estimate = None
                    if (placement is None and memory_targets is not None and revalidate is None and
                            hw.get("is_apple_silicon") and ctx == 2048 and mode == "balanced"):
                        # Only report actionable memory shortages. An incompatible or too-large model
                        # must not tell the person to close apps or cause an automatic retry.
                        ram = hw.get("ram") or {}
                        total = _positive(ram.get("total_gib"))
                        available = _positive(ram.get("available_gib"))
                        target = _apple_floor_gib(model) if float(model["size_gib"]) < total else 0
                        if 0 < available < target <= total:
                            preview = {**hw, "ram": {**ram, "available_gib": target}}
                            placement = _placement(cards, preview, model, mode, ctx)
                            estimate = target
                    if not placement:
                        continue
                    model["host_vram_gib"] = placement["free"]
                    model["host_has_volta_gpu"] = adapters._uses_volta(model)
                    for priority, engine in enumerate(_engines(model, mode, placement, linux)):
                        if engine != "auto" and not (installed.get(engine) or {}).get("available"):
                            continue
                        check = (model_id_, engine, mode if engine == "auto" else "", placement["ids"])
                        if check not in checks:
                            try:
                                checks[check] = adapters._launch_engine(model, cfg, mode, engine, bins, installed)[0]
                            except (ValueError, RuntimeError, OSError):
                                checks[check] = None
                        engine_id = checks[check]
                        if not engine_id:
                            continue
                        if estimate is not None:
                            # Never mint a launch ID from a hypothetical memory reading.
                            assert memory_targets is not None
                            memory_targets[model_id_] = estimate
                            continue
                        single = bool(engine_id == "cosmic_turbo" and ctx == 4096 and mode == "max_speed"
                                      and model["format"] == "gguf" and model.get("is_moe") is False
                                      and not model.get("expert_count") and len(cards) == 1 and linux
                                      and not model["host_has_volta_gpu"])
                        tuning = {"parallel": 1} if engine_id == "standard" else ({"single_user": True} if single else {})
                        # No privileged options, binary paths or arbitrary flags from the caller.
                        opts = dict(model_id=model_id_, mode=mode, context_length=ctx, kv_cache="auto",
                                    engine=engine_id, speculative=False, engine_config=tuning,
                                    keep_existing=True, gpu_ids=placement["ids"] or None,
                                    allow_cpu_fallback=placement["cpu"])
                        binding = [g.get("gpu_uuid") or g.get("pci_bus_id") or g["name"] for g in cards]
                        key = hashlib.sha256(json.dumps([opts, binding, str(raw.get("path") or ""), raw.get("mtime"), raw.get("size_bytes"), raw.get("size_gib")],
                                                        sort_keys=True).encode()).hexdigest()[:24]
                        visible = dict(choice_id=key, mode=mode, label=label,
                                       note="可用统一内存较少，已缩短至 2K 上下文" if placement["compact"] else note,
                                       model_id=model_id_, name=raw["name"], params=raw.get("params") or "",
                                       size_gib=raw["size_gib"], context_length=ctx, device=placement["name"],
                                       placement=placement["policy"], cpu=placement["cpu"],
                                       gpu_ids=placement["ids"], single_user=single)
                        visible["runtime_label"] = {
                            "standard": "llama.cpp", "vllm": "vLLM", "cosmic_turbo": "FreeToken",
                            "cosmic_compress": "Strata", "cosmic_universe": "Strata",
                        }.get(engine_id, "本地引擎")
                        if placement["apple"] and engine_id != "standard":
                            visible["runtime_label"] = "MLX"
                        elif engine_id == "cosmic_universe" and adapters.kt_server_ready(bins.get("kt")) and not adapters._kt_issue(model, bins):
                            visible["runtime_label"] = "KTransformers"
                        score = _rank(mode, model, placement, ctx) + (-priority,)
                        candidate = Selection(visible, opts, score, placement["resident"] and len(cards) == 1)
                        # An exact option can still fit when another option now ranks higher.
                        # Match only the freshly rebuilt model, physical devices and launch options.
                        if revalidate == key:
                            return [candidate]
                        options.append(candidate)
        if revalidate is None and options:
            ranked = sorted(options, key=lambda x: x.score, reverse=True)
            top = _prefer_small_dense_on_ada(ranked, candidates, placements) if linux else ranked[0]
            # Keep model, context and card choice fixed before preferring
            # an installed dedicated path over a compatibility suggestion.
            if top.options["engine"] == "standard":
                top = next((s for s in ranked if s.options["engine"] != "standard"
                            and all(s.options[k] == top.options[k] for k in
                                    ("model_id", "gpu_ids", "context_length"))), top)
            results.append(top)
            # Provide same-model compatibility and lower-memory fallbacks only.
            # Clients retry explicitly. Never change the requested model unnoticed.
            fallback = next((s for s in ranked if s.public["model_id"] == top.public["model_id"]
                             and s.options["engine"] == "standard" and s.options["context_length"] <= 4096
                             and s.options["gpu_ids"] == top.options["gpu_ids"]
                             and s.public["choice_id"] != top.public["choice_id"]
                             and (s.options["engine"] != top.options["engine"]
                                  or s.options["context_length"] < top.options["context_length"])), None)
            if fallback:
                fallback.public["compatibility"] = True
                results.append(fallback)
    return results
