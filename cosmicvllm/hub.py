from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from typing import Any

from .downloads import open_url_resilient
from .gguf import is_gguf_sidecar
from .hardware import evaluate_model_fit

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) CosmicVLLM/4.0.3"

_REMOTE_FEATURED_CACHE: dict[str, Any] = {"ts": 0.0, "items": None}
_REMOTE_FEATURED_TTL_S = 300.0

# Official verified organization/model avatars hosted on ModelScope's fast global/China CDN
OFFICIAL_ORG_AVATARS: dict[str, str] = {
    "qwen": "https://resources.modelscope.cn/avatar/4c40e6ce-1348-43b5-a3bc-6bafec6ac805.jpg",
    "unsloth": "https://resources.modelscope.cn/avatar/52617bf2-ca8c-4689-b108-b4a23082f47b.png",
    "deepseek": "https://resources.modelscope.cn/avatar/6c8d6d52-b760-4538-9b32-35dd5ebecc68.jpg",
    "deepseek-ai": "https://resources.modelscope.cn/avatar/6c8d6d52-b760-4538-9b32-35dd5ebecc68.jpg",
    "llama": "https://resources.modelscope.cn/avatar/d3bb09d9-d4d3-460d-9b61-6eb17a708f8c.jpeg",
    "meta-llama": "https://resources.modelscope.cn/avatar/d3bb09d9-d4d3-460d-9b61-6eb17a708f8c.jpeg",
    "llm-research": "https://resources.modelscope.cn/avatar/d3bb09d9-d4d3-460d-9b61-6eb17a708f8c.jpeg",
    "gemma": "https://resources.modelscope.cn/avatar/e682ca77-d857-4525-bc8a-96082de03458.png",
    "google": "https://resources.modelscope.cn/avatar/e682ca77-d857-4525-bc8a-96082de03458.png",
    "glm": "https://resources.modelscope.cn/avatar/0087d595-e6b3-4a6e-bc23-12d62209f0df.webp",
    "zhipuai": "https://resources.modelscope.cn/avatar/0087d595-e6b3-4a6e-bc23-12d62209f0df.webp",
    "zai-org": "https://resources.modelscope.cn/avatar/0087d595-e6b3-4a6e-bc23-12d62209f0df.webp",
    "minimax": "https://resources.modelscope.cn/avatar/ce66f246-537f-4582-86c6-aea46b80b709.jpeg",
    "mistral": "https://resources.modelscope.cn/avatar/64802a69-9e0f-4731-894e-0b445102941f.png",
    "mistralai": "https://resources.modelscope.cn/avatar/64802a69-9e0f-4731-894e-0b445102941f.png",
    "kimi": "https://resources.modelscope.cn/avatar/d2c4393f-4423-4636-8aa7-770ccd035d7d.png",
    "moonshotai": "https://resources.modelscope.cn/avatar/d2c4393f-4423-4636-8aa7-770ccd035d7d.png",
    "stepfun": "https://resources.modelscope.cn/avatar/5c948a2f-8e61-49e1-99c0-6615104149d3.png",
    "stepfun-ai": "https://resources.modelscope.cn/avatar/5c948a2f-8e61-49e1-99c0-6615104149d3.png",
}


def _normalize_avatar_url(raw: str | None) -> str:
    url = str(raw or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        return ""
    if "resouces.modelscope.cn" in url:
        url = url.replace("resouces.modelscope.cn", "resources.modelscope.cn")
    return url


def resolve_official_avatar(repo_or_name: str, vendor: str = "", raw_avatar: str | None = None) -> str:
    """Return a clean official avatar URL: prefer live API avatar, then official model-vendor/org map."""
    clean = _normalize_avatar_url(raw_avatar)
    if clean:
        return clean
    low = (repo_or_name or "").lower()
    v = (vendor or "").lower()
    # Prefer the underlying model creator's official emblem (e.g. Qwen for unsloth/Qwen3.6)
    if v in OFFICIAL_ORG_AVATARS:
        return OFFICIAL_ORG_AVATARS[v]
    owner = low.split("/", 1)[0].strip() if "/" in low else ""
    if owner in OFFICIAL_ORG_AVATARS:
        return OFFICIAL_ORG_AVATARS[owner]
    for key in ("qwen", "deepseek", "llama", "gemma", "glm", "minimax", "mistral", "kimi", "stepfun", "unsloth"):
        if key in low:
            return OFFICIAL_ORG_AVATARS[key]
    return ""
QUANT_RE = re.compile(
    r"(UD-?(?:IQ|Q)[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9_]+|Q[0-9]_[A-Z0-9_]+|MXFP4(?:_MOE)?|NVFP4|FP4|FP8|BF16|FP16|F16)",
    re.IGNORECASE,
)
SHARD_PART_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def parse_quant(name: str) -> str:
    m = QUANT_RE.search(name)
    return m.group(1).upper() if m else "AUTO"


def infer_model_vendor(text: str) -> str:
    low = (text or "").lower()
    if "deepseek" in low:
        return "deepseek"
    if any(k in low for k in ("qwen", "qwq", "qvq", "tongyi")):
        return "qwen"
    if any(k in low for k in ("glm", "chatglm", "zhipu", "zai-org")):
        return "glm"
    if any(k in low for k in ("gemma", "google/")):
        return "gemma"
    if any(k in low for k in ("llama", "meta-llama")):
        return "llama"
    if any(k in low for k in ("mistral", "mixtral", "devstral")):
        return "mistral"
    if "minimax" in low:
        return "minimax"
    return "generic"


def guess_is_moe(text: str, tags: list[str] | None = None) -> bool:
    low = text.lower()
    if any(k in low for k in ["moe", "a3b", "a22b", "a2.5b", "a4b", "flash-next", "deepseek-v4", "deepseek-v3", "deepseek-r1", "mixtral", "glm-5", "minimax-m", "8x7b", "8x22b"]):
        return True
    if tags and any("moe" in str(t).lower() for t in tags):
        return True
    return False


_MOE_MUL_RE = re.compile(r"(?<![a-z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])")
_TRILLION_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*[tT](?![a-z0-9])")
_BILLION_RE = re.compile(r"(?<![a-z0-9])(?:e)?(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])")
_MILLION_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*[mM](?![a-z0-9])")

SIZE_TIER_RANGES: dict[str, tuple[float, float]] = {
    "tiny": (0.0, 4.5),       # <= 4B 轻量化
    "small": (4.5, 14.5),     # 7B - 14B 主力
    "medium": (14.5, 38.0),   # 15B - 36B 旗舰
    "large": (38.0, 105.0),   # 38B - 100B 大模
    "xlarge": (105.0, 99999.0),  # 100B+ 集群级
}

VENDOR_QUERY_KEYWORDS: dict[str, str] = {
    "qwen": "Qwen",
    "deepseek": "DeepSeek",
    "llama": "Llama",
    "gemma": "Gemma",
    "glm": "GLM",
    "minimax": "MiniMax",
    "mistral": "Mistral",
}


def parse_params_b(text: str, tags: list[str] | None = None) -> float | None:
    """Extract total model parameter size in billions (e.g. 1.7, 8.0, 35.0, 671.0) from repo/tags."""
    hay = (text or "") + (" " + " ".join(str(t) for t in (tags or [])) if tags else "")
    m_mul = _MOE_MUL_RE.search(hay)
    if m_mul:
        try:
            return round(float(m_mul.group(1)) * float(m_mul.group(2)), 2)
        except Exception:
            pass
    cleaned = re.sub(r"[-_][aA]\d+(?:\.\d+)?[bB](?![a-z0-9])", "", hay)
    b_vals: list[float] = []
    for m in _BILLION_RE.finditer(cleaned):
        try:
            v = float(m.group(1))
            if 0.1 <= v <= 5000.0:
                b_vals.append(v)
        except Exception:
            pass
    if b_vals:
        return round(max(b_vals), 2)
    m_t = _TRILLION_RE.search(cleaned)
    if m_t:
        try:
            v = float(m_t.group(1))
            if 0.5 <= v <= 10.0:
                return round(v * 1000.0, 1)
        except Exception:
            pass
    m_m = _MILLION_RE.search(cleaned)
    if m_m:
        try:
            v = float(m_m.group(1))
            if 100.0 <= v <= 999.0:
                return round(v / 1000.0, 2)
        except Exception:
            pass
    return None


def classify_size_tier(params_b: float | None) -> str:
    if params_b is None or params_b <= 0:
        return "unknown"
    for tier, (lo, hi) in SIZE_TIER_RANGES.items():
        if lo < params_b <= hi:
            return tier
    return "xlarge"


def format_params_label(params_b: float | None) -> str:
    if params_b is None or params_b <= 0:
        return ""
    if params_b >= 1000:
        t = params_b / 1000.0
        return f"{t:g}T"
    if params_b >= 10:
        return f"{int(round(params_b))}B"
    return f"{params_b:g}B"


def _sanitize_public_tags(raw_tags: list[str]) -> list[str]:
    """Strip internal/third-party engine words from displayed hub tags for strict white-label cleanliness."""
    forbidden = (
        "mlx", "llama.cpp", "llamacpp", "llama-server", "llama-cli", "ggml", "ik_llama",
        "vllm", "sglang", "tensorrt", "ktransformers", "kt-kernel", "kt_kernel",
        "unsloth", "strata", "freetoken", "free token", "ninfer", "volta-forever",
        "turboquant", "dflash", "nbald", "neroued", "geoffwatts",
    )
    out: list[str] = []
    for t in raw_tags:
        s = str(t or "").strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith(("region:", "license:", "arxiv:", "base_model:", "endpoints_compatible")):
            continue
        if any(f in low for f in forbidden):
            continue
        if s not in out:
            out.append(s)
        if len(out) >= 5:
            break
    return out


def _matches_hub_filters(
    item: dict[str, Any],
    size_tier: str = "all",
    format_filter: str = "all",
    vendor: str = "all",
) -> bool:
    st = (size_tier or "all").strip().lower()
    if st in SIZE_TIER_RANGES:
        pb = item.get("params_b")
        lo, hi = SIZE_TIER_RANGES[st]
        if pb is None or not (lo < float(pb) <= hi):
            return False
    ff = (format_filter or "all").strip().lower()
    if ff == "gguf" and not item.get("is_gguf"):
        return False
    if ff == "apple" and not item.get("is_apple_native"):
        return False
    if ff == "moe" and not item.get("is_moe"):
        return False
    vf = (vendor or "all").strip().lower()
    if vf and vf != "all" and item.get("vendor") != vf:
        return False
    return True


def _build_upstream_query(
    query: str,
    format_filter: str = "all",
    vendor: str = "all",
    default_keyword: str = "GGUF",
) -> str:
    parts: list[str] = []
    q = (query or "").strip()
    if q:
        parts.append(q)
    ql = q.lower()
    vf = (vendor or "all").strip().lower()
    if vf in VENDOR_QUERY_KEYWORDS and vf not in ql:
        parts.append(VENDOR_QUERY_KEYWORDS[vf])
    ff = (format_filter or "all").strip().lower()
    if ff == "gguf" and "gguf" not in ql:
        parts.append("GGUF")
    elif ff == "apple" and "mlx" not in ql:
        parts.append("MLX")
    elif ff == "moe" and "moe" not in ql:
        parts.append("MoE")
    if not parts:
        return default_keyword
    return " ".join(parts)


QWEN_35B_Q4_FILE = "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
QWEN_35B_Q4_BYTES = 22_360_456_160


def _model_weights(repo_id: str, files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    weights = [f for f in files if not is_gguf_sidecar(f["path"])]
    if repo_id.casefold() != "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf":
        return weights

    # ISTA ships one shared embedding table instead of N per-quant copies.
    # Its model card explicitly supports saving this file as 00002-of-00002.
    # Keep the real URL and digest. Only its local name and group key change.
    table = next((f for f in files
                  if f["path"] == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
                  and f["size_bytes"] == 21_760_487_616
                  and f["sha256"].lower() == "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"), None)
    if table:
        paths = {f["path"] for f in weights}
        for path in sorted(paths):
            if re.fullmatch(r"Qwen4-35B-A3B-GSQ-RCO-[A-Z0-9_]+-00001-of-00002\.gguf", path):
                alias = path.replace("-00001-of-", "-00002-of-")
                if alias not in paths:
                    weights.append({**table, "path": alias, "name": alias, "quant": parse_quant(alias)})
    return weights


def _gguf_group(file: dict[str, Any]) -> tuple[str, int | None]:
    # Include the repository directory (or GitHub release tag) in the stem.
    path = file.get("path") or file.get("name") or ""
    part = SHARD_PART_RE.fullmatch(path)
    return (part[1], int(part[3])) if part else (path, None)


def pick_recommended_file(files: list[dict[str, Any]], hw: dict[str, Any], preferred_file: str = "") -> list[dict[str, Any]]:
    """Select the single best GGUF (or all shards of a sharded quant) to one-click download."""
    pref = (preferred_file or "").strip().lower()
    if is_gguf_sidecar(pref):
        return []
    files = [f for f in files if not is_gguf_sidecar(f.get("path") or f.get("name") or "")]
    if not files:
        return []
    if pref:
        # A suffix match can select both a main weight and an unrelated smaller GGUF.
        exact = [f for f in files if (f.get("path") or "").lower() == pref] or [
            f for f in files if (f.get("name") or f.get("path") or "").rsplit("/", 1)[-1].lower() == pref
        ]
        if not exact and SHARD_PART_RE.fullmatch(pref):
            return []
        if not exact and pref.endswith(".gguf"):
            # Some catalogs name the logical model even when a provider only serves shards.
            exact = [
                f for f in files
                if (part := SHARD_PART_RE.fullmatch(f.get("path") or f.get("name") or ""))
                and pref[:-5] in (part[1].lower(), part[1].rsplit("/", 1)[-1].lower())
            ]
        if not exact and not pref.endswith(".gguf"):
            exact = [f for f in files if pref in (f.get("path") or f.get("name") or "").lower()]
        if exact:
            keys = {_gguf_group(f) for f in exact}
            if len(keys) != 1:
                return []
            if next(iter(keys))[1] is None:
                if pref == QWEN_35B_Q4_FILE.lower() and exact[0].get("size_bytes") != QWEN_35B_Q4_BYTES:
                    return []
                return exact if len(exact) == 1 else []
            files = [f for f in files if _gguf_group(f) in keys]

    vram_gib = float(hw.get("total_vram_gib") or 0.0)
    ram_gib = float((hw.get("ram") or {}).get("total_gib") or 0.0)
    budget_bytes = int(max(vram_gib - 2.0, vram_gib + max(ram_gib - 10.0, 0.0), 8.0) * (1024 ** 3))

    ggufs = [f for f in files if (f.get("format") == "gguf" or (f.get("name") or "").lower().endswith(".gguf"))]
    if not ggufs:
        # Pure safetensors / Apple Silicon MLX model repo: download ALL safetensors weight shards together
        st_files = [f for f in files if (f.get("format") == "safetensors" or (f.get("name") or "").lower().endswith(".safetensors"))]
        if st_files:
            return sorted(st_files, key=lambda x: x.get("path") or x.get("name") or "")
    candidates = ggufs or files

    groups: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    for f in candidates:
        groups.setdefault(_gguf_group(f), []).append(f)

    for key, items in list(groups.items()):
        _, count = key
        if count is None:
            continue
        indices = {int(m[2]) for f in items if (m := SHARD_PART_RE.fullmatch(f.get("path") or f["name"]))}
        if len(items) != count or indices != set(range(1, count + 1)):
            del groups[key]
    if not groups:
        return []

    def _score_group(items: list[dict[str, Any]]) -> tuple[int, int]:
        total_sz = sum(int(x.get("size_bytes") or 0) for x in items)
        sample_name = (items[0].get("name") or "").upper()
        fits_vram = 1 if (vram_gib > 0 and total_sz > 0 and total_sz <= (vram_gib - 1.8) * (1024 ** 3)) else 0
        fits_pool = 1 if (total_sz == 0 or total_sz <= budget_bytes) else 0
        quant_rank = 0
        if "Q4_K_M" in sample_name or "UD-Q4_K_XL" in sample_name:
            quant_rank = 50
        elif "Q4" in sample_name or "IQ4" in sample_name:
            quant_rank = 42
        elif "Q5" in sample_name or "Q6" in sample_name or "Q8" in sample_name:
            quant_rank = 35
        elif "IQ3" in sample_name or "Q3" in sample_name:
            quant_rank = 28
        elif "IQ2" in sample_name or "Q2" in sample_name:
            quant_rank = 20
        return (fits_pool * 100 + fits_vram * 40 + quant_rank, -abs(total_sz))

    best_key = max(groups.keys(), key=lambda k: _score_group(groups[k]))
    chosen = sorted(groups[best_key], key=lambda x: x.get("path") or x.get("name") or "")
    return chosen


def _fetch_remote_featured_override() -> list[dict[str, Any]] | None:
    """Optionally sync dynamic featured catalog from Cosmic cloud JSON (fast timeout + 5m cache + safe fallback)."""
    catalog_url = (os.environ.get("COSMICVLLM_CATALOG_URL") or "").strip()
    if not catalog_url:
        return None
    now = time.time()
    if _REMOTE_FEATURED_CACHE["items"] is not None and (now - float(_REMOTE_FEATURED_CACHE["ts"] or 0.0)) < _REMOTE_FEATURED_TTL_S:
        return [dict(x) for x in _REMOTE_FEATURED_CACHE["items"]]
    try:
        req = urllib.request.Request(catalog_url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with open_url_resilient(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        arr = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else None)
        if isinstance(arr, list) and arr:
            cleaned = [dict(x) for x in arr if isinstance(x, dict) and x.get("id") and x.get("title")]
            if cleaned:
                _REMOTE_FEATURED_CACHE["ts"] = now
                _REMOTE_FEATURED_CACHE["items"] = cleaned
                return [dict(x) for x in cleaned]
    except Exception:
        pass
    return None


def get_featured_models(hw: dict[str, Any]) -> list[dict[str, Any]]:
    """Hardware-neutral featured catalog with vendor brand icons and smart one-click recommendations."""
    is_apple = bool((hw or {}).get("is_apple_silicon"))
    remote_picks = _fetch_remote_featured_override()
    if remote_picks:
        for p in remote_picks:
            p["avatar_url"] = resolve_official_avatar(p["id"], p.get("vendor", ""), p.get("avatar_url"))
            p["fit"] = evaluate_model_fit(int(p.get("size_bytes") or 0), bool(p.get("is_moe")), p["id"], hw)
        return remote_picks
    apple_picks: list[dict[str, Any]] = [
        {
            "id": "Qwen/Qwen3-4B-MLX-4bit",
            "title": "Qwen3-4B (苹果极速 4-bit)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "Qwen/Qwen3-4B-MLX-4bit",
            "category": "max_speed",
            "params": "4B · 苹果生态 4-bit",
            "recommended_file": "",
            "size_bytes": 2_450_000_000,
            "is_moe": False,
            "benchmark_note": "16G 统一内存 Mac 首选主力 · 苹果极速模式省 ~35% 内存且出字更快",
            "recommended_engine": "Cosmic 苹果极速引擎",
            "tags": ["苹果生态", "4B 主力", "4-bit"],
        },
        {
            "id": "Qwen/Qwen3-8B-MLX-4bit",
            "title": "Qwen3-8B (苹果极速 4-bit)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "Qwen/Qwen3-8B-MLX-4bit",
            "category": "max_speed",
            "params": "8B · 苹果生态 4-bit",
            "recommended_file": "",
            "size_bytes": 4_850_000_000,
            "is_moe": False,
            "benchmark_note": "全能代码与对话主力 · 16G/24G Mac 稳定常驻运行",
            "recommended_engine": "Cosmic 苹果极速引擎",
            "tags": ["苹果生态", "8B 全能", "4-bit"],
        },
        {
            "id": "Qwen/Qwen3-30B-A3B-MLX-4bit",
            "title": "Qwen3-30B-A3B MoE (苹果极速)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "Qwen/Qwen3-30B-A3B-MLX-4bit",
            "category": "balanced",
            "params": "30B · 3B Active MoE · 4-bit",
            "recommended_file": "",
            "size_bytes": 17_200_000_000,
            "is_moe": True,
            "benchmark_note": "24G–48G Mac 旗舰 MoE 稀疏模型 · 大内存高带宽极速出字",
            "recommended_engine": "Cosmic 苹果极速引擎",
            "tags": ["苹果生态", "30B MoE", "4-bit"],
        },
        {
            "id": "mlx-community/DeepSeek-R1-Distill-Qwen-14B-4bit",
            "title": "DeepSeek-R1 14B (苹果极速)",
            "vendor": "deepseek",
            "source": "modelscope",
            "alt_modelscope_id": "mlx-community/DeepSeek-R1-Distill-Qwen-14B-4bit",
            "category": "balanced",
            "params": "14B · 深度推理 · 4-bit",
            "recommended_file": "",
            "size_bytes": 8_350_000_000,
            "is_moe": False,
            "benchmark_note": "16G–32G Mac 深度推理优选 · 原生支持思考链与工具调用",
            "recommended_engine": "Cosmic 苹果极速引擎",
            "tags": ["苹果生态", "深度思考", "14B"],
        },
    ] if is_apple else []

    picks = apple_picks + [
        {
            "id": "unsloth/Qwen3.6-35B-A3B-GGUF",
            "title": "Qwen3.6-35B-A3B (MoE)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/Qwen3.6-35B-A3B-GGUF",
            "category": "max_speed",
            "params": "35B · 3B Active MoE",
            "recommended_file": QWEN_35B_Q4_FILE,
            "size_bytes": QWEN_35B_Q4_BYTES,
            "is_moe": True,
            "benchmark_note": "轻量稀疏专家架构 · 兼顾高吞吐与低显存占用",
            "recommended_engine": "速度模式 · Cosmic 极速引擎",
            "tags": ["35B MoE", "GGUF", "ModelScope"],
        },
        {
            "id": "unsloth/Qwen3.8-Flash-Next-GGUF",
            "title": "Qwen3.8-Flash-Next (125B MoE)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/Qwen3.8-Flash-Next-GGUF",
            "category": "balanced",
            "params": "125B · MoE 稀疏专家",
            "recommended_file": "",
            "size_bytes": 66_420_000_000,
            "is_moe": True,
            "benchmark_note": "百亿级高效率 MoE 架构 · 多档量化可选（Q2 / Q4 / Q8）",
            "recommended_engine": "适中模式 · Cosmic 均衡引擎",
            "tags": ["125B MoE", "GGUF", "ModelScope"],
        },
        {
            "id": "unsloth/Qwen3.8-27B-GGUF",
            "title": "Qwen3.8-27B Dense",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/Qwen3.8-27B-GGUF",
            "category": "balanced",
            "params": "27B Dense 稠密",
            "recommended_file": "Qwen3.8-27B-UD-Q4_K_M.gguf",
            "size_bytes": 16_564_259_744,
            "is_moe": False,
            "benchmark_note": "通用编程与复杂逻辑推理主力稠密模型",
            "recommended_engine": "适中模式 · Cosmic 均衡引擎",
            "tags": ["27B Dense", "GGUF", "ModelScope"],
        },
        {
            "id": "unsloth/DeepSeek-R1-0528-GGUF",
            "title": "DeepSeek-R1 (671B MoE)",
            "vendor": "deepseek",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/DeepSeek-R1-0528-GGUF",
            "category": "memory_tier",
            "params": "671B · 37B Active MoE",
            "recommended_file": "",
            "size_bytes": 404_000_000_000,
            "is_moe": True,
            "benchmark_note": "旗舰级满血开源推理模型 · 支持大内存跨层压缩部署",
            "recommended_engine": "压缩模式 · Cosmic 压缩引擎",
            "tags": ["671B MoE", "GGUF", "深度思考"],
        },
        {
            "id": "unsloth/Qwen3-8B-GGUF",
            "title": "Qwen3-8B (轻量全能)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/Qwen3-8B-GGUF",
            "category": "max_speed",
            "params": "8B Dense 稠密",
            "recommended_file": "Qwen3-8B-Q4_K_M.gguf",
            "size_bytes": 5_027_784_704,
            "is_moe": False,
            "benchmark_note": "入门级本地推理 · 建议单卡 8G 以上显存或 16G Mac，速度取决于上下文和推理后端",
            "recommended_engine": "速度模式 · Cosmic 极速引擎",
            "tags": ["8B Dense", "GGUF", "极速入门"],
        },
        {
            "id": "unsloth/Qwen3-235B-A22B-GGUF",
            "title": "Qwen3-235B-A22B (MoE)",
            "vendor": "qwen",
            "source": "modelscope",
            "alt_modelscope_id": "unsloth/Qwen3-235B-A22B-GGUF",
            "category": "memory_tier",
            "params": "235B · 22B Active MoE",
            "recommended_file": "",
            "size_bytes": 141_733_920_768,
            "is_moe": True,
            "benchmark_note": "旗舰级超长上下文稀疏模型 · 适合多卡或大内存异构部署",
            "recommended_engine": "压缩模式 · Cosmic 压缩引擎",
            "tags": ["235B MoE", "GGUF", "超长上下文"],
        },
    ]
    for p in picks:
        p["avatar_url"] = resolve_official_avatar(p["id"], p.get("vendor", ""), p.get("avatar_url"))
        p["fit"] = evaluate_model_fit(p["size_bytes"], p["is_moe"], p["id"], hw)
    return picks


_MS_SORT_MAP: dict[str, str] = {
    "default": "Default",
    "newest": "GmtModified",
    "downloads": "DownloadsCount",
    "likes": "StarsCount",
}


def search_modelscope(
    query: str = "",
    page: int = 1,
    page_size: int = 24,
    hw: dict[str, Any] | None = None,
    sort: str = "default",
    size_tier: str = "all",
    format_filter: str = "all",
    vendor: str = "all",
) -> dict[str, Any]:
    url = "https://modelscope.cn/api/v1/dolphin/models"
    sort_key = (sort or "default").strip().lower()
    ms_sort = _MS_SORT_MAP.get(sort_key, "Default")
    ff = (format_filter or "all").strip().lower()
    st = (size_tier or "all").strip().lower()
    vf = (vendor or "all").strip().lower()
    is_apple_host = bool((hw or {}).get("is_apple_silicon"))
    upstream_q = _build_upstream_query(query, format_filter=ff, vendor=vf, default_keyword="GGUF")

    target_count = min(max(page_size, 1), 36)
    needs_post_filter = (st in SIZE_TIER_RANGES) or (ff in ("gguf", "apple", "moe")) or (vf not in ("", "all")) or (sort_key == "newest")
    fetch_batch_size = 36 if needs_post_filter else target_count
    max_scans = 3 if needs_post_filter else 1

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total = 0
    upstream_page = max(page, 1)
    if max_scans > 1 and page > 1:
        upstream_page = (page - 1) * 2 + 1

    for _scan in range(max_scans):
        payload = {
            "PageSize": fetch_batch_size,
            "PageNumber": upstream_page,
            "SortBy": ms_sort,
            "Target": "",
            "SingleCriterion": [],
            "Criterion": [],
            "Name": upstream_q,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="PUT",
            headers={
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Referer": "https://modelscope.cn/models",
            },
        )
        with open_url_resilient(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))

        model_block = (data.get("Data") or {}).get("Model") or {}
        if data.get("Success") is False or not isinstance(model_block.get("Models"), list):
            raise ValueError("Invalid ModelScope search response")
        raw_models = model_block["Models"]
        total = max(total, int(model_block.get("TotalCount") or len(raw_models)))
        if not raw_models:
            break

        for m in raw_models:
            owner = m.get("Path") or ""
            name = m.get("Name") or ""
            repo_id = f"{owner}/{name}" if owner else name
            if not repo_id or repo_id in seen_ids:
                continue
            raw_tags = [str(t) for t in (m.get("Tags") or []) if t]
            libs = [str(x).lower() for x in (m.get("Libraries") or []) if x]
            storage_size = int(m.get("StorageSize") or 0)
            low_all = (repo_id + " " + " ".join(raw_tags) + " " + " ".join(libs)).lower()
            q_low = query.strip().lower()
            is_moe = guess_is_moe(repo_id + " " + str(m.get("Description") or ""), raw_tags)
            is_gguf = ("gguf" in low_all)
            is_apple_native = ("mlx" in low_all)
            # ALWAYS filter out script-only / benchmark / empty shell repos (< 50 MB or zero weight libs)
            if storage_size > 0 and storage_size < 50_000_000:
                continue
            if any(
                junk in low_all and junk not in q_low
                for junk in ("gongfa-", "megakernel-zoo", "comfyui", "-onnx", "/onnx", "eval-suite")
            ):
                continue
            has_weight_lib = any(k in libs for k in ("gguf", "safetensors", "mlx", "pytorch", "transformer", "transformers"))
            if not has_weight_lib and not is_gguf and not is_apple_native:
                continue
            org_obj = m.get("Organization") if isinstance(m.get("Organization"), dict) else {}
            vendor_inferred = infer_model_vendor(repo_id + " " + name)
            params_b = parse_params_b(repo_id, raw_tags)
            p_tier = classify_size_tier(params_b)
            p_label = format_params_label(params_b)
            avatar_url = resolve_official_avatar(repo_id, vendor_inferred, org_obj.get("Avatar") or m.get("Avatar") or m.get("ModelLogo"))
            updated_raw = m.get("LastUpdatedTime") or m.get("CreatedTime") or 0
            est_bytes = int(params_b * 0.58 * (1024 ** 3)) if params_b else 0
            fit_info = evaluate_model_fit(est_bytes, is_moe, repo_id, hw) if (hw and est_bytes > 0) else None
            row = {
                "repo_id": repo_id,
                "owner": owner,
                "name": name,
                "vendor": vendor_inferred,
                "avatar_url": avatar_url,
                "org_name": str(org_obj.get("FullName") or org_obj.get("Name") or owner),
                "chinese_name": m.get("ChineseName") or "",
                "description": (m.get("Description") or "").strip()[:240],
                "downloads": int(m.get("Downloads") or 0),
                "stars": int(m.get("Stars") or 0),
                "license": m.get("License") or "",
                "tags": _sanitize_public_tags(raw_tags),
                "updated_at": updated_raw,
                "source": "modelscope",
                "is_moe": is_moe,
                "is_gguf": is_gguf,
                "is_apple_native": is_apple_native,
                "params_b": params_b,
                "params_label": p_label,
                "size_tier": p_tier,
                "fit": fit_info,
                "web_url": f"https://modelscope.cn/models/{repo_id}",
            }
            if not _matches_hub_filters(row, size_tier=st, format_filter=ff, vendor=vf):
                continue
            seen_ids.add(repo_id)
            items.append(row)
            if len(items) >= target_count:
                break

        if len(items) >= target_count or len(raw_models) < fetch_batch_size:
            break
        upstream_page += 1

    has_more = (upstream_page * fetch_batch_size) < total and len(items) > 0
    return {
        "source": "modelscope",
        "query": query.strip(),
        "effective_query": upstream_q,
        "sort": sort_key,
        "size_tier": st,
        "format_filter": ff,
        "vendor": vf,
        "page": max(page, 1),
        "total": total,
        "has_more": has_more,
        "is_apple_host": is_apple_host,
        "items": items,
    }


_COMPANION_NAMES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "model.safetensors.index.json",
}


def _is_companion_file(path: str) -> bool:
    name = path.split("/")[-1].lower()
    return name in _COMPANION_NAMES or name.endswith(".safetensors.index.json") or name.endswith(".jinja")


def build_alternate_urls(
    source: str,
    repo_id: str,
    path: str,
    primary_url: str = "",
    mirror: str = "",
) -> list[str]:
    """Build ordered cross-mirror fallback URLs (ModelScope <-> HF-Mirror <-> HuggingFace)."""
    clean_repo = (repo_id or "").strip().strip("/")
    clean_path = (path or "").strip().lstrip("/")
    if not clean_repo or not clean_path or "/" not in clean_repo:
        return []
    quoted = urllib.parse.quote(clean_path, safe="/")
    src = (source or "").strip().lower()
    candidates: list[str] = []
    if src == "modelscope":
        for base in _hf_candidate_bases(mirror):
            candidates.append(f"{base}/{clean_repo}/resolve/main/{quoted}")
    elif src in ("huggingface", "hf", "hf-mirror"):
        for base in _hf_candidate_bases(mirror):
            candidates.append(f"{base}/{clean_repo}/resolve/main/{quoted}")
        candidates.append(f"https://modelscope.cn/models/{clean_repo}/resolve/master/{quoted}")
    out: list[str] = []
    for u in candidates:
        if u and u != primary_url and u not in out:
            out.append(u)
    return out


def list_modelscope_files(repo_id: str, hw: dict[str, Any]) -> dict[str, Any]:
    encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in repo_id.strip("/").split("/"))
    url = f"https://modelscope.cn/api/v1/models/{encoded}/repo/files?Recursive=True"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Referer": f"https://modelscope.cn/models/{repo_id}"})
    with open_url_resilient(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    raw_files = (data.get("Data") or {}).get("Files") or []
    is_moe = guess_is_moe(repo_id)

    files: list[dict[str, Any]] = []
    companion_files: list[dict[str, Any]] = []
    for f in raw_files:
        if f.get("Type") != "blob":
            continue
        path = f.get("Path") or f.get("Name") or ""
        low = path.lower()
        size = int(f.get("Size") or 0)
        dl_url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{urllib.parse.quote(path, safe='/')}"
        alt_urls = build_alternate_urls("modelscope", repo_id, path, primary_url=dl_url)
        if _is_companion_file(path) and "/" not in path:
            companion_files.append({
                "path": path,
                "name": f.get("Name") or path.split("/")[-1],
                "size_bytes": size,
                "sha256": f.get("Sha256") or "",
                "format": "meta",
                "download_url": dl_url,
                "alternate_urls": alt_urls,
            })
            continue
        if not (low.endswith(".gguf") or low.endswith(".safetensors")):
            continue
        files.append({
            "path": path,
            "name": f.get("Name") or path.split("/")[-1],
            "size_bytes": size,
            "sha256": f.get("Sha256") or "",
            "quant": parse_quant(path),
            "format": "gguf" if low.endswith(".gguf") else "safetensors",
            "download_url": dl_url,
            "alternate_urls": alt_urls,
            "fit": evaluate_model_fit(size, is_moe, f"{repo_id}/{path}", hw),
        })
    files = _model_weights(repo_id, files)
    files.sort(key=lambda x: (x["format"] != "gguf", x["size_bytes"]))
    return {"source": "modelscope", "repo_id": repo_id, "files": files, "companion_files": companion_files, "total_files": len(files)}


def search_github(query: str, page: int = 1, page_size: int = 18) -> dict[str, Any]:
    q = (query.strip() or "LLM GGUF")
    search_q = f"{q} in:name,description,topics"
    params = urllib.parse.urlencode({
        "q": search_q,
        "sort": "stars",
        "order": "desc",
        "per_page": min(max(page_size, 1), 30),
        "page": max(page, 1),
    })
    url = f"https://api.github.com/search/repositories?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    # Never replace failed searches with unrelated repositories, synthetic
    # star counts or a made-up license. /hub/featured is a separate choice.
    with open_url_resilient(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("Invalid GitHub search response")
    raw = data["items"]
    items: list[dict[str, Any]] = []
    for r in raw:
        repo_id = r.get("full_name") or ""
        owner_obj = r.get("owner") or {}
        owner = owner_obj.get("login") or ""
        name = r.get("name") or repo_id
        topics = [str(t) for t in (r.get("topics") or [])][:6]
        is_moe = guess_is_moe(repo_id + " " + str(r.get("description") or ""), topics)
        vendor = infer_model_vendor(repo_id + " " + str(r.get("description") or ""))
        items.append({
            "repo_id": repo_id,
            "owner": owner,
            "name": name,
            "vendor": vendor,
            "avatar_url": resolve_official_avatar(repo_id, vendor, owner_obj.get("avatar_url")),
            "org_name": owner,
            "chinese_name": "",
            "description": (r.get("description") or "")[:240],
            "downloads": int(r.get("forks_count") or 0),
            "stars": int(r.get("stargazers_count") or 0),
            "license": (r.get("license") or {}).get("spdx_id") or "",
            "tags": _sanitize_public_tags(topics),
            "updated_at": r.get("updated_at") or "",
            "source": "github",
            "is_moe": is_moe,
            "is_gguf": "gguf" in (repo_id + " " + " ".join(topics)).lower(),
            "web_url": r.get("html_url") or f"https://github.com/{repo_id}",
        })
    return {"source": "github", "query": q, "page": page, "total": int(data.get("total_count") or len(items)), "items": items}


def list_github_files(repo_id: str, hw: dict[str, Any]) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{repo_id}/releases?per_page=10"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    with open_url_resilient(req, timeout=15) as resp:
        releases = json.loads(resp.read().decode("utf-8", errors="replace"))
    is_moe = guess_is_moe(repo_id)
    files: list[dict[str, Any]] = []
    for rel in releases if isinstance(releases, list) else []:
        for asset in rel.get("assets") or []:
            name = asset.get("name") or ""
            low = name.lower()
            if not (low.endswith(".gguf") or low.endswith(".safetensors") or low.endswith(".bin") or low.endswith(".zip") or low.endswith(".tar.gz")):
                continue
            if is_gguf_sidecar(name):
                continue
            size = int(asset.get("size") or 0)
            files.append({
                "path": f"{rel.get('tag_name', 'release')}/{name}",
                "name": name,
                "size_bytes": size,
                "sha256": "",
                "quant": parse_quant(name),
                "format": "gguf" if low.endswith(".gguf") else "release",
                "download_url": asset.get("browser_download_url") or "",
                "fit": evaluate_model_fit(size, is_moe, f"{repo_id}/{name}", hw),
            })
    return {"source": "github", "repo_id": repo_id, "files": files, "total_files": len(files)}


_HF_HOST_CACHE: str = ""


def _hf_candidate_bases(preferred: str = "") -> list[str]:
    out: list[str] = []
    for base in (preferred, _HF_HOST_CACHE, "https://hf-mirror.com", "https://huggingface.co"):
        clean = (base or "").strip().rstrip("/")
        if clean and clean not in out:
            out.append(clean)
    return out


def _hf_fetch_json_parallel(path_and_query: str, preferred: str = "", timeout: int = 8) -> tuple[list[dict[str, Any]], str]:
    """Fetch JSON list from user-configured mirror, cached winner, or parallel race across HF / hf-mirror.
    Ensures sub-second results both inside Mainland China (without VPN) and overseas/with VPN."""
    global _HF_HOST_CACHE
    from concurrent.futures import ThreadPoolExecutor, as_completed

    bases = _hf_candidate_bases(preferred)
    pref_clean = (preferred or "").strip().rstrip("/")
    fast_first = (
        pref_clean
        if (pref_clean and pref_clean not in ("https://hf-mirror.com", "https://huggingface.co"))
        else (_HF_HOST_CACHE if (_HF_HOST_CACHE and _HF_HOST_CACHE in bases) else "")
    )
    if fast_first:
        url = f"{fast_first}{path_and_query}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with open_url_resilient(req, timeout=min(timeout, 6)) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(parsed, list):
                return parsed, fast_first
        except Exception:
            pass

    def _try_base(base: str) -> tuple[list[dict[str, Any]], str]:
        url = f"{base}{path_and_query}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with open_url_resilient(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(parsed, list):
            raise RuntimeError(f"Unexpected payload from {base}")
        return parsed, base

    last_err: Exception | None = None
    pool = ThreadPoolExecutor(max_workers=max(1, len(bases)))
    try:
        futs = {pool.submit(_try_base, b): b for b in bases}
        for fut in as_completed(futs, timeout=timeout + 4):
            try:
                parsed, winner = fut.result()
                _HF_HOST_CACHE = winner
                return parsed, winner
            except Exception as e:
                last_err = e
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    raise RuntimeError(f"HuggingFace 检索暂不可用（huggingface.co 与镜像均连接失败：{last_err}）")


_HF_SORT_MAP: dict[str, str] = {
    "default": "trendingScore",
    "newest": "lastModified",
    "downloads": "downloads",
    "likes": "likes",
}


def search_huggingface(
    query: str = "",
    page: int = 1,
    page_size: int = 24,
    mirror: str = "https://huggingface.co",
    hw: dict[str, Any] | None = None,
    sort: str = "default",
    size_tier: str = "all",
    format_filter: str = "all",
    vendor: str = "all",
) -> dict[str, Any]:
    sort_key = (sort or "default").strip().lower()
    hf_sort = _HF_SORT_MAP.get(sort_key, "downloads")
    ff = (format_filter or "all").strip().lower()
    st = (size_tier or "all").strip().lower()
    vf = (vendor or "all").strip().lower()
    upstream_q = _build_upstream_query(query, format_filter=ff, vendor=vf, default_keyword="GGUF")

    p_num = max(page, 1)
    p_sz = min(max(page_size, 1), 36)
    needs_post = (st in SIZE_TIER_RANGES) or (ff in ("gguf", "apple", "moe")) or (vf not in ("", "all"))
    req_limit = min(100, p_num * (48 if needs_post else p_sz))

    params = urllib.parse.urlencode({
        "search": upstream_q,
        "sort": hf_sort,
        "direction": "-1",
        "limit": req_limit,
    })

    try:
        raw_models, active_base = _hf_fetch_json_parallel(f"/api/models?{params}", preferred=mirror, timeout=8)
    except Exception:
        if hf_sort != "downloads":
            params_fb = urllib.parse.urlencode({"search": upstream_q, "sort": "downloads", "direction": "-1", "limit": req_limit})
            raw_models, active_base = _hf_fetch_json_parallel(f"/api/models?{params_fb}", preferred=mirror, timeout=8)
        else:
            raise

    if not isinstance(raw_models, list):
        raise ValueError("Invalid Hugging Face search response")
    all_matched: list[dict[str, Any]] = []
    for m in raw_models:
        repo_id = m.get("id") or m.get("modelId") or ""
        if not repo_id:
            continue
        parts = repo_id.split("/", 1)
        owner = parts[0] if len(parts) == 2 else ""
        name = parts[1] if len(parts) == 2 else repo_id
        raw_tags = [str(t) for t in (m.get("tags") or []) if t]
        low_all = (repo_id + " " + " ".join(raw_tags)).lower()
        q_low = query.strip().lower()
        is_moe = guess_is_moe(repo_id, raw_tags)
        is_gguf = ("gguf" in low_all)
        is_apple_native = ("mlx" in low_all)
        if any(
            junk in low_all and junk not in q_low
            for junk in ("gongfa-", "megakernel-zoo", "comfyui", "-onnx", "/onnx", "eval-suite")
        ):
            continue
        pipe_tag = str(m.get("pipeline_tag") or "").lower()
        has_hf_weight_signal = (
            is_gguf
            or is_apple_native
            or any(k in low_all for k in ("safetensors", "pytorch", "transformers", "diffusers"))
            or pipe_tag in ("text-generation", "image-text-to-text", "conversational", "any-to-any")
        )
        if not has_hf_weight_signal:
            continue
        vendor_inferred = infer_model_vendor(repo_id)
        params_b = parse_params_b(repo_id, raw_tags)
        p_tier = classify_size_tier(params_b)
        p_label = format_params_label(params_b)
        raw_hf_av = m.get("avatarUrl") or (m.get("authorData", {}).get("avatarUrl") if isinstance(m.get("authorData"), dict) else "")
        avatar_url = resolve_official_avatar(repo_id, vendor_inferred, raw_hf_av if (raw_hf_av and "huggingface.co" not in str(raw_hf_av)) else "")
        if not avatar_url and raw_hf_av:
            avatar_url = _normalize_avatar_url(raw_hf_av)
        est_bytes = int(params_b * 0.58 * (1024 ** 3)) if params_b else 0
        fit_info = evaluate_model_fit(est_bytes, is_moe, repo_id, hw) if (hw and est_bytes > 0) else None
        row = {
            "repo_id": repo_id,
            "owner": owner,
            "name": name,
            "vendor": vendor_inferred,
            "avatar_url": avatar_url,
            "org_name": owner,
            "chinese_name": "",
            "description": m.get("pipeline_tag") or "",
            "downloads": int(m.get("downloads") or 0),
            "stars": int(m.get("likes") or 0),
            "license": "",
            "tags": _sanitize_public_tags(raw_tags),
            "updated_at": m.get("lastModified") or "",
            "source": "huggingface",
            "is_moe": is_moe,
            "is_gguf": is_gguf,
            "is_apple_native": is_apple_native,
            "params_b": params_b,
            "params_label": p_label,
            "size_tier": p_tier,
            "fit": fit_info,
            "web_url": f"{active_base}/{repo_id}",
        }
        if not _matches_hub_filters(row, size_tier=st, format_filter=ff, vendor=vf):
            continue
        all_matched.append(row)

    start_idx = (p_num - 1) * p_sz
    page_items = all_matched[start_idx : start_idx + p_sz]
    has_more = (len(all_matched) > start_idx + p_sz) or (len(raw_models) >= req_limit and req_limit < 100)
    return {
        "source": "huggingface",
        "query": query.strip(),
        "effective_query": upstream_q,
        "sort": sort_key,
        "size_tier": st,
        "format_filter": ff,
        "vendor": vf,
        "page": p_num,
        "total": len(all_matched),
        "has_more": has_more,
        "items": page_items,
        "host": active_base,
    }


def list_huggingface_files(repo_id: str, hw: dict[str, Any], mirror: str = "https://huggingface.co") -> dict[str, Any]:
    raw_files, active_base = _hf_fetch_json_parallel(
        f"/api/models/{repo_id}/tree/main?recursive=true",
        preferred=mirror,
        timeout=12,
    )

    is_moe = guess_is_moe(repo_id)
    files: list[dict[str, Any]] = []
    companion_files: list[dict[str, Any]] = []
    for f in raw_files:
        if f.get("type") != "file":
            continue
        path = f.get("path") or ""
        low = path.lower()
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        sha = (f.get("lfs") or {}).get("oid") or ""
        dl_url = f"{active_base}/{repo_id}/resolve/main/{urllib.parse.quote(path, safe='/')}"
        alt_urls = build_alternate_urls("huggingface", repo_id, path, primary_url=dl_url, mirror=mirror)
        if _is_companion_file(path) and "/" not in path:
            companion_files.append({
                "path": path,
                "name": path.split("/")[-1],
                "size_bytes": size,
                "sha256": sha,
                "format": "meta",
                "download_url": dl_url,
                "alternate_urls": alt_urls,
            })
            continue
        if not (low.endswith(".gguf") or low.endswith(".safetensors")):
            continue
        files.append({
            "path": path,
            "name": path.split("/")[-1],
            "size_bytes": size,
            "sha256": sha,
            "quant": parse_quant(path),
            "format": "gguf" if low.endswith(".gguf") else "safetensors",
            "download_url": dl_url,
            "alternate_urls": alt_urls,
            "fit": evaluate_model_fit(size, is_moe, f"{repo_id}/{path}", hw),
        })
    files = _model_weights(repo_id, files)
    files.sort(key=lambda x: (x["format"] != "gguf", x["size_bytes"]))
    return {"source": "huggingface", "repo_id": repo_id, "files": files, "companion_files": companion_files, "total_files": len(files)}
