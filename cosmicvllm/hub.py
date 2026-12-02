from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any

from .downloads import open_url_resilient
from .hardware import evaluate_model_fit

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) CosmicVLLM/2.9.0"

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
    r"(UD-?(?:IQ|Q)[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9_]+|Q[0-9]_[A-Z0-9_]+|MXFP4(?:_MOE)?|NVFP4|FP8|BF16|FP16|F16)",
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
    if any(k in low for k in ["moe", "a3b", "a22b", "flash-next", "deepseek-v4", "deepseek-v3", "deepseek-r1", "mixtral", "glm-5", "minimax-m"]):
        return True
    if tags and any("moe" in str(t).lower() for t in tags):
        return True
    return False


def pick_recommended_file(files: list[dict[str, Any]], hw: dict[str, Any], preferred_file: str = "") -> list[dict[str, Any]]:
    """Select the single best GGUF (or all shards of a sharded quant) to one-click download."""
    if not files:
        return []
    pref = (preferred_file or "").strip().lower()
    if pref:
        exact = [f for f in files if (f.get("name") or "").lower() == pref or pref in (f.get("path") or "").lower()]
        if exact:
            return exact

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

    # Group multi-part shards together by prefix + directory so we never download orphan shard 1/N
    groups: dict[str, list[dict[str, Any]]] = {}
    for f in candidates:
        name = f.get("name") or f.get("path", "").split("/")[-1]
        m = SHARD_PART_RE.match(name)
        key = m.group(1) if m else (f.get("path") or name)
        groups.setdefault(key, []).append(f)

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


def get_featured_models(hw: dict[str, Any]) -> list[dict[str, Any]]:
    """Hardware-neutral featured catalog with vendor brand icons and smart one-click recommendations."""
    is_apple = bool((hw or {}).get("is_apple_silicon"))
    apple_picks: list[dict[str, Any]] = [
        {
            "id": "mlx-community/Qwen3-4B-4bit",
            "title": "Qwen3-4B (苹果超频版 4-bit)",
            "vendor": "qwen",
            "source": "huggingface",
            "alt_modelscope_id": "mlx-community/Qwen3-4B-4bit",
            "category": "max_speed",
            "params": "4B · Apple 4-bit 专用格式",
            "recommended_file": "",
            "size_bytes": 2_450_000_000,
            "is_moe": False,
            "benchmark_note": "16G 统一内存 Mac 首选主力 · 配合 Cosmic 苹果超频引擎极速出字",
            "recommended_engine": "Cosmic 苹果超频引擎",
            "tags": ["Apple 专用", "4B 极速", "4-bit"],
        },
        {
            "id": "mlx-community/Qwen3-8B-4bit",
            "title": "Qwen3-8B (苹果超频版 4-bit)",
            "vendor": "qwen",
            "source": "huggingface",
            "alt_modelscope_id": "mlx-community/Qwen3-8B-4bit",
            "category": "max_speed",
            "params": "8B · Apple 4-bit 专用格式",
            "recommended_file": "",
            "size_bytes": 4_850_000_000,
            "is_moe": False,
            "benchmark_note": "全能代码与对话主力 · 16G/24G Mac 满血常驻运行",
            "recommended_engine": "Cosmic 苹果超频引擎",
            "tags": ["Apple 专用", "8B 全能", "4-bit"],
        },
        {
            "id": "mlx-community/Qwen3-30B-A3B-4bit",
            "title": "Qwen3-30B-A3B MoE (苹果超频版)",
            "vendor": "qwen",
            "source": "huggingface",
            "alt_modelscope_id": "mlx-community/Qwen3-30B-A3B-4bit",
            "category": "balanced",
            "params": "30B · 3B Active MoE · 4-bit",
            "recommended_file": "",
            "size_bytes": 17_200_000_000,
            "is_moe": True,
            "benchmark_note": "24G–48G Mac 旗舰 MoE 稀疏模型 · 投机解码极速出字",
            "recommended_engine": "Cosmic 苹果超频引擎",
            "tags": ["Apple 专用", "30B MoE", "4-bit"],
        },
        {
            "id": "mlx-community/DeepSeek-R1-Distill-Qwen-14B-4bit",
            "title": "DeepSeek-R1 14B (苹果超频版)",
            "vendor": "deepseek",
            "source": "huggingface",
            "alt_modelscope_id": "mlx-community/DeepSeek-R1-Distill-Qwen-14B-4bit",
            "category": "balanced",
            "params": "14B · 深度推理 · 4-bit",
            "recommended_file": "",
            "size_bytes": 8_350_000_000,
            "is_moe": False,
            "benchmark_note": "16G–32G Mac 深度推理优选 · 原生支持思考链与工具调用",
            "recommended_engine": "Cosmic 苹果超频引擎",
            "tags": ["Apple 专用", "深度思考", "14B"],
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
            "recommended_file": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
            "size_bytes": 22_853_663_008,
            "is_moe": True,
            "benchmark_note": "轻量稀疏专家架构 · 兼顾高吞吐与低显存占用",
            "recommended_engine": "Cosmic 极速狂飙模式",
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
            "recommended_engine": "Cosmic 超级压缩模式",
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
            "recommended_engine": "Cosmic 通用引擎",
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
            "recommended_engine": "压缩宇宙模式",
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
            "benchmark_note": "入门级极速本地推理主力 · 单卡 8G 以上显存或 16G Mac 即可满速运行",
            "recommended_engine": "Cosmic 通用引擎",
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
            "recommended_engine": "Cosmic 超级压缩模式",
            "tags": ["235B MoE", "GGUF", "超长上下文"],
        },
    ]
    for p in picks:
        p["avatar_url"] = resolve_official_avatar(p["id"], p.get("vendor", ""), p.get("avatar_url"))
        p["fit"] = evaluate_model_fit(p["size_bytes"], p["is_moe"], p["id"], hw)
    return picks


def search_modelscope(query: str, page: int = 1, page_size: int = 20, hw: dict[str, Any] | None = None) -> dict[str, Any]:
    url = "https://modelscope.cn/api/v1/dolphin/models"
    payload = {
        "PageSize": min(max(page_size, 1), 36),
        "PageNumber": max(page, 1),
        "SortBy": "Default",
        "Target": "",
        "SingleCriterion": [],
        "Criterion": [],
        "Name": query.strip() or "GGUF",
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
    raw_models = model_block.get("Models") or []
    total = int(model_block.get("TotalCount") or len(raw_models))

    items: list[dict[str, Any]] = []
    for m in raw_models:
        owner = m.get("Path") or ""
        name = m.get("Name") or ""
        repo_id = f"{owner}/{name}" if owner else name
        tags = [str(t) for t in (m.get("Tags") or []) if t]
        is_moe = guess_is_moe(repo_id + " " + str(m.get("Description") or ""), tags)
        org_obj = m.get("Organization") if isinstance(m.get("Organization"), dict) else {}
        vendor = infer_model_vendor(repo_id + " " + name)
        avatar_url = resolve_official_avatar(repo_id, vendor, org_obj.get("Avatar") or m.get("Avatar") or m.get("ModelLogo"))
        items.append({
            "repo_id": repo_id,
            "owner": owner,
            "name": name,
            "vendor": vendor,
            "avatar_url": avatar_url,
            "org_name": str(org_obj.get("FullName") or org_obj.get("Name") or owner),
            "chinese_name": m.get("ChineseName") or "",
            "description": (m.get("Description") or "")[:240],
            "downloads": int(m.get("Downloads") or 0),
            "stars": int(m.get("Stars") or 0),
            "license": m.get("License") or "",
            "tags": tags[:6],
            "updated_at": m.get("LastUpdatedTime") or 0,
            "source": "modelscope",
            "is_moe": is_moe,
            "is_gguf": "gguf" in repo_id.lower() or any("gguf" in t.lower() for t in tags),
            "web_url": f"https://modelscope.cn/models/{repo_id}",
        })
    return {"source": "modelscope", "query": payload["Name"], "page": page, "total": total, "items": items}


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
        if _is_companion_file(path) and "/" not in path:
            companion_files.append({
                "path": path,
                "name": f.get("Name") or path.split("/")[-1],
                "size_bytes": size,
                "sha256": f.get("Sha256") or "",
                "format": "meta",
                "download_url": dl_url,
            })
            continue
        if not (low.endswith(".gguf") or low.endswith(".safetensors")):
            continue
        if "mmproj" in low:
            continue
        files.append({
            "path": path,
            "name": f.get("Name") or path.split("/")[-1],
            "size_bytes": size,
            "sha256": f.get("Sha256") or "",
            "quant": parse_quant(path),
            "format": "gguf" if low.endswith(".gguf") else "safetensors",
            "download_url": dl_url,
            "fit": evaluate_model_fit(size, is_moe, f"{repo_id}/{path}", hw),
        })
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
    try:
        with open_url_resilient(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:
        # Graceful fallback when unauthenticated GitHub API hits 403 rate limit
        curated = [
            ("QwenLM/Qwen3", "QwenLM", "Qwen3", "qwen", "Qwen3 official open-weight series (Dense & MoE) with 256K+ context", 28500),
            ("deepseek-ai/DeepSeek-R1", "deepseek-ai", "DeepSeek-R1", "deepseek", "DeepSeek-R1 open reasoning MoE model", 92000),
            ("ggml-org/llama.cpp", "ggml-org", "llama.cpp", "llama", "LLM inference in C/C++ with CUDA & GGUF quantization", 85000),
            ("vllm-project/vllm", "vllm-project", "vllm", "generic", "High-throughput PagedAttention LLM serving engine", 56000),
            ("hiyouga/LLaMA-Factory", "hiyouga", "LLaMA-Factory", "llama", "Unified efficient fine-tuning of 100+ LLMs & VLMs", 52000),
            ("unslothai/unsloth", "unslothai", "unsloth", "qwen", "Fast fine-tuning & dynamic GGUF quantization for Qwen, DeepSeek, Llama", 44000),
        ]
        ql = q.lower()
        matched = [c for c in curated if ql in (c[0] + " " + c[4]).lower()] or curated
        fallback_items = [
            {
                "repo_id": rid,
                "owner": own,
                "name": nm,
                "vendor": vnd,
                "avatar_url": resolve_official_avatar(rid, vnd),
                "org_name": own,
                "chinese_name": "",
                "description": desc,
                "downloads": 0,
                "stars": st,
                "license": "Apache-2.0",
                "tags": ["GitHub", "OpenSource"],
                "updated_at": "",
                "source": "github",
                "is_moe": guess_is_moe(rid + " " + desc),
                "is_gguf": "gguf" in (rid + " " + desc).lower(),
                "web_url": f"https://github.com/{rid}",
            }
            for rid, own, nm, vnd, desc, st in matched
        ]
        return {
            "source": "github",
            "query": q,
            "page": page,
            "total": len(fallback_items),
            "items": fallback_items,
            "notice": f"GitHub 匿名检索暂时触发频控（{e}），已展示精选开源仓库；推荐使用 ModelScope 或 HuggingFace 极速检索权重。",
        }
    raw = data.get("items") or []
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
            "tags": topics,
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
    with urllib.request.urlopen(req, timeout=15) as resp:
        releases = json.loads(resp.read().decode("utf-8", errors="replace"))
    is_moe = guess_is_moe(repo_id)
    files: list[dict[str, Any]] = []
    for rel in releases if isinstance(releases, list) else []:
        for asset in rel.get("assets") or []:
            name = asset.get("name") or ""
            low = name.lower()
            if not (low.endswith(".gguf") or low.endswith(".safetensors") or low.endswith(".bin") or low.endswith(".zip") or low.endswith(".tar.gz")):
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
    for base in (_HF_HOST_CACHE, "https://hf-mirror.com", "https://huggingface.co", preferred):
        clean = (base or "").strip().rstrip("/")
        if clean and clean not in out:
            out.append(clean)
    return out


def _hf_fetch_json_parallel(path_and_query: str, preferred: str = "", timeout: int = 8) -> tuple[list[dict[str, Any]], str]:
    """Fetch JSON list from HuggingFace or hf-mirror using cached winner first, else parallel race.
    Ensures sub-second results both inside Mainland China (without VPN) and overseas/with VPN."""
    global _HF_HOST_CACHE
    from concurrent.futures import ThreadPoolExecutor, as_completed

    bases = _hf_candidate_bases(preferred)
    if _HF_HOST_CACHE and _HF_HOST_CACHE in bases:
        url = f"{_HF_HOST_CACHE}{path_and_query}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with open_url_resilient(req, timeout=min(timeout, 6)) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(parsed, list):
                return parsed, _HF_HOST_CACHE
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


def search_huggingface(query: str, page: int = 1, page_size: int = 20, mirror: str = "https://huggingface.co") -> dict[str, Any]:
    q = query.strip() or "GGUF"
    limit = min(max(page_size, 1), 36)
    params = urllib.parse.urlencode({
        "search": q,
        "sort": "downloads",
        "direction": "-1",
        "limit": limit,
    })

    raw_models, active_base = _hf_fetch_json_parallel(f"/api/models?{params}", preferred=mirror, timeout=8)

    items: list[dict[str, Any]] = []
    for m in raw_models:
        repo_id = m.get("id") or m.get("modelId") or ""
        if not repo_id:
            continue
        parts = repo_id.split("/", 1)
        owner = parts[0] if len(parts) == 2 else ""
        name = parts[1] if len(parts) == 2 else repo_id
        tags = [str(t) for t in (m.get("tags") or []) if t and not str(t).startswith("region:")][:6]
        is_moe = guess_is_moe(repo_id, tags)
        vendor = infer_model_vendor(repo_id)
        raw_hf_av = m.get("avatarUrl") or (m.get("authorData", {}).get("avatarUrl") if isinstance(m.get("authorData"), dict) else "")
        avatar_url = resolve_official_avatar(repo_id, vendor, raw_hf_av if (raw_hf_av and "huggingface.co" not in str(raw_hf_av)) else "")
        if not avatar_url and raw_hf_av:
            avatar_url = _normalize_avatar_url(raw_hf_av)
        items.append({
            "repo_id": repo_id,
            "owner": owner,
            "name": name,
            "vendor": vendor,
            "avatar_url": avatar_url,
            "org_name": owner,
            "chinese_name": "",
            "description": m.get("pipeline_tag") or "",
            "downloads": int(m.get("downloads") or 0),
            "stars": int(m.get("likes") or 0),
            "license": "",
            "tags": tags,
            "updated_at": m.get("lastModified") or "",
            "source": "huggingface",
            "is_moe": is_moe,
            "is_gguf": "gguf" in repo_id.lower() or any("gguf" in t.lower() for t in tags),
            "web_url": f"{active_base}/{repo_id}",
        })
    return {
        "source": "huggingface",
        "query": q,
        "page": page,
        "total": len(items),
        "items": items,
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
        if _is_companion_file(path) and "/" not in path:
            companion_files.append({
                "path": path,
                "name": path.split("/")[-1],
                "size_bytes": size,
                "sha256": sha,
                "format": "meta",
                "download_url": dl_url,
            })
            continue
        if not (low.endswith(".gguf") or low.endswith(".safetensors")):
            continue
        if "mmproj" in low:
            continue
        files.append({
            "path": path,
            "name": path.split("/")[-1],
            "size_bytes": size,
            "sha256": sha,
            "quant": parse_quant(path),
            "format": "gguf" if low.endswith(".gguf") else "safetensors",
            "download_url": dl_url,
            "fit": evaluate_model_fit(size, is_moe, f"{repo_id}/{path}", hw),
        })
    files.sort(key=lambda x: (x["format"] != "gguf", x["size_bytes"]))
    return {"source": "huggingface", "repo_id": repo_id, "files": files, "companion_files": companion_files, "total_files": len(files)}
