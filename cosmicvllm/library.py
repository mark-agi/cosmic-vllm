from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from .hardware import evaluate_model_fit
from .hub import guess_is_moe, infer_model_vendor, parse_quant

SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[Bb](?:[-_ ]?A(\d+(?:\.\d+)?)[Bb])?", re.IGNORECASE)


def _model_id(path: str) -> str:
    return hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode("utf-8")).hexdigest()[:12]


def _parse_params(name: str) -> str:
    low = name.lower()
    if "flash-next" in low:
        return "125B MoE"
    if "deepseek-v4.1" in low or "deepseekv4.1" in low or "dsv41" in low:
        return "500B MoE"
    m = PARAM_RE.search(name)
    if not m:
        return "未知参数"
    if m.group(2):
        return f"{m.group(1)}B-A{m.group(2)}B MoE"
    return f"{m.group(1)}B"


def _infer_max_context(name: str) -> int:
    low = name.lower()
    if any(k in low for k in ["qwen3.8", "qwen3.6", "qwen3.5", "flash-next", "1m"]):
        return 262144
    if any(k in low for k in ["qwen3", "qwen2.5", "deepseek", "llama-3", "llama3", "gemma-4", "gemma4", "glm-4", "glm-5", "minimax", "kimi"]):
        return 131072
    if any(k in low for k in ["mistral", "mixtral", "phi-4"]):
        return 65536
    return 65536


def scan_library(model_dirs: list[str], hw: dict[str, Any]) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for root in model_dirs:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("__pycache__", "node_modules")]
            if "config.json" in filenames and any(f.endswith(".safetensors") for f in filenames):
                folder_name = os.path.basename(dirpath)
                if "dflash" in folder_name.lower():
                    continue
                norm = os.path.normcase(os.path.abspath(dirpath))
                if norm not in seen_paths:
                    seen_paths.add(norm)
                    total_bytes = sum(
                        os.path.getsize(os.path.join(dirpath, f))
                        for f in filenames
                        if os.path.isfile(os.path.join(dirpath, f))
                    )
                    is_moe = guess_is_moe(folder_name)
                    fit = evaluate_model_fit(total_bytes, is_moe, folder_name + ".safetensors", hw)
                    models.append({
                        "id": _model_id(dirpath),
                        "name": folder_name,
                        "vendor": infer_model_vendor(folder_name),
                        "path": dirpath,
                        "format": "safetensors",
                        "quant": parse_quant(folder_name),
                        "params": _parse_params(folder_name),
                        "is_moe": is_moe,
                        "max_context": _infer_max_context(folder_name),
                        "size_bytes": total_bytes,
                        "size_gib": round(total_bytes / (1024 ** 3), 2),
                        "shards": sum(1 for f in filenames if f.endswith(".safetensors")),
                        "has_mtp": "mtp" in folder_name.lower(),
                        "compatible_engines": ["vllm", "cosmic_turbo"],
                        "fit": fit,
                    })
                continue

            shard_groups: dict[str, list[tuple[int, int, str]]] = {}
            singles: list[str] = []
            for fn in filenames:
                low = fn.lower()
                if not low.endswith(".gguf"):
                    continue
                if low.startswith("mmproj") or low.startswith("mtp-"):
                    continue
                if fn.endswith(".part"):
                    continue
                full = os.path.join(dirpath, fn)
                if os.path.exists(full + ".state.json"):
                    continue
                m = SHARD_RE.match(fn)
                if m:
                    prefix, idx, total_s = m.group(1), int(m.group(2)), int(m.group(3))
                    shard_groups.setdefault(prefix, []).append((idx, total_s, full))
                else:
                    singles.append(full)

            for prefix, group in shard_groups.items():
                group.sort(key=lambda x: x[0])
                first_path = group[0][2]
                norm = os.path.normcase(os.path.abspath(first_path))
                if norm in seen_paths:
                    continue
                seen_paths.add(norm)
                total_bytes = sum(os.path.getsize(x[2]) for x in group if os.path.isfile(x[2]))
                expected_shards = group[0][1]
                is_moe = guess_is_moe(prefix + " " + dirpath)
                low_name = prefix.lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"] if os.name != "nt" else ["cosmic_turbo", "cosmic_compress", "standard"]
                fit = evaluate_model_fit(total_bytes, is_moe, prefix, hw)
                models.append({
                    "id": _model_id(first_path),
                    "name": prefix,
                    "vendor": infer_model_vendor(prefix + " " + dirpath),
                    "path": first_path,
                    "folder": dirpath,
                    "format": "gguf",
                    "quant": parse_quant(prefix),
                    "params": _parse_params(prefix),
                    "is_moe": is_moe,
                    "max_context": _infer_max_context(prefix),
                    "size_bytes": total_bytes,
                    "size_gib": round(total_bytes / (1024 ** 3), 2),
                    "shards": len(group),
                    "complete_shards": len(group) == expected_shards,
                    "has_mtp": "mtp" in (prefix + dirpath).lower() or "flash-next" in low_name,
                    "compatible_engines": engines,
                    "fit": fit,
                })

            for full in singles:
                norm = os.path.normcase(os.path.abspath(full))
                if norm in seen_paths:
                    continue
                seen_paths.add(norm)
                fn = os.path.basename(full)
                stem = fn[:-5]
                size_bytes = os.path.getsize(full)
                is_moe = guess_is_moe(stem + " " + dirpath)
                low_name = (stem + " " + dirpath).lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"] if os.name != "nt" else ["cosmic_turbo", "cosmic_compress", "standard"]
                fit = evaluate_model_fit(size_bytes, is_moe, stem, hw)
                models.append({
                    "id": _model_id(full),
                    "name": stem,
                    "vendor": infer_model_vendor(stem + " " + dirpath),
                    "path": full,
                    "folder": dirpath,
                    "format": "gguf",
                    "quant": parse_quant(stem),
                    "params": _parse_params(stem),
                    "is_moe": is_moe,
                    "max_context": _infer_max_context(stem),
                    "size_bytes": size_bytes,
                    "size_gib": round(size_bytes / (1024 ** 3), 2),
                    "shards": 1,
                    "complete_shards": True,
                    "has_mtp": "mtp" in low_name,
                    "compatible_engines": engines,
                    "fit": fit,
                })

    for _m in models:
        _m["display_path"] = re.sub(
            r"freetoken-models|strata-models|ktransformers-models|freetoken|strata|ktransformers",
            "cosmic-models",
            _m["path"],
            flags=re.IGNORECASE,
        )
        if "folder" in _m and _m["folder"]:
            _m["folder"] = re.sub(
                r"freetoken-models|strata-models|ktransformers-models|freetoken|strata|ktransformers",
                "cosmic-models",
                _m["folder"],
                flags=re.IGNORECASE,
            )
    models.sort(key=lambda m: m["size_bytes"], reverse=True)
    return models
