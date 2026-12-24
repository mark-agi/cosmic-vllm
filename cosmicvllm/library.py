from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any

from .config import default_data_dir
from .gguf import (AUXILIARY_MESSAGE, DFLASH_MESSAGE, has_dflash_header, is_dflash_architecture,
                   is_gguf_sidecar, is_valid_gguf_file, read_gguf_metadata)
from .hardware import evaluate_model_fit
from .hub import guess_is_moe, infer_model_vendor, parse_quant, resolve_official_avatar

_INDEX_LOCK = threading.Lock()
_SKIP_DIR_NAMES: frozenset[str] = frozenset({
    "__pycache__", "node_modules", ".git", ".hg", ".svn", ".pytest_cache", ".mypy_cache",
    "venv", ".venv", "site-packages", "py-runtime", "dist", "build", "target",
    "$recycle.bin", "system volume information", "windows", "program files", "program files (x86)",
    "programdata", "perflogs", "recovery", "msocache", "appdata", "temp", "tmp",
    "proc", "sys", "dev", "run", "snap", "boot", "etc", "usr", "lib", "lib64", "bin", "sbin",
    "applications", "library", "system", "cores", "private",
})
_DRIVE_MODEL_HINTS: tuple[str, ...] = (
    "models", "model", "llm", "llms", "ai", "vllm", "cosmicvllm", "gguf",
    "huggingface", "modelscope", "ollama", "lmstudio", "lm-studio", "weights", "checkpoints",
)

SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[Bb](?:[-_ ]?A(\d+(?:\.\d+)?)[Bb])?", re.IGNORECASE)


def _read_folder_meta(dirpath: str) -> dict[str, Any]:
    meta_path = os.path.join(dirpath, ".cosmic_meta.json")
    if not os.path.isfile(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _lookup_avatar_and_repo(
    dirpath: str,
    filename: str,
    folder_meta: dict[str, Any],
    downloads_index: dict[str, dict[str, str]],
) -> tuple[str, str]:
    avatar_url = ""
    repo_id = ""
    files_map = folder_meta.get("files") if isinstance(folder_meta.get("files"), dict) else {}
    f_entry = files_map.get(filename) if isinstance(files_map.get(filename), dict) else {}
    avatar_url = str(f_entry.get("avatar_url") or folder_meta.get("avatar_url") or "").strip()
    repo_id = str(f_entry.get("repo_id") or folder_meta.get("repo_id") or "").strip()
    if not avatar_url or not repo_id:
        dl = downloads_index.get(filename.lower()) or downloads_index.get(os.path.basename(dirpath).lower()) or {}
        if not avatar_url:
            avatar_url = str(dl.get("avatar_url") or "").strip()
        if not repo_id:
            repo_id = str(dl.get("repo_id") or "").strip()
    return avatar_url, repo_id


def _model_id(path: str) -> str:
    return hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode("utf-8")).hexdigest()[:12]


def _parse_params(name: str) -> str:
    low = name.lower()
    if "flash-next" in low:
        return "125B MoE"
    if "deepseek-v4.1" in low or "deepseekv4.1" in low or "dsv41" in low:
        return "500B MoE"
    m_mul = re.search(r"(?<![a-z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])", name)
    m = PARAM_RE.search(name)
    if m and m.group(2):
        return f"{m.group(1)}B-A{m.group(2)}B MoE"
    if m_mul:
        # Check if an explicit total size (e.g. -12B in 2x6B-...-12B) also appears
        prod = round(float(m_mul.group(1)) * float(m_mul.group(2)), 1)
        all_b = [float(x.group(1)) for x in re.finditer(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])", name)]
        best = max(all_b + [prod]) if all_b else prod
        return f"{int(round(best))}B" if best >= 10 else f"{best:g}B"
    if not m:
        return "未知参数"
    return f"{m.group(1)}B"


def _read_safetensors_meta(dirpath: str) -> dict[str, Any]:
    cfg_path = os.path.join(dirpath, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    out: dict[str, Any] = {}
    try:
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        for key in ("max_position_embeddings", "max_sequence_length", "seq_length", "n_positions", "model_max_length"):
            val = data.get(key)
            if isinstance(val, (int, float)) and int(val) >= 2048:
                out["max_context"] = int(val)
                break
        text_cfg = data.get("text_config")
        if "max_context" not in out and isinstance(text_cfg, dict):
            for key in ("max_position_embeddings", "max_sequence_length", "seq_length"):
                val = text_cfg.get(key)
                if isinstance(val, (int, float)) and int(val) >= 2048:
                    out["max_context"] = int(val)
                    break
        q_cfg = data.get("quantization") or data.get("quantization_config")
        if isinstance(q_cfg, dict):
            bits = q_cfg.get("bits")
            if isinstance(bits, int) and bits in (2, 3, 4, 6, 8):
                out["mlx_bits"] = bits
            # MLX native config.json uses top-level "quantization": {"group_size": ..., "bits": ...}
            if isinstance(data.get("quantization"), dict) and "bits" in data["quantization"]:
                out["is_mlx"] = True
        for k in ("num_local_experts", "num_experts", "n_routed_experts"):
            ev = data.get(k) or (text_cfg.get(k) if isinstance(text_cfg, dict) else None)
            if isinstance(ev, int) and ev > 1:
                out["expert_count"] = ev
                break
        for k in ("num_experts_per_tok", "experts_per_token", "top_k", "num_selected_experts"):
            uv = data.get(k) or (text_cfg.get(k) if isinstance(text_cfg, dict) else None)
            if isinstance(uv, int) and uv >= 1:
                out["expert_used_count"] = uv
                break
        kvh = data.get("num_key_value_heads") or (text_cfg.get("num_key_value_heads") if isinstance(text_cfg, dict) else None)
        if isinstance(kvh, int) and kvh >= 1:
            out["kv_heads"] = kvh
        layers = data.get("num_hidden_layers") or (text_cfg.get("num_hidden_layers") if isinstance(text_cfg, dict) else None)
        if isinstance(layers, int) and layers > 0:
            out["block_count"] = layers
        mtype = str(data.get("model_type") or "").strip().lower()
        if mtype:
            out["architecture"] = mtype
    except Exception:
        pass
    return out


def _read_safetensors_max_context(dirpath: str) -> int:
    return int(_read_safetensors_meta(dirpath).get("max_context") or 0)


def _friendly_dir_name_and_repo(dirpath: str) -> tuple[str, str]:
    """Turn HF cache path .../models--mlx-community--Qwen3-4B-4bit/snapshots/<sha> into clean (Qwen3-4B-4bit, mlx-community/Qwen3-4B-4bit)."""
    norm = os.path.abspath(dirpath).replace("\\", "/")
    m = re.search(r"/models--([^/]+)/snapshots/[^/]+$", norm)
    if m:
        raw_slug = m.group(1)
        parts = raw_slug.split("--", 1)
        if len(parts) == 2:
            return parts[1], f"{parts[0]}/{parts[1]}"
        return raw_slug, raw_slug
    return os.path.basename(dirpath), ""


def _infer_max_context(name: str, gguf_meta: dict[str, Any] | None = None, safetensors_ctx: int = 0) -> int:
    if gguf_meta and int(gguf_meta.get("native_context_length") or 0) >= 2048:
        return int(gguf_meta["native_context_length"])
    if safetensors_ctx >= 2048:
        return int(safetensors_ctx)
    low = name.lower()
    if "10m" in low or "llama-4-scout" in low:
        return 10_485_760
    if "1m" in low or "1000k" in low:
        return 1_048_576
    if any(k in low for k in ["qwen3.8", "qwen3.6", "qwen3.5", "flash-next"]):
        return 262144
    if any(k in low for k in ["qwen3", "qwen2.5", "deepseek", "llama-3", "llama3", "gemma-4", "gemma4", "glm-4", "glm-5", "minimax", "kimi"]):
        return 131072
    if any(k in low for k in ["mistral", "mixtral", "phi-4"]):
        return 65536
    return 65536


def _completed_sizes(tasks: list[dict[str, Any]] | None) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for t in (tasks or []):
        if t.get("status") == "completed" and t.get("dest_path") and t.get("total_bytes"):
            sizes.setdefault(os.path.normcase(os.path.abspath(t["dest_path"])), int(t["total_bytes"]))
    return sizes


def _incomplete_download_paths(tasks: list[dict[str, Any]] | None) -> set[str]:
    incomplete: set[str] = set()
    for t in (tasks or []):
        if t.get("status") in ("queued", "downloading", "verifying", "paused", "failed", "cancelled"):
            dp = t.get("dest_path")
            if dp:
                incomplete.add(os.path.normcase(os.path.abspath(str(dp))))
    return incomplete


def _gguf_shard_verified(path: str, completed_sizes: dict[str, int], incomplete_paths: set[str]) -> bool:
    norm = os.path.normcase(os.path.abspath(path))
    if norm in incomplete_paths:
        return False
    if os.path.exists(path + ".part") or os.path.exists(path + ".state.json"):
        return False
    if not os.path.isfile(path):
        return False
    expected = completed_sizes.get(norm)
    try:
        if expected and os.path.getsize(path) != expected:
            return False
    except OSError:
        return False
    if not is_valid_gguf_file(path):
        return False
    return _ista_member_ok(path)


def _safetensors_dir_complete(
    dirpath: str,
    filenames: list[str],
    completed_sizes: dict[str, int],
    incomplete_paths: set[str],
) -> bool:
    if any(fn.endswith(".part") or fn.endswith(".state.json") for fn in filenames):
        return False
    norm_dir = os.path.normcase(os.path.abspath(dirpath))
    for inc in incomplete_paths:
        if os.path.normcase(os.path.dirname(inc)) == norm_dir:
            return False
    st_files = [fn for fn in filenames if fn.endswith(".safetensors")]
    if not st_files:
        return False
    for fn in st_files:
        fp = os.path.join(dirpath, fn)
        if not os.path.isfile(fp):
            return False
        try:
            sz = os.path.getsize(fp)
        except OSError:
            return False
        if sz <= 0:
            return False
        expected = completed_sizes.get(os.path.normcase(os.path.abspath(fp)))
        if expected and sz != expected:
            return False
    idx_path = os.path.join(dirpath, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        try:
            idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8-sig"))
            wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
            if isinstance(wmap, dict) and wmap:
                for shard_rel in set(str(v) for v in wmap.values() if v):
                    sp = os.path.join(dirpath, shard_rel)
                    if not os.path.isfile(sp):
                        return False
                    sz = os.path.getsize(sp)
                    if sz <= 0:
                        return False
                    expected = completed_sizes.get(os.path.normcase(os.path.abspath(sp)))
                    if expected and sz != expected:
                        return False
        except Exception:
            return False
    return True


# Legacy ISTA imports may have no download history. Never trust just the
# filenames of a split model. Full SHA-256 verification stays in downloads.
_ISTA_MAIN_BYTES = {
    "IQ2_S": 13386391840,
    "Q3_K_XXS": 14460526880,
    "Q2_K_XL": 14462927136,
    "IQ3_XXS": 15537914144,
    "IQ3_S": 16613949728,
    "Q3_K": 16614736160,
    "Q3_K_XL": 18772705568,
    "Q4_K_S": 20924383520
}
_ISTA_TABLE_BYTES = (21_760_487_616, 40_960_917_696)
_ISTA_PART = re.compile(r"Qwen4-35B-A3B-GSQ-RCO-([A-Z0-9_]+)-0000([12])-of-00002[.]gguf", re.I)


def _ista_member_ok(path: str) -> bool:
    match = _ISTA_PART.fullmatch(os.path.basename(path))
    if not match:
        return True
    main_size = _ISTA_MAIN_BYTES.get(match[1].upper())
    sizes = (main_size,) if match[2] == "1" else _ISTA_TABLE_BYTES
    try:
        with open(path, "rb") as src:
            if main_size and os.fstat(src.fileno()).st_size not in sizes:
                return False
            header = src.read(24)
            return (len(header) == 24 and header[:4] == b"GGUF"
                    and int.from_bytes(header[4:8], "little") in (2, 3)
                    and int.from_bytes(header[8:16], "little") > 0)
    except OSError:
        return False


def check_ista_launch(path: str) -> None:
    # A shard can be truncated or replaced between scanning and launch.
    match = _ISTA_PART.fullmatch(os.path.basename(path))
    if not match:
        return
    for number in ("1", "2"):
        part = path[:-len(match[0])] + match[0][:match.start(2)] + number + match[0][match.end(2):]
        if os.path.exists(part + ".state.json") or not _ista_member_ok(part):
            raise ValueError(f"第 {number}/2 片缺失、大小或文件头不符，请在「模型库」点「修复分片」。")


def check_model_launch(model: dict[str, Any]) -> None:
    """Check the selected file and split members again before reusing or launching an engine."""
    path = str(model.get("path") or "")
    if is_dflash_architecture(model.get("architecture", "")) or has_dflash_header(path, fresh=True):
        raise ValueError(DFLASH_MESSAGE)
    if is_gguf_sidecar(path):
        raise ValueError(AUXILIARY_MESSAGE)
    check_ista_launch(path)
    shard = SHARD_RE.fullmatch(os.path.basename(path))
    if shard and os.path.isfile(path):
        # Check actual siblings, not a potentially enormous count supplied by the filename.
        with os.scandir(os.path.dirname(path) or ".") as siblings:
            for entry in siblings:
                if entry.name == shard[0]:
                    continue
                part = SHARD_RE.fullmatch(entry.name)
                if (part and part[1] == shard[1] and part[3] == shard[3]
                        and has_dflash_header(entry.path, fresh=True)):
                    raise ValueError(DFLASH_MESSAGE)


def _is_model_candidate(path: str, sizes: dict[str, int]) -> bool:
    if is_gguf_sidecar(path) or os.path.exists(path + ".state.json"):
        return False
    # Older clients published short transfers using the advertised byte count.
    expected = sizes.get(os.path.normcase(os.path.abspath(path)))
    try:
        return (os.path.isfile(path) and (not expected or os.path.getsize(path) == expected)
                and not has_dflash_header(path))
    except OSError:
        return False


def scan_library(
    model_dirs: list[str],
    hw: dict[str, Any],
    downloads_tasks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    downloads_index: dict[str, dict[str, str]] = {}
    completed_sizes = _completed_sizes(downloads_tasks)
    incomplete_paths = _incomplete_download_paths(downloads_tasks)
    for t in (downloads_tasks or []):
        fn = str(t.get("filename") or "").strip().lower()
        repo = str(t.get("repo_id") or "").strip()
        av = str(t.get("avatar_url") or "").strip()
        if fn and (av or repo):
            downloads_index[fn] = {"avatar_url": av, "repo_id": repo}
        if repo:
            folder_key = repo.split("/")[-1].lower()
            if folder_key and (av or repo) and folder_key not in downloads_index:
                downloads_index[folder_key] = {"avatar_url": av, "repo_id": repo}

    for root in model_dirs:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("__pycache__", "node_modules")]
            folder_meta = _read_folder_meta(dirpath)
            if "config.json" in filenames and any(f.endswith(".safetensors") for f in filenames):
                folder_name, hf_repo_guess = _friendly_dir_name_and_repo(dirpath)
                if "dflash" in folder_name.lower() or "draft" in folder_name.lower():
                    continue
                norm = os.path.normcase(os.path.abspath(dirpath))
                if norm not in seen_paths:
                    seen_paths.add(norm)
                    total_bytes = sum(
                        os.path.getsize(os.path.join(dirpath, f))
                        for f in filenames
                        if os.path.isfile(os.path.join(dirpath, f))
                    )
                    st_meta = _read_safetensors_meta(dirpath)
                    is_moe = bool(int(st_meta.get("expert_count") or 0) > 1) or guess_is_moe(folder_name + " " + hf_repo_guess)
                    is_mlx = bool(
                        st_meta.get("is_mlx")
                        or "mlx" in (folder_name + " " + hf_repo_guess + " " + dirpath).lower()
                        or re.search(r"-(?:2|3|4|6|8)bit\b", folder_name.lower())
                    )
                    fmt = "mlx" if is_mlx else "safetensors"
                    fit = evaluate_model_fit(total_bytes, is_moe, folder_name + ("-mlx" if is_mlx else ".safetensors"), hw)
                    avatar_url, repo_id = _lookup_avatar_and_repo(dirpath, folder_name, folder_meta, downloads_index)
                    if not repo_id and hf_repo_guess:
                        repo_id = hf_repo_guess
                    vendor = infer_model_vendor(folder_name + " " + repo_id)
                    avatar_url = resolve_official_avatar(repo_id or folder_name, vendor, avatar_url)
                    st_ctx = int(st_meta.get("max_context") or 0)
                    quant_label = f"苹果 {st_meta['mlx_bits']}-bit 架构" if st_meta.get("mlx_bits") else ("苹果统一架构" if is_mlx else parse_quant(folder_name))
                    is_mac = platform.system().lower() == "darwin"
                    compat = ["cosmic_turbo"] if is_mac else ["vllm", "cosmic_turbo"]
                    models.append({
                        "id": _model_id(dirpath),
                        "name": folder_name,
                        "vendor": vendor,
                        "avatar_url": avatar_url,
                        "repo_id": repo_id,
                        "path": dirpath,
                        "format": fmt,
                        "quant": quant_label,
                        "params": _parse_params(folder_name),
                        "is_moe": is_moe,
                        "architecture": st_meta.get("architecture", ""),
                        "block_count": st_meta.get("block_count"),
                        "expert_count": st_meta.get("expert_count"),
                        "expert_used_count": st_meta.get("expert_used_count"),
                        "kv_heads": st_meta.get("kv_heads"),
                        "mlx_bits": st_meta.get("mlx_bits"),
                        "max_context": _infer_max_context(folder_name, safetensors_ctx=st_ctx),
                        "size_bytes": total_bytes,
                        "size_gib": round(total_bytes / (1024 ** 3), 2),
                        "shards": sum(1 for f in filenames if f.endswith(".safetensors")),
                        "complete_shards": _safetensors_dir_complete(dirpath, filenames, completed_sizes, incomplete_paths),
                        "has_mtp": "mtp" in folder_name.lower(),
                        "compatible_engines": compat,
                        "fit": fit,
                    })
                continue

            shard_groups: dict[str, list[tuple[int, int, str]]] = {}
            singles: list[str] = []
            hyper_files: list[str] = []
            for fn in filenames:
                low = fn.lower()
                if low.endswith(".ninfer") and not fn.endswith(".part"):
                    full_h = os.path.join(dirpath, fn)
                    if not os.path.exists(full_h + ".state.json"):
                        hyper_files.append(full_h)
                    continue
                if not low.endswith(".gguf"):
                    continue
                full = os.path.join(dirpath, fn)
                if not _is_model_candidate(full, completed_sizes):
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
                gmeta = read_gguf_metadata(first_path)
                is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(prefix + " " + dirpath)
                low_name = prefix.lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"]
                fit = evaluate_model_fit(total_bytes, is_moe, prefix, hw)
                avatar_url, repo_id = _lookup_avatar_and_repo(dirpath, os.path.basename(first_path), folder_meta, downloads_index)
                vendor = infer_model_vendor(prefix + " " + dirpath + " " + repo_id)
                avatar_url = resolve_official_avatar(repo_id or prefix, vendor, avatar_url)
                models.append({
                    "id": _model_id(first_path),
                    "name": prefix,
                    "vendor": vendor,
                    "avatar_url": avatar_url,
                    "repo_id": repo_id,
                    "path": first_path,
                    "folder": dirpath,
                    "format": "gguf",
                    "quant": parse_quant(prefix),
                    "params": _parse_params(prefix),
                    "is_moe": is_moe,
                    "architecture": gmeta.get("architecture", ""),
                    "block_count": gmeta.get("block_count"),
                    "expert_count": gmeta.get("expert_count"),
                    "expert_used_count": gmeta.get("expert_used_count"),
                    "kv_heads": gmeta.get("kv_heads"),
                    "is_hybrid_ssm": bool(gmeta.get("is_hybrid_ssm")),
                    "max_context": _infer_max_context(prefix, gmeta),
                    "size_bytes": total_bytes,
                    "size_gib": round(total_bytes / (1024 ** 3), 2),
                    "shards": len(group),
                    "complete_shards": len(group) == expected_shards and all(
                        index == pos and count == expected_shards
                        and _gguf_shard_verified(member, completed_sizes, incomplete_paths)
                        for pos, (index, count, member) in enumerate(group, 1)
                    ),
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
                gmeta = read_gguf_metadata(full)
                is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(stem + " " + dirpath)
                low_name = (stem + " " + dirpath).lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"]
                fit = evaluate_model_fit(size_bytes, is_moe, stem, hw)
                avatar_url, repo_id = _lookup_avatar_and_repo(dirpath, fn, folder_meta, downloads_index)
                vendor = infer_model_vendor(stem + " " + dirpath + " " + repo_id)
                avatar_url = resolve_official_avatar(repo_id or stem, vendor, avatar_url)
                models.append({
                    "id": _model_id(full),
                    "name": stem,
                    "vendor": vendor,
                    "avatar_url": avatar_url,
                    "repo_id": repo_id,
                    "path": full,
                    "folder": dirpath,
                    "format": "gguf",
                    "quant": parse_quant(stem),
                    "params": _parse_params(stem),
                    "is_moe": is_moe,
                    "architecture": gmeta.get("architecture", ""),
                    "block_count": gmeta.get("block_count"),
                    "expert_count": gmeta.get("expert_count"),
                    "expert_used_count": gmeta.get("expert_used_count"),
                    "kv_heads": gmeta.get("kv_heads"),
                    "is_hybrid_ssm": bool(gmeta.get("is_hybrid_ssm")),
                    "max_context": _infer_max_context(stem, gmeta),
                    "size_bytes": size_bytes,
                    "size_gib": round(size_bytes / (1024 ** 3), 2),
                    "shards": 1,
                    "complete_shards": _gguf_shard_verified(full, completed_sizes, incomplete_paths),
                    "has_mtp": "mtp" in low_name,
                    "compatible_engines": engines,
                    "fit": fit,
                })

            for full_h in hyper_files:
                norm_h = os.path.normcase(os.path.abspath(full_h))
                if norm_h in seen_paths:
                    continue
                seen_paths.add(norm_h)
                fn_h = os.path.basename(full_h)
                stem_h = fn_h[:-7]
                # Sum multi-part companion files (e.g. model.ninfer + model.ninfer.part001)
                part_files = [
                    os.path.join(dirpath, f)
                    for f in filenames
                    if f.startswith(fn_h + ".") and not f.endswith(".state.json")
                ]
                size_bytes_h = os.path.getsize(full_h) + sum(
                    os.path.getsize(pf) for pf in part_files if os.path.isfile(pf)
                )
                is_moe_h = guess_is_moe(stem_h + " " + dirpath)
                avatar_url_h, repo_id_h = _lookup_avatar_and_repo(dirpath, fn_h, folder_meta, downloads_index)
                vendor_h = infer_model_vendor(stem_h + " " + dirpath + " " + repo_id_h)
                avatar_url_h = resolve_official_avatar(repo_id_h or stem_h, vendor_h, avatar_url_h)
                quant_h = parse_quant(stem_h)
                if quant_h == "AUTO":
                    quant_h = "NVFP4" if "nvfp4" in stem_h.lower() else "GROUPWISE-INT"
                fit_h = evaluate_model_fit(size_bytes_h, is_moe_h, stem_h, hw)
                models.append({
                    "id": _model_id(full_h),
                    "name": stem_h,
                    "vendor": vendor_h,
                    "avatar_url": avatar_url_h,
                    "repo_id": repo_id_h,
                    "path": full_h,
                    "folder": dirpath,
                    "format": "ninfer",
                    "quant": quant_h,
                    "params": _parse_params(stem_h),
                    "is_moe": is_moe_h,
                    "architecture": "cosmic_hyper",
                    "block_count": None,
                    "expert_count": None,
                    "expert_used_count": None,
                    "kv_heads": None,
                    "is_hybrid_ssm": False,
                    "max_context": _infer_max_context(stem_h),
                    "size_bytes": size_bytes_h,
                    "size_gib": round(size_bytes_h / (1024 ** 3), 2),
                    "shards": 1 + len(part_files),
                    "complete_shards": True,
                    "has_mtp": True,
                    "compatible_engines": ["cosmic_hyper"],
                    "fit": fit_h,
                })

    for _m in models:
        _m["display_path"] = re.sub(
            r"freetoken-models|strata-models|ktransformers-models|ninfer-models|freetoken|strata|ktransformers|ninfer",
            "cosmic-models",
            _m["path"],
            flags=re.IGNORECASE,
        )
        if "folder" in _m and _m["folder"]:
            _m["folder"] = re.sub(
                r"freetoken-models|strata-models|ktransformers-models|ninfer-models|freetoken|strata|ktransformers|ninfer",
                "cosmic-models",
                _m["folder"],
                flags=re.IGNORECASE,
            )
    models.sort(key=lambda m: m["size_bytes"], reverse=True)
    return models


def default_library_index_path(data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / "library_index.json"


def _empty_index() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": 0.0,
        "last_machine_scan_at": 0.0,
        "extra_dirs": [],
        "extra_paths": [],
        "models": [],
    }


def load_library_index(index_path: Path | None = None) -> dict[str, Any]:
    p = index_path or default_library_index_path()
    with _INDEX_LOCK:
        if not p.is_file():
            return _empty_index()
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                return _empty_index()
            base = _empty_index()
            base["updated_at"] = float(raw.get("updated_at") or 0.0)
            base["last_machine_scan_at"] = float(raw.get("last_machine_scan_at") or 0.0)
            base["extra_dirs"] = [str(x) for x in (raw.get("extra_dirs") or []) if isinstance(x, str) and x.strip()]
            base["extra_paths"] = [str(x) for x in (raw.get("extra_paths") or []) if isinstance(x, str) and x.strip()]
            base["models"] = [m for m in (raw.get("models") or []) if isinstance(m, dict) and m.get("path")]
            return base
        except Exception:
            return _empty_index()


def save_library_index(index_path: Path | None, payload: dict[str, Any]) -> None:
    p = index_path or default_library_index_path()
    with _INDEX_LOCK:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            data = dict(payload)
            data["version"] = 1
            data["updated_at"] = time.time()
            tmp = p.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
        except OSError:
            pass


def discover_standard_cache_dirs() -> tuple[list[str], list[str]]:
    """Return (standard_model_dirs, ollama_roots) that currently exist on this machine."""
    home = Path.home()
    model_cands: list[Path] = [
        home / ".cache" / "huggingface" / "hub",
        home / ".cache" / "modelscope" / "hub",
        home / ".lmstudio" / "models",
        home / ".cache" / "lm-studio" / "models",
    ]
    for env_k, sub in (
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", "hub"),
        ("MODELSCOPE_CACHE", "hub"),
        ("MODELSCOPE_CACHE", ""),
    ):
        v = (os.environ.get(env_k) or "").strip()
        if v:
            model_cands.append(Path(v) / sub if sub else Path(v))
    if os.name == "nt":
        up = os.environ.get("USERPROFILE")
        if up:
            model_cands.extend([
                Path(up) / ".cache" / "huggingface" / "hub",
                Path(up) / ".cache" / "modelscope" / "hub",
                Path(up) / ".lmstudio" / "models",
            ])

    ollama_cands: list[Path] = [home / ".ollama" / "models"]
    if os.environ.get("OLLAMA_MODELS"):
        ollama_cands.insert(0, Path(os.environ["OLLAMA_MODELS"]))
    if os.name == "nt" and os.environ.get("USERPROFILE"):
        ollama_cands.append(Path(os.environ["USERPROFILE"]) / ".ollama" / "models")
    else:
        ollama_cands.extend([Path("/usr/share/ollama/.ollama/models"), Path("/var/lib/ollama/.ollama/models")])

    std_dirs: list[str] = []
    seen_s: set[str] = set()
    for p in model_cands:
        s = str(p)
        norm = os.path.normcase(os.path.abspath(s))
        if p.is_dir() and norm not in seen_s:
            seen_s.add(norm)
            std_dirs.append(s)

    ollama_dirs: list[str] = []
    seen_o: set[str] = set()
    for p in ollama_cands:
        s = str(p)
        norm = os.path.normcase(os.path.abspath(s))
        if p.is_dir() and norm not in seen_o:
            seen_o.add(norm)
            ollama_dirs.append(s)
    return std_dirs, ollama_dirs


def _is_gguf_file_magic(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def _scan_ollama_models(ollama_roots: list[str], hw: dict[str, Any], seen_paths: set[str]) -> list[dict[str, Any]]:
    """Discover Ollama downloaded GGUF blobs via manifests/ without requiring a .gguf filename suffix."""
    found: list[dict[str, Any]] = []
    for root in ollama_roots:
        manifests_dir = os.path.join(root, "manifests")
        blobs_dir = os.path.join(root, "blobs")
        if not (os.path.isdir(manifests_dir) and os.path.isdir(blobs_dir)):
            continue
        for dirpath, _dirnames, filenames in os.walk(manifests_dir):
            for fn in filenames:
                if fn.startswith("."):
                    continue
                mpath = os.path.join(dirpath, fn)
                try:
                    with open(mpath, "r", encoding="utf-8", errors="ignore") as fh:
                        manifest = json.load(fh)
                    if not isinstance(manifest, dict):
                        continue
                    layers = manifest.get("layers") or []
                    model_layer = next(
                        (
                            ly for ly in layers
                            if isinstance(ly, dict)
                            and "image.model" in str(ly.get("mediaType") or "").lower()
                            and str(ly.get("digest") or "").startswith("sha256:")
                        ),
                        None,
                    )
                    if not model_layer:
                        continue
                    digest = str(model_layer["digest"]).replace(":", "-")
                    blob_path = os.path.join(blobs_dir, digest)
                    if not os.path.isfile(blob_path):
                        continue
                    norm = os.path.normcase(os.path.abspath(blob_path))
                    if norm in seen_paths or not _is_gguf_file_magic(blob_path):
                        continue
                    seen_paths.add(norm)
                    model_name = os.path.basename(dirpath)
                    tag = fn
                    display = f"{model_name}:{tag} (Ollama)" if tag and tag != "latest" else f"{model_name} (Ollama)"
                    size_bytes = os.path.getsize(blob_path)
                    gmeta = read_gguf_metadata(blob_path)
                    if is_dflash_architecture(gmeta.get("architecture", "")):
                        continue
                    is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(display)
                    vendor = infer_model_vendor(display)
                    found.append({
                        "id": _model_id(blob_path),
                        "name": display,
                        "vendor": vendor,
                        "avatar_url": resolve_official_avatar(display, vendor, ""),
                        "repo_id": f"ollama/{model_name}:{tag}",
                        "path": blob_path,
                        "display_path": blob_path,
                        "folder": blobs_dir,
                        "source_tag": "ollama",
                        "format": "gguf",
                        "quant": parse_quant(f"{model_name}-{tag}"),
                        "params": _parse_params(f"{model_name}-{tag}"),
                        "is_moe": is_moe,
                        "architecture": gmeta.get("architecture", ""),
                        "block_count": gmeta.get("block_count"),
                        "expert_count": gmeta.get("expert_count"),
                        "expert_used_count": gmeta.get("expert_used_count"),
                        "kv_heads": gmeta.get("kv_heads"),
                        "is_hybrid_ssm": bool(gmeta.get("is_hybrid_ssm")),
                        "max_context": _infer_max_context(display, gmeta),
                        "size_bytes": size_bytes,
                        "size_gib": round(size_bytes / (1024 ** 3), 2),
                        "shards": 1,
                        "complete_shards": True,
                        "has_mtp": False,
                        "compatible_engines": ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"],
                        "fit": evaluate_model_fit(size_bytes, is_moe, display, hw),
                    })
                except Exception:
                    continue
    return found


def _scan_explicit_model_file(
    path: str, hw: dict[str, Any], seen_paths: set[str], completed_sizes: dict[str, int],
) -> dict[str, Any] | None:
    if path.lower().endswith(".part") or not _is_model_candidate(path, completed_sizes):
        return None
    fn = os.path.basename(path)
    dirpath = os.path.dirname(path)
    shard = SHARD_RE.fullmatch(fn)
    shards = 1
    if shard:
        # A cached path or manually imported last shard must not bypass group validation.
        stem = shard[1]
        shards = int(shard[3])
        if not 1 <= int(shard[2]) <= shards:
            return None
        path = os.path.join(dirpath, f"{stem}-00001-of-{shards:05d}{fn[-5:]}")
    norm = os.path.normcase(os.path.abspath(path))
    if norm in seen_paths:
        return None
    if path.lower().endswith(".gguf") or _is_gguf_file_magic(path):
        if shard:
            size_bytes = 0
            for n in range(1, shards + 1):
                member = os.path.join(dirpath, f"{stem}-{n:05d}-of-{shards:05d}{fn[-5:]}")
                if not _is_model_candidate(member, completed_sizes) or not _gguf_shard_verified(member, completed_sizes, set()):
                    return None
                size_bytes += os.path.getsize(member)
        else:
            stem = fn[:-5] if fn.lower().endswith(".gguf") else fn
            size_bytes = os.path.getsize(path)
            if os.path.exists(path + ".part") or not is_valid_gguf_file(path):
                return None
        seen_paths.add(norm)
        gmeta = read_gguf_metadata(path)
        is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(stem + " " + dirpath)
        vendor = infer_model_vendor(stem + " " + dirpath)
        return {
            "id": _model_id(path),
            "name": stem,
            "vendor": vendor,
            "avatar_url": resolve_official_avatar(stem, vendor, ""),
            "repo_id": "",
            "path": path,
            "display_path": path,
            "folder": dirpath,
            "format": "gguf",
            "quant": parse_quant(stem),
            "params": _parse_params(stem),
            "is_moe": is_moe,
            "architecture": gmeta.get("architecture", ""),
            "block_count": gmeta.get("block_count"),
            "expert_count": gmeta.get("expert_count"),
            "expert_used_count": gmeta.get("expert_used_count"),
            "kv_heads": gmeta.get("kv_heads"),
            "is_hybrid_ssm": bool(gmeta.get("is_hybrid_ssm")),
            "max_context": _infer_max_context(stem, gmeta),
            "size_bytes": size_bytes,
            "size_gib": round(size_bytes / (1024 ** 3), 2),
            "shards": shards,
            "complete_shards": True,
            "has_mtp": "mtp" in stem.lower(),
            "compatible_engines": ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"],
            "fit": evaluate_model_fit(size_bytes, is_moe, stem, hw),
        }
    return None


def scan_library_with_index(
    model_dirs: list[str],
    hw: dict[str, Any],
    downloads_tasks: list[dict[str, Any]] | None = None,
    *,
    index_path: Path | None = None,
    include_standard_caches: bool = True,
) -> dict[str, Any]:
    """Scan configured dirs + persisted library_index.json paths + standard caches, and persist durably."""
    idx_path = index_path or default_library_index_path()
    idx = load_library_index(idx_path)

    scan_dirs: list[str] = []
    seen_dirs: set[str] = set()

    def _add_dir(d: str) -> None:
        if not d or not os.path.isdir(d):
            return
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen_dirs:
            seen_dirs.add(norm)
            scan_dirs.append(d)

    for d in model_dirs:
        _add_dir(d)
    for d in idx.get("extra_dirs") or []:
        _add_dir(d)

    # Also auto-include parent directories of any completed downloads so downloaded models never vanish
    for t in (downloads_tasks or []):
        if t.get("status") == "completed" and t.get("dest_path"):
            dp = str(t["dest_path"])
            if os.path.isfile(dp):
                _add_dir(os.path.dirname(dp))
            elif os.path.isdir(dp):
                _add_dir(dp)

    ollama_roots: list[str] = []
    if include_standard_caches:
        std_dirs, std_ollama = discover_standard_cache_dirs()
        for d in std_dirs:
            _add_dir(d)
        ollama_roots.extend(std_ollama)

    # Any configured/persisted directory containing Ollama's manifests+blobs layout is scanned too
    for d in scan_dirs:
        if os.path.isdir(os.path.join(d, "manifests")) and os.path.isdir(os.path.join(d, "blobs")):
            if d not in ollama_roots:
                ollama_roots.append(d)

    models = scan_library(scan_dirs, hw, downloads_tasks)
    seen_paths = {os.path.normcase(os.path.abspath(m["path"])) for m in models}

    # Include Ollama blobs discovered via manifests
    if ollama_roots:
        models.extend(_scan_ollama_models(ollama_roots, hw, seen_paths))

    # Reload any explicitly persisted model files/dirs outside scan_dirs
    completed_sizes = _completed_sizes(downloads_tasks)
    valid_extra_paths: list[str] = []
    for p in idx.get("extra_paths") or []:
        if not p or not os.path.exists(p):
            continue
        valid_extra_paths.append(p)
        norm = os.path.normcase(os.path.abspath(p))
        if norm in seen_paths:
            continue
        if os.path.isdir(p):
            sub = scan_library([p], hw, downloads_tasks)
            for m in sub:
                mn = os.path.normcase(os.path.abspath(m["path"]))
                if mn not in seen_paths:
                    seen_paths.add(mn)
                    models.append(m)
        elif os.path.isfile(p):
            single = _scan_explicit_model_file(p, hw, seen_paths, completed_sizes)
            if single:
                models.append(single)

    # Also ensure any previously cached model entry whose file STILL exists on disk is never lost on restart
    for cached in idx.get("models") or []:
        cpath = str(cached.get("path") or "")
        if not cpath or not os.path.exists(cpath):
            continue
        norm = os.path.normcase(os.path.abspath(cpath))
        if norm in seen_paths:
            continue
        if os.path.isdir(cpath):
            sub = scan_library([cpath], hw, downloads_tasks)
            for m in sub:
                mn = os.path.normcase(os.path.abspath(m["path"]))
                if mn not in seen_paths:
                    seen_paths.add(mn)
                    models.append(m)
        elif os.path.isfile(cpath):
            single = _scan_explicit_model_file(cpath, hw, seen_paths, completed_sizes)
            if single:
                models.append(single)

    models.sort(key=lambda m: m.get("size_bytes", 0), reverse=True)

    # Persist valid discovered dirs + model paths durably to library_index.json
    extra_dirs_clean: list[str] = []
    seen_ed: set[str] = set()
    base_dir_norms = {os.path.normcase(os.path.abspath(d)) for d in model_dirs if d and os.path.isdir(d)}
    for d in list(idx.get("extra_dirs") or []):
        if d and os.path.isdir(d):
            nd = os.path.normcase(os.path.abspath(d))
            if nd not in seen_ed:
                seen_ed.add(nd)
                extra_dirs_clean.append(d)
    for m in models:
        folder = os.path.dirname(m["path"]) if os.path.isfile(m["path"]) else m["path"]
        if folder and os.path.isdir(folder):
            nf = os.path.normcase(os.path.abspath(folder))
            if nf not in base_dir_norms and nf not in seen_ed and m.get("source_tag") != "ollama":
                seen_ed.add(nf)
                extra_dirs_clean.append(folder)
    for oroot in ollama_roots:
        if oroot and os.path.isdir(oroot):
            no = os.path.normcase(os.path.abspath(oroot))
            if no not in base_dir_norms and no not in seen_ed:
                seen_ed.add(no)
                extra_dirs_clean.append(oroot)

    idx["extra_dirs"] = extra_dirs_clean[:200]
    idx["extra_paths"] = list(dict.fromkeys(valid_extra_paths))[:300]
    idx["models"] = [
        {
            "id": m["id"],
            "name": m["name"],
            "path": m["path"],
            "format": m.get("format", "gguf"),
            "size_bytes": m.get("size_bytes", 0),
        }
        for m in models
    ]
    save_library_index(idx_path, idx)
    return {
        "models": models,
        "model_dirs": scan_dirs,
        "index_path": str(idx_path),
    }


def add_library_path(path: str, index_path: Path | None = None) -> dict[str, Any]:
    """Durably register a user-supplied model directory or model file in library_index.json."""
    clean = os.path.abspath(os.path.expanduser(path.strip()))
    if not os.path.exists(clean):
        raise ValueError(f"路径不存在：{clean}")
    idx_path = index_path or default_library_index_path()
    idx = load_library_index(idx_path)
    if os.path.isdir(clean):
        dirs = list(idx.get("extra_dirs") or [])
        if not any(os.path.normcase(os.path.abspath(d)) == os.path.normcase(clean) for d in dirs):
            dirs.append(clean)
        idx["extra_dirs"] = dirs
    else:
        paths = list(idx.get("extra_paths") or [])
        if not any(os.path.normcase(os.path.abspath(p)) == os.path.normcase(clean) for p in paths):
            paths.append(clean)
        idx["extra_paths"] = paths
    save_library_index(idx_path, idx)
    return {"ok": True, "path": clean, "is_dir": os.path.isdir(clean), "index_path": str(idx_path)}


def remove_library_path(path: str, index_path: Path | None = None) -> None:
    idx_path = index_path or default_library_index_path()
    idx = load_library_index(idx_path)
    norm_t = os.path.normcase(os.path.abspath(path))
    idx["extra_paths"] = [p for p in (idx.get("extra_paths") or []) if os.path.normcase(os.path.abspath(p)) != norm_t]
    idx["models"] = [m for m in (idx.get("models") or []) if os.path.normcase(os.path.abspath(str(m.get("path") or ""))) != norm_t]
    save_library_index(idx_path, idx)


def _whole_machine_candidate_roots(extra_roots: list[str] | None = None) -> list[str]:
    roots: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        if not p or not os.path.isdir(p):
            return
        norm = os.path.normcase(os.path.abspath(p))
        if norm not in seen:
            seen.add(norm)
            roots.append(p)

    for r in (extra_roots or []):
        _add(r)

    std_dirs, _ = discover_standard_cache_dirs()
    for d in std_dirs:
        _add(d)

    home = Path.home()
    for sub in ("models", "Models", "LLM", "AI", "Downloads", "Documents", "Desktop", ".cosmicvllm"):
        _add(str(home / sub))

    if os.name == "nt":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            drv = f"{letter}:\\"
            if not os.path.isdir(drv):
                continue
            try:
                with os.scandir(drv) as it:
                    for entry in it:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        low = entry.name.lower()
                        if low in _SKIP_DIR_NAMES:
                            continue
                        if any(h in low for h in _DRIVE_MODEL_HINTS):
                            _add(entry.path)
            except OSError:
                continue
    elif platform.system().lower() == "darwin":
        vols = Path("/Volumes")
        if vols.is_dir():
            try:
                for entry in vols.iterdir():
                    if entry.is_dir() and not entry.is_symlink():
                        for h in _DRIVE_MODEL_HINTS:
                            _add(str(entry / h))
            except OSError:
                pass
    else:
        for base in ("/data", "/mnt", "/media", "/srv", "/opt/models", "/workspace"):
            _add(base)
    return roots


def scan_machine_models(
    model_dirs: list[str],
    hw: dict[str, Any],
    downloads_tasks: list[dict[str, Any]] | None = None,
    *,
    index_path: Path | None = None,
    extra_roots: list[str] | None = None,
    max_seconds: float = 12.0,
    max_depth: int = 6,
) -> dict[str, Any]:
    """Fast, time-bounded whole-machine model scanner that persists all hits to library_index.json."""
    t0 = time.monotonic()
    deadline = t0 + max(1.0, float(max_seconds))
    idx_path = index_path or default_library_index_path()
    before_idx = load_library_index(idx_path)
    before_paths = {os.path.normcase(os.path.abspath(str(m.get("path") or ""))) for m in (before_idx.get("models") or [])}

    roots = list(model_dirs) + list(before_idx.get("extra_dirs") or []) + _whole_machine_candidate_roots(extra_roots)
    dedup_roots: list[str] = []
    seen_r: set[str] = set()
    for r in roots:
        if r and os.path.isdir(r):
            nr = os.path.normcase(os.path.abspath(r))
            if nr not in seen_r:
                seen_r.add(nr)
                dedup_roots.append(r)

    discovered_dirs: list[str] = []
    seen_disc: set[str] = set()
    scanned_dir_count = 0
    timed_out = False

    def _record_dir(d: str) -> None:
        nd = os.path.normcase(os.path.abspath(d))
        if nd not in seen_disc:
            seen_disc.add(nd)
            discovered_dirs.append(d)

    for root in dedup_roots:
        if time.monotonic() > deadline:
            timed_out = True
            break
        stack: list[tuple[str, int]] = [(root, 0)]
        while stack:
            if time.monotonic() > deadline:
                timed_out = True
                break
            cur, depth = stack.pop()
            scanned_dir_count += 1
            try:
                with os.scandir(cur) as it:
                    has_config = False
                    has_safetensors = False
                    has_gguf_or_ninfer = False
                    subdirs: list[str] = []
                    for entry in it:
                        name = entry.name
                        low = name.lower()
                        try:
                            if entry.is_file(follow_symlinks=False):
                                if low == "config.json":
                                    has_config = True
                                elif low.endswith(".safetensors"):
                                    has_safetensors = True
                                elif (low.endswith(".gguf") and not is_gguf_sidecar(entry.path)) or (low.endswith(".ninfer") and not low.endswith(".part")):
                                    has_gguf_or_ninfer = True
                            elif entry.is_dir(follow_symlinks=False):
                                if depth < max_depth and not name.startswith(".") and low not in _SKIP_DIR_NAMES:
                                    subdirs.append(entry.path)
                        except OSError:
                            continue
                    if (has_config and has_safetensors) or has_gguf_or_ninfer:
                        _record_dir(cur)
                        # If this dir is a safetensors model root, don't recurse deeper inside it
                        if has_config and has_safetensors:
                            continue
                    if os.path.isdir(os.path.join(cur, "manifests")) and os.path.isdir(os.path.join(cur, "blobs")):
                        _record_dir(cur)
                        continue
                    for sd in subdirs:
                        stack.append((sd, depth + 1))
            except OSError:
                continue

    # Merge newly discovered directories into index & run full metadata scan + persistence
    merged_dirs = list(dict.fromkeys([*model_dirs, *discovered_dirs]))
    res = scan_library_with_index(merged_dirs, hw, downloads_tasks, index_path=idx_path, include_standard_caches=True)
    idx_after = load_library_index(idx_path)
    idx_after["last_machine_scan_at"] = time.time()
    save_library_index(idx_path, idx_after)

    models = res["models"]
    after_paths = {os.path.normcase(os.path.abspath(m["path"])) for m in models}
    newly_discovered = len(after_paths - before_paths)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "models": models,
        "count": len(models),
        "newly_discovered": newly_discovered,
        "scanned_dirs": scanned_dir_count,
        "discovered_dirs": discovered_dirs[:80],
        "model_dirs": res["model_dirs"],
        "elapsed_ms": elapsed_ms,
        "timed_out": timed_out,
        "index_path": str(idx_path),
        "message": (
            f"全机扫描完成（{elapsed_ms / 1000:.1f}s，扫描 {scanned_dir_count} 个目录）：共发现 {len(models)} 个本地模型"
            + (f"（新增 {newly_discovered} 个）" if newly_discovered > 0 else "")
            + "，已持久保存至索引。"
        ),
    }
