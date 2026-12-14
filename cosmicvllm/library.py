from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import struct
from typing import Any

from .hardware import evaluate_model_fit
from .hub import guess_is_moe, infer_model_vendor, parse_quant, resolve_official_avatar

SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[Bb](?:[-_ ]?A(\d+(?:\.\d+)?)[Bb])?", re.IGNORECASE)

_GGUF_META_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def read_gguf_metadata(path: str) -> dict[str, Any]:
    """Fast (<3ms) pure-Python GGUF v2/v3 header reader for exact MoE/layer/KV/context planning."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    key = (os.path.normcase(os.path.abspath(path)), int(st.st_mtime), int(st.st_size))
    cached = _GGUF_META_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    meta: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            hdr = f.read(20)
            if len(hdr) < 20:
                return {}
            version, _n_tensors, n_kv = struct.unpack("<IQQ", hdr)
            if version not in (2, 3) or n_kv > 4096:
                return {}

            def _read_str() -> str:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    raise EOFError
                n = struct.unpack("<Q", raw_len)[0]
                if n > 8 * 1024 * 1024:
                    raise ValueError("gguf string too large")
                return f.read(n).decode("utf-8", errors="replace")

            def _skip_or_read(vt: int, keep: bool) -> Any:
                if vt in _GGUF_SCALAR_FMTS:
                    fmt, sz = _GGUF_SCALAR_FMTS[vt]
                    raw = f.read(sz)
                    if len(raw) < sz:
                        raise EOFError
                    return struct.unpack(fmt, raw)[0] if keep else None
                if vt == 8:
                    raw_len = f.read(8)
                    if len(raw_len) < 8:
                        raise EOFError
                    n = struct.unpack("<Q", raw_len)[0]
                    if n > 16 * 1024 * 1024:
                        raise ValueError("gguf string too large")
                    if keep and n <= 1024:
                        return f.read(n).decode("utf-8", errors="replace")
                    f.seek(n, 1)
                    return None
                if vt == 9:
                    raw_arr = f.read(12)
                    if len(raw_arr) < 12:
                        raise EOFError
                    et, cnt = struct.unpack("<IQ", raw_arr)
                    if cnt > 2_000_000:
                        raise ValueError("gguf array too large")
                    if et in _GGUF_SCALAR_FMTS:
                        _, sz = _GGUF_SCALAR_FMTS[et]
                        if keep and cnt <= 64:
                            return [struct.unpack(_GGUF_SCALAR_FMTS[et][0], f.read(sz))[0] for _ in range(cnt)]
                        f.seek(sz * cnt, 1)
                        return None
                    if et == 8:
                        for _ in range(cnt):
                            rl = f.read(8)
                            if len(rl) < 8:
                                raise EOFError
                            f.seek(struct.unpack("<Q", rl)[0], 1)
                        return None
                    for _ in range(cnt):
                        _skip_or_read(et, False)
                    return None
                raise ValueError(f"unsupported gguf value type {vt}")

            wanted_suffixes = (
                "general.architecture",
                ".block_count",
                ".context_length",
                ".embedding_length",
                ".attention.head_count",
                ".attention.head_count_kv",
                ".expert_count",
                ".expert_used_count",
                ".ssm.state_size",
                ".ssm.inner_size",
                "general.file_type",
            )
            raw_kv: dict[str, Any] = {}
            for _ in range(n_kv):
                k = _read_str()
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vt = struct.unpack("<I", vt_raw)[0]
                keep = any(k == w or k.endswith(w) for w in wanted_suffixes)
                val = _skip_or_read(vt, keep)
                if keep and val is not None:
                    raw_kv[k] = val

            arch = str(raw_kv.get("general.architecture") or "").strip().lower()
            if arch:
                meta["architecture"] = arch

            def _pick_int(suffix: str) -> int | None:
                for k, v in raw_kv.items():
                    if k.endswith(suffix):
                        if isinstance(v, list) and v:
                            vals = [int(x) for x in v if isinstance(x, (int, float)) and int(x) > 0]
                            return max(vals) if vals else None
                        if isinstance(v, (int, float)):
                            return int(v)
                return None

            bc = _pick_int(".block_count")
            if bc:
                meta["block_count"] = bc
            ctx = _pick_int(".context_length")
            if ctx:
                meta["native_context_length"] = ctx
            ec = _pick_int(".expert_count")
            if ec:
                meta["expert_count"] = ec
            euc = _pick_int(".expert_used_count")
            if euc:
                meta["expert_used_count"] = euc
            kvh = _pick_int(".attention.head_count_kv")
            if kvh:
                meta["kv_heads"] = kvh
            emb = _pick_int(".embedding_length")
            if emb:
                meta["embedding_length"] = emb
            ssm = _pick_int(".ssm.state_size") or _pick_int(".ssm.inner_size")
            if ssm or any(tag in arch for tag in ("qwen35", "mamba", "jamba", "hybrid", "rwkv")):
                meta["is_hybrid_ssm"] = True
    except Exception:
        pass

    if len(_GGUF_META_CACHE) > 256:
        _GGUF_META_CACHE.clear()
    _GGUF_META_CACHE[key] = dict(meta)
    return meta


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


def scan_library(
    model_dirs: list[str],
    hw: dict[str, Any],
    downloads_tasks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    downloads_index: dict[str, dict[str, str]] = {}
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
                    quant_label = f"{st_meta['mlx_bits']}-bit MLX" if st_meta.get("mlx_bits") else ("MLX" if is_mlx else parse_quant(folder_name))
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
                gmeta = read_gguf_metadata(first_path)
                is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(prefix + " " + dirpath)
                low_name = prefix.lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"] if platform.system().lower() == "linux" else ["cosmic_turbo", "cosmic_compress", "standard"]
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
                gmeta = read_gguf_metadata(full)
                is_moe = bool(int(gmeta.get("expert_count") or 0) > 1) or guess_is_moe(stem + " " + dirpath)
                low_name = (stem + " " + dirpath).lower()
                engines = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"] if platform.system().lower() == "linux" else ["cosmic_turbo", "cosmic_compress", "standard"]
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
                    "complete_shards": True,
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
