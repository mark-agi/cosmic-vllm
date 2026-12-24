"""GGUF metadata and standalone model checks shared by the hub, downloads and runtime."""
from __future__ import annotations

import io
import os
import re
import stat
import struct
from typing import Any, BinaryIO


AUXILIARY_MESSAGE = "这是辅助权重，不能单独运行。请回到模型广场选择主模型。"
DFLASH_MESSAGE = "这是辅助预测权重，不能单独运行。请回到模型广场选择主模型。"


def is_gguf_sidecar(path: str) -> bool:
    # Draft models can have a complete quant label (e.g. MTP/dflash-...-Q4_K_M)
    # and a valid GGUF header. They must not compete with standalone weights.
    *folders, name = path.replace("\\", "/").lower().split("/")
    return ".gguf" in name and (
        any(part in {"mtp", "dflash", "draft", "mmproj", "imatrix", "ngram"} for part in folders)
        or bool(re.search(r"(?:^|[._-])dflash2?(?:[._-]|$)", name))
        or any(token in name for token in ("mmproj", "imatrix", "mtp-", "-mtp.", "draft-", "-ngram-"))
    )


_GGUF_META_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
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


def read_gguf_metadata(path: str, *, architecture_only: bool = False) -> dict[str, Any]:
    """Fast (<3ms) pure-Python GGUF v2/v3 header reader for exact MoE/layer/KV/context planning."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return {}
    if not stat.S_ISREG(st.st_mode):
        return {}
    key = (os.path.normcase(os.path.abspath(path)), st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    # Verification and launch must re-read the actual bytes even on a same-size replacement.
    cached = None if architecture_only else _GGUF_META_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    try:
        with open(path, "rb") as f:
            meta = _read_gguf_header(f, architecture_only=architecture_only)
    except (OSError, ValueError):
        return {}
    if not architecture_only:
        if len(_GGUF_META_CACHE) > 256:
            _GGUF_META_CACHE.clear()
        _GGUF_META_CACHE[key] = dict(meta)
    return meta


def _read_gguf_header(f: BinaryIO, *, architecture_only: bool) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        if f.read(4) != b"GGUF":
            return {}
        hdr = f.read(20)
        if len(hdr) < 20:
            return {}
        version, _n_tensors, n_kv = struct.unpack("<IQQ", hdr)
        if version not in (2, 3) or n_kv > 4096:
            return {}

        def _text(n: int) -> str:
            raw = f.read(n)
            if len(raw) != n:
                raise EOFError
            return raw.decode("utf-8", errors="replace")

        def _read_str() -> str:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise EOFError
            n = struct.unpack("<Q", raw_len)[0]
            if n > 8 * 1024 * 1024:
                raise ValueError("gguf string too large")
            return _text(n)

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
                    return _text(n)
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
                if k == "general.architecture":
                    # Keep this verdict even if a later metadata field is unsupported or truncated.
                    meta["architecture"] = str(val).strip().lower()
                    if architecture_only or is_dflash_architecture(meta["architecture"]):
                        return meta

        arch = meta.get("architecture", "")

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
    except (OSError, EOFError, OverflowError, ValueError, struct.error, RecursionError):
        # A partial transfer may not yet contain the full metadata block.
        pass
    return meta


def has_dflash_prefix(data: bytes) -> bool:
    if not data.startswith(b"GGUF"):
        return False
    metadata = _read_gguf_header(io.BytesIO(data), architecture_only=True)
    return is_dflash_architecture(metadata.get("architecture", ""))


def is_dflash_architecture(architecture: str) -> bool:
    return str(architecture or "").strip().lower() in {"dflash", "dflash2"}


def has_dflash_header(path: str, *, fresh: bool = False) -> bool:
    # An ordinary split member can have no architecture key and just one tensor.
    # Check positive evidence only. Size and tensor count cannot classify it.
    return is_dflash_architecture(read_gguf_metadata(path, architecture_only=fresh).get("architecture", ""))


def is_valid_gguf_file(path: str) -> bool:
    """Return True iff path is a readable GGUF v2/v3 file with valid 24-byte header and not DFlash."""
    try:
        with open(path, "rb") as f:
            header = f.read(24)
    except OSError:
        return False
    if len(header) != 24 or header[:4] != b"GGUF":
        return False
    if int.from_bytes(header[4:8], "little") not in (2, 3):
        return False
    if has_dflash_header(path, fresh=True):
        return False
    return True
