from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

# Transparent overseas/cloud API reference pricing by parameter tier (blended input+output per 1M tokens)
# Clearly labeled in UI as estimated public API equivalent rate (1 USD ≈ 7.25 CNY).
API_PRICE_TIERS: list[dict[str, Any]] = [
    {"id": "tier_15b", "label": "≤ 15B 轻量级", "max_b": 15.0, "usd_per_1m": 0.15, "cny_per_1m": 1.1, "examples": "Qwen3-8B / Llama-8B / Gemma-12B"},
    {"id": "tier_35b", "label": "16B–35B 主力级", "max_b": 38.0, "usd_per_1m": 0.35, "cny_per_1m": 2.5, "examples": "Qwen3-32B / Qwen3.6-35B-A3B"},
    {"id": "tier_75b", "label": "40B–75B 高密级", "max_b": 78.0, "usd_per_1m": 0.85, "cny_per_1m": 6.2, "examples": "Llama-3.3-70B / Qwen2.5-72B"},
    {"id": "tier_150b", "label": "80B–150B 百亿级", "max_b": 155.0, "usd_per_1m": 1.80, "cny_per_1m": 13.0, "examples": "Qwen3.8-125B / GPT-OSS-120B"},
    {"id": "tier_260b", "label": "160B–260B 旗舰级", "max_b": 265.0, "usd_per_1m": 3.20, "cny_per_1m": 23.0, "examples": "Qwen3-235B-A22B / 200B+"},
    {"id": "tier_450b", "label": "270B–450B 超大级", "max_b": 460.0, "usd_per_1m": 5.00, "cny_per_1m": 36.0, "examples": "Llama-3.1-405B / 300B+"},
    {"id": "tier_500b_plus", "label": "500B+ 满血旗舰", "max_b": 1e9, "usd_per_1m": 7.00, "cny_per_1m": 50.0, "examples": "DeepSeek-R1/V3 671B / 1T+"},
]

_PARAM_B_RE = re.compile(r"(?:^|[^a-z0-9])(\d+(?:\.\d+)?)\s*b(?:[^a-z0-9]|$)", re.IGNORECASE)
_PARAM_T_RE = re.compile(r"(?:^|[^a-z0-9])(\d+(?:\.\d+)?)\s*t(?:[^a-z0-9]|$)", re.IGNORECASE)


def infer_params_b(model_name: str, explicit_params_b: float = 0.0, size_gib: float = 0.0) -> float:
    if explicit_params_b and explicit_params_b > 0:
        return round(float(explicit_params_b), 1)
    text = str(model_name or "")
    mt = _PARAM_T_RE.search(text)
    if mt:
        try:
            val = float(mt.group(1))
            if 0.5 <= val <= 10.0:
                return round(val * 1000.0, 1)
        except Exception:
            pass
    # Prefer the largest B number (e.g. Qwen3.6-35B-A3B -> 35B, not 3B)
    nums: list[float] = []
    for m in _PARAM_B_RE.finditer(text):
        try:
            v = float(m.group(1))
            if 0.3 <= v <= 5000.0:
                nums.append(v)
        except Exception:
            pass
    if nums:
        return round(max(nums), 1)
    if size_gib and size_gib > 0:
        # Rough Q4 fallback: ~0.58 GiB per 1B parameters
        return round(max(1.0, float(size_gib) / 0.58), 1)
    return 14.0


def match_price_tier(params_b: float) -> dict[str, Any]:
    pb = max(0.5, float(params_b or 14.0))
    for tier in API_PRICE_TIERS:
        if pb <= float(tier["max_b"]):
            return tier
    return API_PRICE_TIERS[-1]


def default_hardware_cost_cny(hw: dict[str, Any] | None) -> int:
    """Sensible default rig estimate (RMB) based on detected primary GPU or Apple Silicon Mac."""
    gpus = (hw or {}).get("gpus") or []
    cnt = max(1, len(gpus))
    name = str(gpus[0].get("name") or "").lower() if gpus else ""
    ram_gib = float(((hw or {}).get("ram") or {}).get("total_gib") or 0.0)
    if (hw or {}).get("is_apple_silicon") or "apple" in name:
        if "ultra" in name:
            if ram_gib >= 450:
                return 72000
            if ram_gib >= 220:
                return 52000
            return 38000
        if "max" in name:
            if ram_gib >= 110:
                return 38000
            if ram_gib >= 56:
                return 28000
            return 24000
        if "pro" in name:
            return 19000 if ram_gib >= 40 else 16000
        return 11500 if ram_gib >= 22 else 8500
    if "b200" in name:
        per = 260000
    elif "h200" in name or "h100" in name or "h800" in name:
        per = 210000
    elif "h20" in name:
        per = 95000
    elif "a100" in name:
        per = 75000
    elif "5090" in name:
        per = 28000
    elif "4090" in name:
        per = 19500
    elif "5080" in name:
        per = 14000
    elif "4080" in name:
        per = 10500
    elif "5070" in name or "4070" in name:
        per = 8000
    elif "3090" in name:
        per = 9000
    elif "3080" in name:
        per = 6500
    else:
        per = 7000
    # Add realistic workstation host cost (CPU/motherboard/DDR5 RAM/NVMe/PSU) — always editable by user
    base = 8000 if per < 30000 else 18000
    return int(per * cnt + base)


def estimate_text_tokens(text: Any) -> int:
    """Fast token count approximation for strings, message lists, or content blocks."""
    if not text:
        return 0
    if isinstance(text, str):
        s = text
    elif isinstance(text, list):
        parts: list[str] = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                c = item.get("content") or item.get("text") or ""
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):
                    for blk in c:
                        if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                            parts.append(blk["text"])
                        elif isinstance(blk, str):
                            parts.append(blk)
        s = "\n".join(parts)
    elif isinstance(text, dict):
        s = str(text.get("text") or text.get("content") or "")
    else:
        s = str(text)
    if not s:
        return 0
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    other = len(s) - cjk
    return max(1, int(round(cjk * 1.15 + other / 3.8)))


class UsageLedger:
    """Thread-safe persistent local Cosmic vLLM inference token & API cost-savings ledger."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "version": 1,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "total_requests": 0,
            "estimated_saved_cny": 0.0,
            "hardware_cost_cny": 0,  # 0 = auto-detect from GPU
            "models": {},
            "updated_at": 0.0,
            "last_cloud_sync_at": 0.0,
        }
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                self._data.update(raw)
                if not isinstance(self._data.get("models"), dict):
                    self._data["models"] = {}
        except Exception:
            pass

    def _save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def set_hardware_cost_cny(self, amount_cny: float) -> float:
        clean = max(0.0, min(float(amount_cny or 0.0), 10_000_000.0))
        with self._lock:
            self._data["hardware_cost_cny"] = round(clean, 2)
            self._data["updated_at"] = time.time()
            self._save()
            return self._data["hardware_cost_cny"]

    def mark_cloud_synced(self) -> None:
        with self._lock:
            self._data["last_cloud_sync_at"] = time.time()
            self._save()

    def record_inference(
        self,
        model_name: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        params_b: float = 0.0,
        size_gib: float = 0.0,
    ) -> dict[str, Any]:
        p_tok = max(0, int(prompt_tokens or 0))
        c_tok = max(0, int(completion_tokens or 0))
        tot = p_tok + c_tok
        m_key = (model_name or "local-model").strip() or "local-model"
        inferred_b = infer_params_b(m_key, explicit_params_b=params_b, size_gib=size_gib)
        tier = match_price_tier(inferred_b)
        rate_cny = float(tier["cny_per_1m"])
        saved_delta = (tot / 1_000_000.0) * rate_cny

        with self._lock:
            self._data["total_prompt_tokens"] = int(self._data.get("total_prompt_tokens") or 0) + p_tok
            self._data["total_completion_tokens"] = int(self._data.get("total_completion_tokens") or 0) + c_tok
            self._data["total_tokens"] = int(self._data.get("total_tokens") or 0) + tot
            self._data["total_requests"] = int(self._data.get("total_requests") or 0) + 1
            self._data["estimated_saved_cny"] = round(float(self._data.get("estimated_saved_cny") or 0.0) + saved_delta, 6)
            self._data["updated_at"] = time.time()

            models = self._data.setdefault("models", {})
            entry = models.get(m_key) or {
                "model": m_key,
                "params_b": inferred_b,
                "tier_id": tier["id"],
                "tier_label": tier["label"],
                "usd_per_1m": float(tier["usd_per_1m"]),
                "cny_per_1m": rate_cny,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "requests": 0,
                "saved_cny": 0.0,
                "last_used_at": 0.0,
            }
            entry["params_b"] = inferred_b
            entry["tier_id"] = tier["id"]
            entry["tier_label"] = tier["label"]
            entry["usd_per_1m"] = float(tier["usd_per_1m"])
            entry["cny_per_1m"] = rate_cny
            entry["prompt_tokens"] = int(entry.get("prompt_tokens") or 0) + p_tok
            entry["completion_tokens"] = int(entry.get("completion_tokens") or 0) + c_tok
            entry["total_tokens"] = int(entry.get("total_tokens") or 0) + tot
            entry["requests"] = int(entry.get("requests") or 0) + 1
            entry["saved_cny"] = round(float(entry.get("saved_cny") or 0.0) + saved_delta, 6)
            entry["last_used_at"] = time.time()
            models[m_key] = entry
            self._save()
            return dict(entry)

    def get_summary(self, hw: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            p_tok = int(self._data.get("total_prompt_tokens") or 0)
            c_tok = int(self._data.get("total_completion_tokens") or 0)
            tot = int(self._data.get("total_tokens") or (p_tok + c_tok))
            reqs = int(self._data.get("total_requests") or 0)
            saved_cny = round(float(self._data.get("estimated_saved_cny") or 0.0), 4)
            custom_cost = float(self._data.get("hardware_cost_cny") or 0.0)
            auto_cost = float(default_hardware_cost_cny(hw))
            hw_cost = custom_cost if custom_cost > 0 else auto_cost

            models_list = sorted(
                (dict(v) for v in (self._data.get("models") or {}).values()),
                key=lambda x: (-int(x.get("total_tokens") or 0), -float(x.get("last_used_at") or 0.0)),
            )
            # Determine representative blend rate for "how many tokens to pay back hardware"
            if tot > 0 and saved_cny > 0:
                eff_cny_per_1m = max(1.1, (saved_cny / tot) * 1_000_000.0)
            else:
                # Default reference: 35B tier (¥2.5/1M) or 70B tier (¥6.2/1M)
                eff_cny_per_1m = 6.2 if hw_cost >= 15000 else 2.5

            remaining_cny = max(0.0, round(hw_cost - saved_cny, 2))
            payback_pct = round(min(100.0, (saved_cny / hw_cost) * 100.0), 2) if hw_cost > 0 else 0.0
            remaining_m_tokens = round(remaining_cny / max(eff_cny_per_1m, 0.5), 1)
            payback_total_m_tokens = round(hw_cost / max(eff_cny_per_1m, 0.5), 1)

            return {
                "total_prompt_tokens": p_tok,
                "total_completion_tokens": c_tok,
                "total_tokens": tot,
                "total_requests": reqs,
                "estimated_saved_cny": round(saved_cny, 2),
                "estimated_saved_cny_precise": saved_cny,
                "estimated_saved_usd": round(saved_cny / 7.25, 2),
                "hardware_cost_cny": round(hw_cost, 0),
                "hardware_cost_is_custom": custom_cost > 0,
                "payback_pct": payback_pct,
                "remaining_cny": remaining_cny,
                "effective_cny_per_1m": round(eff_cny_per_1m, 2),
                "remaining_tokens_million": remaining_m_tokens,
                "payback_total_tokens_million": payback_total_m_tokens,
                "models": models_list,
                "price_tiers": API_PRICE_TIERS,
                "updated_at": float(self._data.get("updated_at") or 0.0),
                "last_cloud_sync_at": float(self._data.get("last_cloud_sync_at") or 0.0),
            }
