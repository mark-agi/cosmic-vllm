"""Strictly local-only AI diagnostic report generator grounded in 5-stage hardware telemetry."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import ipaddress
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse

import httpx

from .hardware_diagnostics import load_latest_telemetry
from .load_timing import scrub_customer_text


class LocalModelRequiredError(RuntimeError):
    """Raised when no local inference slot is ready to generate the diagnostic report."""

    status_code = 503
    code = "LOCAL_MODEL_REQUIRED"

    def __init__(
        self,
        message: str = "请先在本地加载推理模型以生成离线 AI 诊断报告（严格仅使用本地引擎，不调用任何外部云端 API）。",
        *,
        prior_model_id: str | None = None,
        prior_slot_config: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.prior_model_id = prior_model_id
        self.prior_slot_config = prior_slot_config

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "detail": self.message,
            "prior_model_id": self.prior_model_id,
            "prior_slot_config": self.prior_slot_config,
        }


class LocalReportError(RuntimeError):
    """Raised when local-only report generation fails or violates loopback isolation."""

    def __init__(self, message: str, *, status_code: int = 502):
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)


_DEBRAND_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"cosmic\s*vllm", re.IGNORECASE), "奇点工厂"),
    (re.compile(r"\bfree\s*token\b|\bfreetoken\b|\bft\.exe\b|\bft-venv-cu\d+\b", re.IGNORECASE), "Cosmic 极速引擎"),
    (re.compile(r"\bktransformers\b|kt[-_]kernel", re.IGNORECASE), "Cosmic 压缩引擎"),
    (re.compile(r"\bstrata(?:[-_](?:control|q\d+(?:[-_]lite)?))?(?:\.py|\.cmd)?\b|strata\.py", re.IGNORECASE), "Cosmic 均衡引擎"),
    (re.compile(r"llama\.cpp|llama[-_](?:server|cli)(?:\.exe)?|\bik_llama\b|\bggml\b", re.IGNORECASE), "Cosmic 原生推理核"),
    (re.compile(r"\bninfer(?:-v100)?\b", re.IGNORECASE), "Cosmic 专核引擎"),
    (re.compile(r"volta[\s_-]*forever", re.IGNORECASE), "Cosmic Volta 兼容加速"),
    (re.compile(r"rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|mlx[-_]?lm|\bmlx\b", re.IGNORECASE), "Cosmic 统一内存核"),
    (re.compile(r"(?<![a-z0-9_.])vllm(?:[_-]core)?(?:\.exe)?(?![a-z0-9_])(?!-tunnel)", re.IGNORECASE), "Cosmic 并发推理核"),
    (re.compile(r"multi[-_]?turboquant|\bturboquant\b", re.IGNORECASE), "Cosmic KV 压缩"),
    (re.compile(r"\bdflash2?\b", re.IGNORECASE), "辅助预测权重"),
    (re.compile(r"\bllama[-_]?factory\b|\bms[-_]?swift\b", re.IGNORECASE), "Cosmic 微调引擎"),
)


def scrub_report_text(text: str) -> str:
    """Remove any third-party inference framework names from customer-facing report fields."""
    out = scrub_customer_text(str(text or ""))
    for pat, replacement in _DEBRAND_RULES:
        out = pat.sub(replacement, out)
    # Collapse duplicate middle-dot segments if engine_label had "Cosmic 均衡引擎 · Cosmic 均衡引擎"
    out = re.sub(r"([^\n·]+?)\s*·\s*\1\b", r"\1", out)
    return out.strip()


def _assert_loopback_url(backend_url: str) -> str:
    """Strictly require http(s)://127.0.0.1:<port> or http(s)://[::1]:<port>."""
    url = str(backend_url or "").strip().rstrip("/")
    if not url:
        raise LocalReportError("本地推理槽位缺少 backend_url，无法生成离线报告。", status_code=503)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise LocalReportError("本地推理地址格式无效，已阻止发送诊断数据。", status_code=403)
    host = parsed.hostname.strip("[]")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise LocalReportError(
            f"禁止向非回环主机（{host}）发送硬件诊断报告，仅允许 127.0.0.1 / ::1。",
            status_code=403,
        ) from exc
    if not ip.is_loopback:
        raise LocalReportError(
            f"禁止向非回环 IP（{host}）发送硬件诊断报告，严格仅限本地模型。",
            status_code=403,
        )
    return url


def _normalize_telemetry(
    telemetry_or_job: dict[str, Any] | Any | None,
    data_dir: Path | None = None,
) -> tuple[dict[str, Any], str, str | None, dict[str, Any] | None]:
    """Normalize a job snapshot, DiagnosticTelemetrySnapshot, or persisted latest.json."""
    raw: dict[str, Any] | None = None
    if telemetry_or_job is None:
        raw = load_latest_telemetry(data_dir)
    elif is_dataclass(telemetry_or_job):
        raw = asdict(telemetry_or_job)
    elif isinstance(telemetry_or_job, dict):
        raw = telemetry_or_job

    if not raw or (raw.get("state") == "idle" and not raw.get("stages") and not raw.get("results")):
        persisted = load_latest_telemetry(data_dir)
        if persisted:
            raw = persisted

    if not raw:
        raise LocalReportError("未找到可用的硬件诊断结果，请先运行硬件自检。", status_code=400)

    # Support either full job dict (contains "telemetry" and/or "results") or direct telemetry dict
    tel = dict(raw["telemetry"]) if isinstance(raw.get("telemetry"), dict) else dict(raw)
    job_id = str(tel.get("job_id") or raw.get("id") or "")
    prior_model_id = tel.get("prior_model_id") or raw.get("prior_model_id")
    prior_slot_config = tel.get("prior_slot_config") or raw.get("prior_slot_config")

    if not tel.get("stages") and isinstance(raw.get("results"), list):
        stages: dict[str, dict[str, Any]] = {}
        for row in raw["results"]:
            if isinstance(row, dict) and row.get("key"):
                stages[str(row["key"])] = {
                    "status": row.get("status"),
                    "summary": row.get("summary"),
                    "detail": row.get("detail"),
                    "elapsed_ms": row.get("elapsed_ms"),
                    "metrics": row.get("metrics") or [],
                }
        tel["stages"] = stages
    tel.setdefault("job_id", job_id)
    tel.setdefault("scope", raw.get("scope") or "all")
    tel.setdefault("state", raw.get("state") or "completed")
    return tel, job_id, prior_model_id, prior_slot_config


def _select_local_slot(supervisor: Any, slot_id: str = "") -> dict[str, Any] | None:
    """Lookup a ready local slot using supervisor.select_ready_slot / supervisor.ready_slots."""
    ready = supervisor.ready_slots() if hasattr(supervisor, "ready_slots") else []
    if slot_id:
        matched = next((s for s in ready if s.get("slot_id") == slot_id), None)
        if matched is None:
            return None
        mdl = matched.get("model") if isinstance(matched.get("model"), dict) else {}
        req_name = str(matched.get("served_model_id") or mdl.get("id") or mdl.get("name") or "")
        if req_name and hasattr(supervisor, "select_ready_slot"):
            selected = supervisor.select_ready_slot(req_name, slot_id=slot_id)
            if selected is not None:
                return selected
        return matched
    if hasattr(supervisor, "select_ready_slot"):
        slot = supervisor.select_ready_slot("", slot_id="")
        if slot is not None:
            return slot
    return ready[0] if ready else None


def _attempt_reload_slot(
    supervisor: Any,
    auto_load_model_id: str,
    prior_slot_config: dict[str, Any] | None,
    model_manager: Any,
    reload_timeout_s: float,
) -> dict[str, Any] | None:
    """Explicitly reload a local model when user confirmed auto_load_model_id."""
    if callable(model_manager):
        model_manager(auto_load_model_id, prior_slot_config=prior_slot_config)
    elif model_manager is not None and hasattr(model_manager, "reload_model"):
        model_manager.reload_model(auto_load_model_id, prior_slot_config=prior_slot_config)
    elif model_manager is not None and hasattr(model_manager, "load"):
        model_manager.load(auto_load_model_id, prior_slot_config=prior_slot_config)
    elif isinstance(prior_slot_config, dict) and hasattr(supervisor, "load"):
        # Only usable if supervisor has a full model dict or library entry
        model_obj = prior_slot_config.get("model")
        if isinstance(model_obj, dict) and model_obj.get("path"):
            supervisor.load(
                model=model_obj,
                mode=str(prior_slot_config.get("mode") or "balanced"),
                engine_override=prior_slot_config.get("engine_id"),
                context_length=prior_slot_config.get("context_length"),
                gpu_ids=prior_slot_config.get("gpu_ids") or None,
            )
    else:
        return None

    deadline = time.monotonic() + max(1.0, float(reload_timeout_s))
    while time.monotonic() < deadline:
        slot = _select_local_slot(supervisor, "")
        if slot is not None and slot.get("backend_url"):
            return slot
        time.sleep(0.25)
    return _select_local_slot(supervisor, "")


def _collect_grounding_tokens(telemetry: dict[str, Any]) -> tuple[str, list[str]]:
    """Build a structured telemetry summary string and salient measurable tokens for verification."""
    lines: list[str] = []
    tokens: list[str] = []

    def _add_tok(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        s = str(val).strip()
        if not s or s in {"0", "0.0", "None"}:
            return
        if s not in tokens:
            tokens.append(s)

    lines.append(f"任务范围: {telemetry.get('scope', 'all')} | 状态: {telemetry.get('state', 'completed')} | 平台: {telemetry.get('platform', '')} | 总耗时: {telemetry.get('elapsed_ms', 0)} ms")

    stages = telemetry.get("stages") or {}
    stage_order = ("dcgm", "gpu_burn", "memory", "cpu", "psu", "health", "disk", "board")
    for k in [*stage_order, *[s for s in stages if s not in stage_order]]:
        if k not in stages:
            continue
        st = stages[k]
        m_items = st.get("metrics") or []
        m_txt = ", ".join(f"{m['label']}={m['value']}" for m in m_items if isinstance(m, dict) and m.get("label"))
        lines.append(f"- 阶段 [{k}]: status={st.get('status')} | {st.get('summary', '')}" + (f" | 指标: {m_txt}" if m_txt else ""))
        for m in m_items:
            if isinstance(m, dict):
                val = str(m.get("value") or "")
                for num in re.findall(r"\d+(?:\.\d+)?", val):
                    if len(num) >= 2 or "." in num:
                        _add_tok(num)

    for g in telemetry.get("gpus") or []:
        if not isinstance(g, dict):
            continue
        idx = g.get("gpu_index", 0)
        parts = [f"GPU {idx}"]
        if g.get("peak_watts"):
            parts.append(f"峰值功耗={g['peak_watts']}W")
            _add_tok(int(round(float(g["peak_watts"]))))
        if g.get("peak_core_c"):
            parts.append(f"核心峰值温度={g['peak_core_c']}°C")
            _add_tok(g["peak_core_c"])
        if g.get("peak_hbm_c") is not None:
            parts.append(f"显存峰值温度={g['peak_hbm_c']}°C")
            _add_tok(g["peak_hbm_c"])
        else:
            parts.append("显存温度=[N/A/不支持]")
        if g.get("gflops"):
            parts.append(f"算力={g['gflops']} GFLOPS")
            _add_tok(g["gflops"])
        if g.get("iterations"):
            parts.append(f"迭代={g['iterations']}")
        lines.append("- GPU 遥测: " + " | ".join(parts))

    psu = telemetry.get("psu") or {}
    if psu:
        p_parts = []
        if psu.get("peak_gpu_w"):
            p_parts.append(f"显卡峰值功耗={psu['peak_gpu_w']}W")
            _add_tok(int(round(float(psu["peak_gpu_w"]))))
        if psu.get("peak_core_c"):
            p_parts.append(f"PSU阶段核心峰值={psu['peak_core_c']}°C")
            _add_tok(psu["peak_core_c"])
        min_rails = psu.get("min_rails") or {}
        if "12V" in min_rails:
            p_parts.append(f"+12V最低={min_rails['12V']:.2f}V")
            _add_tok(f"{min_rails['12V']:.2f}")
        if psu.get("droop_12v_pct"):
            p_parts.append(f"+12V压降={psu['droop_12v_pct']}%")
        if "pulses_done" in psu:
            p_parts.append(f"瞬态脉冲={psu['pulses_done']}/{psu.get('pulse_count', 0)}")
        lines.append("- PSU 遥测: " + " | ".join(p_parts))

    errs = telemetry.get("errors") or {}
    if errs:
        lines.append(
            f"- 硬件错误统计: GPU_ECC_UE=+{errs.get('ecc_ue_delta', 0)}, "
            f"EDAC_CE=+{errs.get('edac_ce_delta', 0)}, EDAC_UE=+{errs.get('edac_ue_delta', 0)}, "
            f"Xid={errs.get('xid_errors', 0)}, WHEA={errs.get('whea_errors', 0)}"
        )

    return "\n".join(lines), tokens


def _verify_grounded_report(markdown: str, tokens: list[str]) -> bool:
    text = (markdown or "").strip()
    if len(text) < 40:
        return False
    if not tokens:
        return True
    matched = sum(1 for tok in tokens if tok in text)
    required = 1 if len(tokens) == 1 else min(2, len(tokens))
    return matched >= required


def generate_local_diagnostic_report(
    supervisor: Any,
    telemetry_or_job: dict[str, Any] | Any | None = None,
    *,
    slot_id: str = "",
    auto_load_model_id: str = "",
    model_manager: Any = None,
    data_dir: Path | None = None,
    timeout_s: float = 90.0,
    reload_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Generate a non-templated hardware diagnostic report via the local Cosmic slot ONLY."""
    telemetry, job_id, prior_model_id, prior_slot_config = _normalize_telemetry(
        telemetry_or_job, data_dir=data_dir
    )

    slot = _select_local_slot(supervisor, slot_id=slot_id)
    if slot is None and auto_load_model_id:
        slot = _attempt_reload_slot(
            supervisor, auto_load_model_id, prior_slot_config, model_manager, reload_timeout_s
        )
    if slot is None:
        raise LocalModelRequiredError(
            prior_model_id=prior_model_id,
            prior_slot_config=prior_slot_config,
        )

    backend_url = _assert_loopback_url(str(slot.get("backend_url") or ""))
    mdl = slot.get("model") if isinstance(slot.get("model"), dict) else {}
    served_model = str(slot.get("served_model_id") or mdl.get("id") or mdl.get("name") or "local-model")
    raw_engine_label = str(slot.get("engine_label") or slot.get("engine_id") or "Cosmic 本地引擎")
    clean_engine_label = scrub_report_text(raw_engine_label)

    telemetry_text, grounding_tokens = _collect_grounding_tokens(telemetry)
    system_prompt = (
        "你是奇点工厂（Cosmic Factory）本地硬件诊断工程师。"
        "你必须严格依据下方提供的实测硬件遥测数据编写一份专业、客观的 Markdown 硬件诊断报告。"
        "要求：\n"
        "1. 必须直接引用实测数值（如温度、功耗、+12V 电压与压降、算力 GFLOPS、内存抽测范围、CPU 用时、ECC/Xid/WHEA 错误增量等），严禁编造或套用空洞模板。\n"
        "2. 按「综合健康结论」「五阶段实测数据分析（DCGM / GPU Burn / 内存 / CPU / 电源）」「异常风险与排障建议」「交付判定」组织内容。\n"
        "3. 严禁出现任何第三方开源推理框架名称。"
    )
    user_prompt = f"以下是本机最新一次硬件自检的真实遥测快照，请生成诊断报告：\n\n{telemetry_text}"

    payload = {
        "model": served_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
        "stream": False,
    }

    report_raw = ""
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
        for attempt in range(2):
            try:
                resp = client.post(f"{backend_url}/v1/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                raise LocalReportError(f"无法连接本地推理引擎生成报告: {exc}", status_code=502) from exc
            if resp.status_code >= 400:
                raise LocalReportError(f"本地推理引擎返回错误 (HTTP {resp.status_code})，无法生成报告。", status_code=502)
            try:
                doc = resp.json()
            except ValueError as exc:
                raise LocalReportError("本地推理引擎未返回有效 JSON 响应。", status_code=502) from exc
            choices = doc.get("choices") if isinstance(doc, dict) else None
            msg = (choices[0].get("message") or {}) if isinstance(choices, list) and choices else {}
            content = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
            if _verify_grounded_report(content, grounding_tokens):
                report_raw = content
                break
            if attempt == 0 and grounding_tokens:
                payload["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_prompt + f"\n\n请务必在报告中明确写出实测数值（例如：{', '.join(grounding_tokens[:6])}）。",
                    },
                ]
                continue
            report_raw = content

    if not _verify_grounded_report(report_raw, grounding_tokens):
        raise LocalReportError(
            "本地模型未能生成基于实测指标的完整诊断报告，请重试或切换更大的本地模型。",
            status_code=502,
        )

    clean_report = scrub_report_text(report_raw)
    return {
        "ok": True,
        "job_id": job_id,
        "model_id": served_model,
        "engine_label": clean_engine_label,
        "report_markdown": clean_report,
        "local_only": True,
        "generated_at": int(time.time()),
        "prior_model_id": prior_model_id,
    }
