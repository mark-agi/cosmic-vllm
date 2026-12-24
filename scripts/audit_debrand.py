#!/usr/bin/env python3
"""Automated Customer-Surface De-Brand Audit for Cosmic Factory (奇点工厂 v4.2.0).

Inspects:
  1. Static customer-rendered surfaces in desktop/src/, desktop/electron/,
     desktop/build/installer/ (including UTF-8 BOM check), and cosmicvllm/.
  2. Dynamic simulated backend payloads (ModelSlot.to_dict() including options.actual_backend,
     detect_all_engines(), get_performance_modes(), preview_load_plan(), get_companion_tools(),
     get_addons(), calculator, quickstart, benchmarks._debrand_text/format_debranded_summary,
     gguf.DFLASH_MESSAGE, library.scan_library, system_ops.list_gpu_and_ai_processes,
     hub.get_featured_models/search_github, and scrubbers).
  3. Live FastAPI TestClient payloads from /v1/models, /api/library, /api/downloads,
     /api/system/processes, /api/addons, /api/plugins, /api/engines (when FastAPI is present).

Exits 0 iff zero denylisted third-party/legacy terms leak into customer-rendered
surfaces while honoring explicit internal compatibility & R3 tool allowlists.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import types
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_optional_stubs() -> None:
    """Allow audit_debrand.py to run under bare python3.12 if venv deps are absent."""
    if importlib.util.find_spec("httpx") is None and "httpx" not in sys.modules:
        mod = types.ModuleType("httpx")
        mod.Client = type("Client", (), {})
        mod.AsyncClient = type("AsyncClient", (), {})
        mod.HTTPError = Exception
        sys.modules["httpx"] = mod


# Denylisted terms that must NEVER appear in customer-rendered surfaces.
DENYLIST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Cosmic vLLM", re.compile(r"\bcosmic\s+vllm\b", re.IGNORECASE)),
    ("Strata", re.compile(r"\bstrata(?:[-_](?:control|q\d+(?:[-_]lite)?))?(?:\.py|\.cmd)?\b", re.IGNORECASE)),
    ("FreeToken", re.compile(r"\bfree\s*token\b|\bfreetoken\b", re.IGNORECASE)),
    ("KTransformers", re.compile(r"\bktransformers\b|\bkt[-_]kernel\b", re.IGNORECASE)),
    ("llama.cpp", re.compile(r"llama\.cpp", re.IGNORECASE)),
    ("llama-server", re.compile(r"\bllama[-_]server(?:\.exe)?\b", re.IGNORECASE)),
    ("llama-cli", re.compile(r"\bllama[-_]cli(?:\.exe)?\b", re.IGNORECASE)),
    ("ggml", re.compile(r"\bggml\b", re.IGNORECASE)),
    ("ik_llama", re.compile(r"\bik_llama\b", re.IGNORECASE)),
    ("vLLM", re.compile(r"(?<![a-z0-9_.])vllm(?:[-_]core)?(?:\.exe)?(?![a-z0-9_])", re.IGNORECASE)),
    ("ninfer", re.compile(r"\bninfer(?:[-_]v100)?\b", re.IGNORECASE)),
    ("Volta Forever", re.compile(r"\bvolta[-_\s]+forever\b", re.IGNORECASE)),
    ("MLX", re.compile(r"\b(?:rapid[-_]?mlx|vllm[-_]?mlx|omlx|mlx[-_]?lm|mlx)\b", re.IGNORECASE)),
    ("TurboQuant", re.compile(r"\b(?:multi[-_]?)?turboquant\b", re.IGNORECASE)),
    ("DFlash", re.compile(r"\bdflash2?\b", re.IGNORECASE)),
)

# Explicit internal compatibility & R3 tool allowlists (never flagged when matching internal keys/paths).
INTERNAL_ALLOWLIST_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ai\.cosmic\.vllm"),
    re.compile(r"/vllm-tunnel/|\\/vllm-tunnel\\/"),
    re.compile(r"cosmic\.vllm\.authorized-site"),
    re.compile(r"cosmic-vllm\.desktop"),
    re.compile(r"Icon=cosmic-vllm"),
    re.compile(r"cosmicvllm", re.IGNORECASE),
    re.compile(r"COSMIC_LLAMACPP_BIN"),
    re.compile(r"metal-core[\"'),\s]+[\"']llama-server"),
    re.compile(r"Cosmic vLLM\.app"),
    re.compile(r'join\(appData,\s*"Cosmic vLLM"\)'),
    # Scrubber regex definitions themselves
    re.compile(r"CUSTOMER_TEXT_RULES|_CUSTOMER_SCRUB_RULES|_DEBRAND_RULES|_LOG_REDACTIONS"),
    # Legacy fallback compatibility checks on frontend/backend boundaries
    re.compile(r"runtime_label\s*===\s*[\"']llama\.cpp[\"']"),
    re.compile(r"\b(?:freetoken_bin|strata_bin|strata_data_dir|vllm_python|llamacpp_bin|kt_bin)\b"),
    # Internal engine_id / driver / format / type keys & filename filters
    re.compile(r"""["'](?:vllm|mlx|ninfer|dflash|turboquant|llama_cpp|kt|strata|freetoken|ktransformers|ggml)["']"""),
    re.compile(r"^\s*(?:vllm|vllm_core|turboquant_ready|turboquant)\s*[:?]"),
    re.compile(r"selectedEngine\s*===\s*[\"']vllm[\"']|engineId\s*===\s*[\"']vllm[\"']|case\s+[\"']vllm[\"']"),
    re.compile(r"format\s*===\s*[\"'](?:mlx|ninfer)[\"']"),
    re.compile(r"dflash\[-_\]\|-dflash\\\."),
)

PS1_ALLOWLIST_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\ai\.cosmic\.vllm"),
    re.compile(r"ai\.cosmic\.vllm"),
    re.compile(r"CommandLine\s+-match\s+'cosmicvllm'"),
    re.compile(r"cosmicvllm", re.IGNORECASE),
)


def find_denylist_hits(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for label, pat in DENYLIST_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append((label, m.group(0)))
    return hits


def _scan_tsx_ts_file(path: Path, *, allow_internal_keys: bool = True) -> list[str]:
    findings: list[str] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_scrubber_block = False
    in_block_comment = False

    for lineno, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_block_comment = True
            continue
        if stripped.startswith("//") or stripped.startswith("import ") or stripped.startswith("export type "):
            continue

        if "CUSTOMER_TEXT_RULES" in raw or "_CUSTOMER_SCRUB_RULES" in raw or "_DEBRAND_RULES" in raw:
            in_scrubber_block = True
        if in_scrubber_block:
            if stripped in ("];", ");", ")"):
                in_scrubber_block = False
            continue

        code_no_comment = re.sub(r"(?<!:)//.*$", "", raw)
        if allow_internal_keys:
            cleaned = code_no_comment
            for p in INTERNAL_ALLOWLIST_LINE_PATTERNS:
                cleaned = p.sub(" ", cleaned)
        else:
            cleaned = code_no_comment

        for label, matched in find_denylist_hits(cleaned):
            findings.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: [{label}] matched `{matched}` in `{stripped[:120]}`")
    return findings


def audit_desktop_src() -> list[str]:
    findings: list[str] = []
    src_dir = REPO_ROOT / "desktop" / "src"
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and p.suffix in {".ts", ".tsx"}:
            findings.extend(_scan_tsx_ts_file(p, allow_internal_keys=True))
    return findings


def audit_desktop_electron() -> list[str]:
    findings: list[str] = []
    elec_dir = REPO_ROOT / "desktop" / "electron"
    for p in sorted(elec_dir.rglob("*.ts")):
        findings.extend(_scan_tsx_ts_file(p, allow_internal_keys=True))
    return findings


def audit_windows_installer() -> list[str]:
    findings: list[str] = []
    inst_dir = REPO_ROOT / "desktop" / "build" / "installer"

    # 1. CosmicSetup.nsi
    nsi = inst_dir / "CosmicSetup.nsi"
    nsi_text = nsi.read_text(encoding="utf-8")
    if "$_" in nsi_text.replace("$$_", ""):
        findings.append(f"{nsi.relative_to(REPO_ROOT)}:1: Unescaped PowerShell `$_` detected (must be `$$_` in NSIS)")
    for lineno, raw in enumerate(nsi_text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(";"):
            continue
        cleaned = stripped
        for pat in (
            r'taskkill\s+/F\s+/IM\s+"Cosmic vLLM\.exe"',
            r'taskkill\s+/F\s+/IM\s+"CosmicVLLM\.exe"',
            r'Delete\s+"\$DESKTOP\\Cosmic vLLM\.lnk"',
            r'Delete\s+"\$SMPROGRAMS\\Cosmic vLLM\.lnk"',
            r'Delete\s+"\$DESKTOP\\CosmicVLLM\.lnk"',
            r'Delete\s+"\$SMPROGRAMS\\CosmicVLLM\.lnk"',
            r"ai\.cosmic\.vllm",
        ):
            cleaned = re.sub(pat, " ", cleaned)
        for label, matched in find_denylist_hits(cleaned):
            findings.append(f"{nsi.relative_to(REPO_ROOT)}:{lineno}: [{label}] matched `{matched}` in `{stripped[:120]}`")

    # 2. CosmicInstallerUI.ps1 (must have UTF-8 BOM and zero customer-visible legacy terms)
    ps1 = inst_dir / "CosmicInstallerUI.ps1"
    raw_bytes = ps1.read_bytes()
    if not raw_bytes.startswith(b"\xef\xbb\xbf"):
        findings.append(f"{ps1.relative_to(REPO_ROOT)}:1: Missing UTF-8 BOM required by PowerShell 5.1")
    ps1_text = raw_bytes.decode("utf-8-sig")
    for lineno, raw in enumerate(ps1_text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned = stripped
        for p in PS1_ALLOWLIST_TOKEN_PATTERNS:
            cleaned = p.sub(" ", cleaned)
        for label, matched in find_denylist_hits(cleaned):
            findings.append(f"{ps1.relative_to(REPO_ROOT)}:{lineno}: [{label}] matched `{matched}` in `{stripped[:120]}`")

    # 3. build-win-installer.mjs
    mjs = inst_dir / "build-win-installer.mjs"
    for lineno, raw in enumerate(mjs.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if stripped.startswith("//"):
            continue
        cleaned = stripped
        for label, matched in find_denylist_hits(cleaned):
            findings.append(f"{mjs.relative_to(REPO_ROOT)}:{lineno}: [{label}] matched `{matched}` in `{stripped[:120]}`")

    return findings


def _walk_customer_strings(obj: Any, path_prefix: str, *, skip_keys: set[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip_keys:
                continue
            out.extend(_walk_customer_strings(v, f"{path_prefix}.{k}", skip_keys=skip_keys))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.extend(_walk_customer_strings(item, f"{path_prefix}[{idx}]", skip_keys=skip_keys))
    elif isinstance(obj, str):
        out.append((path_prefix, obj))
    return out


# Note: "actual_backend" is intentionally NOT in skip_keys so raw driver leaks are caught!
INTERNAL_PAYLOAD_SKIP_KEYS: set[str] = {
    "id",
    "engine_id",
    "requested_engine",
    "recommended_engine",
    "backend_driver",
    "internal_driver",
    "resolved_engine_id",
    "preferred_engines",
    "command",
    "stop_command",
    "env",
    "path",
    "binary",
    "backend_url",
    "download_url",
    "formats",
    "compatibility_engines",
    "compatible_engines",
    "alt_modelscope_id",
    "web_url",
    "dest_path",
    "url",
    "alternate_urls",
    "owned_by",
    "gpu_uuids",
}


def _check_payload_obj(findings: list[str], label: str, payload: Any, *, extra_skip: set[str] | None = None) -> None:
    skip = INTERNAL_PAYLOAD_SKIP_KEYS | (extra_skip or set())
    for field_path, text in _walk_customer_strings(payload, label, skip_keys=skip):
        cleaned = re.sub(r"/vllm-tunnel/|ai\.cosmic\.vllm|cosmicvllm", " ", text, flags=re.IGNORECASE)
        for term, matched in find_denylist_hits(cleaned):
            findings.append(f"payload:{field_path}: [{term}] matched `{matched}` in `{text[:140]}`")


def audit_simulated_payloads() -> list[str]:
    findings: list[str] = []
    _ensure_optional_stubs()
    from cosmicvllm import (
        benchmarks,
        calculator,
        diagnostic_report,
        gguf,
        hub,
        library,
        plugins,
        quickstart,
        supervisor,
        system_ops,
    )
    from cosmicvllm.config import CosmicConfig
    from cosmicvllm.engines import adapters
    from cosmicvllm.load_timing import scrub_customer_text

    cfg = CosmicConfig()
    hw_linux = {
        "os": "linux",
        "is_apple_silicon": False,
        "gpus": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "compute_available": True, "gpu_uuid": "GPU-0"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "compute_available": True, "gpu_uuid": "GPU-1"},
        ],
        "total_vram_gib": 80.0,
        "free_vram_gib": 78.0,
        "ram": {"total_gib": 128.0, "available_gib": 96.0},
        "cpu_cores": 32,
        "gpu_available": True,
    }
    hw_apple = {
        "os": "macos",
        "is_apple_silicon": True,
        "gpus": [{"index": 0, "name": "Apple M4 Max", "vram_total_mib": 65536, "vram_free_mib": 50000}],
        "total_vram_gib": 64.0,
        "ram": {"total_gib": 64.0, "available_gib": 50.0},
    }
    sample_gguf = {
        "id": "qwen3-30b-q4",
        "name": "Qwen3-30B-A3B-Q4_K_M",
        "path": "/models/Qwen3-30B-A3B-Q4_K_M.gguf",
        "format": "gguf",
        "architecture": "qwen3moe",
        "is_moe": True,
        "size_gib": 18.5,
        "complete_shards": True,
        "host_cards": hw_linux["gpus"],
        "host_vram_gib": 80.0,
        "host_free_vram_gib": 78.0,
        "host_gpu_available": True,
    }

    for edition in ("linux", "windows", "macos"):
        _check_payload_obj(findings, f"get_performance_modes({edition})", adapters.get_performance_modes(edition))
        _check_payload_obj(findings, f"detect_all_engines({edition})", adapters.detect_all_engines(cfg, edition=edition))
        _check_payload_obj(findings, f"get_addons({edition})", plugins.get_addons(cfg, hw_linux, edition=edition))
        _check_payload_obj(findings, f"get_companion_tools({edition})", plugins.get_companion_tools(cfg, edition=edition))
        _check_payload_obj(
            findings,
            f"calculator({edition})",
            calculator.estimate_hardware_performance(
                gpu_model="apple_m4_max_64g" if edition == "macos" else "rtx_4090_48g",
                edition=edition,
            ),
        )
        qs_hw = hw_apple if edition == "macos" else hw_linux
        qs_items = quickstart.recommendations([sample_gguf], qs_hw, cfg)
        _check_payload_obj(findings, f"quickstart({edition})", [s.public for s in qs_items])

    for eng in ("auto", "cosmic_turbo", "cosmic_compress", "cosmic_universe", "cosmic_hyper", "standard", "vllm"):
        _check_payload_obj(
            findings,
            f"preview_load_plan({eng})",
            adapters.preview_load_plan(sample_gguf, cfg, hw_linux, engine_override=eng),
        )

    # ModelSlot.to_dict() across every internal driver — including options.actual_backend!
    driver_pairs = [
        ("cosmic_turbo", "turbo_core"),
        ("cosmic_compress", "compress_core"),
        ("cosmic_universe", "universe_core"),
        ("cosmic_hyper", "hyper_core"),
        ("standard", "native_cuda_core"),
        ("vllm", "vllm_core"),
        ("cosmic_turbo", "cosmic_apple_mlx"),
    ]
    for eng_id, drv in driver_pairs:
        spec = adapters.EngineLaunchSpec(
            engine_id=eng_id,
            internal_driver=drv,
            command=["/opt/runtime/worker"],
            port=18080,
            resolved_options={
                "actual_backend": drv,
                "context_length": 8192,
                "plan_summary": "Cosmic 调度规划",
                "plan_warning": "",
            },
        )
        slot = supervisor.ModelSlot("s1", spec, sample_gguf, "balanced")
        slot.error = "FreeToken / Strata / KTransformers / llama-server / vLLM error"
        slot.error_tail = ["strata.py failed", "llama-cli exit 1"]
        _check_payload_obj(findings, f"ModelSlot.to_dict({eng_id},{drv})", slot.to_dict(is_primary=True))

    # gguf.DFLASH_MESSAGE
    _check_payload_obj(findings, "gguf.DFLASH_MESSAGE", gguf.DFLASH_MESSAGE)

    # library.py quant & tier labels on Apple Silicon unified memory folder
    with tempfile.TemporaryDirectory() as td:
        apple_dir = Path(td) / "Qwen3-4B-4bit"
        apple_dir.mkdir()
        (apple_dir / "config.json").write_text(
            json.dumps({
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "num_key_value_heads": 8,
                "max_position_embeddings": 40960,
                "quantization": {"bits": 4, "group_size": 64},
            }),
            encoding="utf-8",
        )
        (apple_dir / "model.safetensors").write_bytes(b"\x00" * 1024)
        scanned = library.scan_library([td], hw_apple)
        _check_payload_obj(findings, "library.scan_library(apple)", scanned, extra_skip={"format"})

    # system_ops.list_gpu_and_ai_processes() categories
    fake_procs = [
        {"pid": 9001, "name": "python3", "cmdline": "python3 -m vllm.entrypoints.openai.api_server", "ram_mib": 100.0, "cpu_pct": 1.0},
        {"pid": 9002, "name": "llama-server", "cmdline": "/usr/local/bin/llama-server -m model.gguf", "ram_mib": 100.0, "cpu_pct": 1.0},
        {"pid": 9003, "name": "python3", "cmdline": "ktransformers --port 18080", "ram_mib": 100.0, "cpu_pct": 1.0},
        {"pid": 9004, "name": "python3", "cmdline": "freetoken serve --model-path x", "ram_mib": 100.0, "cpu_pct": 1.0},
    ]
    with (
        patch.object(system_ops, "_query_nvidia_compute_apps", return_value={}),
        patch.object(system_ops, "_scan_os_processes", return_value=fake_procs),
    ):
        proc_payload = system_ops.list_gpu_and_ai_processes()
    _check_payload_obj(findings, "system_ops.list_gpu_and_ai_processes", proc_payload, extra_skip={"name"})

    # hub.get_featured_models() & hub.search_github()
    with patch.object(hub, "_fetch_remote_featured_override", return_value=None):
        _check_payload_obj(findings, "hub.get_featured_models(apple)", hub.get_featured_models(hw_apple))
        _check_payload_obj(findings, "hub.get_featured_models(linux)", hub.get_featured_models(hw_linux))

    gh_fake = json.dumps({
        "total_count": 1,
        "items": [{
            "full_name": "org/demo-model-gguf",
            "owner": {"login": "org", "avatar_url": ""},
            "name": "demo-model-gguf",
            "description": "Open-weights quantized model repository",
            "topics": ["gguf", "vllm", "llama.cpp", "llama-cpp", "mlx", "ktransformers", "freetoken", "strata", "turboquant", "dflash"],
            "forks_count": 10,
            "stargazers_count": 100,
            "license": {"spdx_id": "MIT"},
            "updated_at": "2026-01-01T00:00:00Z",
        }],
    }).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    with patch.object(hub, "open_url_resilient", return_value=_FakeResp(gh_fake)):
        _check_payload_obj(findings, "hub.search_github", hub.search_github("demo"))

    # Scrubbers & benchmark formatters must erase every denylisted term
    dirty = (
        "Cosmic vLLM running Strata FreeToken Free Token KTransformers kt-kernel "
        "llama.cpp llama-server llama-cli ggml ik_llama vLLM ninfer Volta Forever "
        "volta-forever MLX TurboQuant DFlash"
    )
    bench_report = {
        "timestamp": "2026-12-23T00:00:00Z",
        "model_id": "demo",
        "model_name": "Qwen3-30B-A3B",
        "gpu_ids": "0,1",
        "context_length": 4096,
        "max_tokens": 256,
        "warmup_runs": 1,
        "prompt_count": 3,
        "best_cosmic_engine": "cosmic_turbo",
        "best_decode_tps": 320.0,
        "target_300_tps_met": True,
        "avg_speedup_vs_standard_pct": 85.0,
        "results": [
            {"engine_id": "cosmic_turbo", "display_name": "FreeToken", "status": "ok", "error": dirty},
            {"engine_id": "standard", "display_name": "llama.cpp", "status": "ok", "error": ""},
            {"engine_id": "vllm", "display_name": "vLLM", "status": "ok", "error": ""},
        ],
    }
    _check_payload_obj(findings, "benchmarks.format_debranded_summary", benchmarks.format_debranded_summary(bench_report))
    for fn_name, scrubbed in (
        ("load_timing.scrub_customer_text", scrub_customer_text(dirty)),
        ("supervisor._sanitize_log", supervisor._sanitize_log(dirty)),
        ("diagnostic_report.scrub_report_text", diagnostic_report.scrub_report_text(dirty)),
        ("benchmarks._debrand_text", benchmarks._debrand_text(dirty)),
    ):
        for term, matched in find_denylist_hits(scrubbed):
            findings.append(f"scrubber:{fn_name}: [{term}] leaked `{matched}` in `{scrubbed}`")

    # Verify R3 required tool names remain intact in get_companion_tools + get_addons
    expected_r3_tools = {
        "NVIDIA DCGM",
        "GPU Burn",
        "ToDesk",
        "Tailscale",
        "Cosmic",
        "ChatGPT",
        "Codex",
        "CC Switch",
        "Claude Code",
        "Antigravity",
        "Open Codex",
    }
    present_names = {
        *(item.get("name", "") for item in plugins.get_addons(cfg, hw_linux, edition="linux")),
        *(item.get("name", "") for item in plugins.get_companion_tools(cfg, edition="linux")),
    }
    for req_name in sorted(expected_r3_tools):
        if not any(req_name.lower() in n.lower() for n in present_names):
            findings.append(f"r3_tools: missing required tool name `{req_name}` in {sorted(present_names)}")

    return findings


def audit_live_api_payloads() -> list[str]:
    """Audit live FastAPI TestClient responses when fastapi + httpx are available."""
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx") is None:
        return []
    findings: list[str] = []
    from fastapi.testclient import TestClient
    from cosmicvllm import api, downloads, gguf, supervisor

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "config.json").write_text(json.dumps({
            "cosmic_account": {"logged_in": True, "account_id": "audit-user", "site": "cn"},
            "tunnel_enabled": False,
            "auto_bind_cloud": False,
        }), encoding="utf-8")
        # Seed a GGUF file + a historical DFlash download task
        gguf_path = root / "Qwen3-8B-Q4_K_M.gguf"
        gguf_path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + b"\x00" * 1024)
        draft_path = root / "draft-q4.gguf"
        arch_bytes = b"dflash"
        draft_path.write_bytes(
            struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
            + struct.pack("<Q", len(b"general.architecture")) + b"general.architecture"
            + struct.pack("<I", 8)
            + struct.pack("<Q", len(arch_bytes)) + arch_bytes
        )
        (root / "downloads.json").write_text(json.dumps([{
            "id": "dl-audit-1",
            "source": "modelscope",
            "repo_id": "org/demo",
            "filename": "draft-q4.gguf",
            "url": "https://example.invalid/draft-q4.gguf",
            "dest_path": str(draft_path),
            "status": "failed",
            "blocked_reason": gguf.DFLASH_MESSAGE,
        }]), encoding="utf-8")

        ready_slots = [{
            "slot_id": "s-audit",
            "served_model_id": "Qwen3-8B-Q4_K_M",
            "engine_id": "cosmic_turbo",
            "backend_driver": "turbo_core",
            "backend_name": "Cosmic 极速引擎",
            "engine_label": "速度模式 · Cosmic 极速引擎",
            "status": "ready",
            "verified_ready": True,
        }]
        with (
            patch.object(api, "get_hardware_snapshot", return_value={"os": "linux", "gpus": [], "ram": {"total_gib": 32, "available_gib": 24}}),
            patch.object(supervisor.RuntimeSupervisor, "ready_slots", return_value=ready_slots),
        ):
            with TestClient(api.create_app(data_dir=root), client=("127.0.0.1", 50000)) as client:
                for route in (
                    "/v1/models",
                    "/api/library",
                    "/api/downloads",
                    "/api/system/processes",
                    "/api/addons",
                    "/api/plugins",
                    "/api/engines",
                ):
                    resp = client.get(route)
                    if resp.status_code != 200:
                        findings.append(f"live_api:{route}: unexpected status {resp.status_code}")
                        continue
                    _check_payload_obj(findings, f"live_api:{route}", resp.json(), extra_skip={"format"})
    return findings


def main() -> int:
    all_findings: list[str] = []
    all_findings.extend(audit_desktop_src())
    all_findings.extend(audit_desktop_electron())
    all_findings.extend(audit_windows_installer())
    all_findings.extend(audit_simulated_payloads())
    all_findings.extend(audit_live_api_payloads())

    if all_findings:
        print(f"[audit_debrand] FAILED with {len(all_findings)} finding(s):", file=sys.stderr)
        for item in all_findings:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("[audit_debrand] PASS: 0 denylisted leaks across desktop/src, electron, Windows installer, simulated payloads, and live API endpoints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
