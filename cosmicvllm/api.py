from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import base64
import collections
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import httpx
from .stream_usage import CompletionStats
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, remote_access as access
from .benchmarks import BenchmarkSuiteRunner
from .diagnostic_report import LocalModelRequiredError, LocalReportError, generate_local_diagnostic_report
from .gpu_checks import GpuIsolationConflictError
from .hardware_diagnostics import HardwareDiagnostics, load_latest_telemetry
from .load_timing import format_engine_display, scrub_customer_text
from .dashboard import summary as dashboard_summary
from .upstream import close_stream
from .calculator import estimate_hardware_performance
from .config import ConfigStore, resolve_relay_origins
from .bot_import import ImportConflict, verified_remote
from .downloads import AuxiliaryWeightError, DownloadManager, open_url_resilient
from .engines.adapters import (
    GPU_REQUIRED_ERROR,
    detect_all_engines,
    engine_display_name,
    estimate_mode_speeds,
    get_performance_modes,
    preview_load_plan,
    resolve_edition,
)
from .finetune import AppleMlxFinetuneManager, LlamaFactoryManager, recommend_finetune_preset
from .hardware import get_hardware_snapshot
from .parallel import launch_cards, selected_hardware, test_multi_gpu_configuration
from .hub import (
    get_featured_models,
    list_github_files,
    list_huggingface_files,
    list_modelscope_files,
    pick_recommended_file,
    search_github,
    search_huggingface,
    search_modelscope,
)
from .library import (
    SHARD_RE,
    add_library_path,
    default_library_index_path,
    remove_library_path,
    scan_library,
    scan_library_with_index,
    scan_machine_models,
)
from .media_studio import MediaStudioManager
from .plugins import (
    ADDON_TASKS,
    calc_turboquant_vram,
    check_nvidia_driver,
    execute_env_action,
    get_addons,
    get_all_plugins,
    get_doctor_report,
    install_addon,
    install_companion_tool,
)
from .runtimes import get_install_states, install_engine_async, probe_cosmic_hyper_status
from .supervisor import RuntimeSupervisor
from .system_ops import (
    clear_vram_processes,
    list_gpu_and_ai_processes,
    list_installed_runtimes,
    uninstall_runtime,
)

_DEFAULT_SCAN_LIBRARY = scan_library
from .tunnel import (
    COSMIC_API_SITES,
    DesktopLoginError,
    CosmicTunnelManager,
    detect_preferred_site,
    exchange_cosmicapi_oauth,
    fetch_cosmic_profile,
    import_to_local_cosmic_bot,
    cancel_cosmicapi_oauth,
    start_cosmicapi_oauth,
    sync_local_vllm_usage_to_cloud,
    unbind_cloud_compute_channel,
    revoke_cosmic_session,
    update_cosmic_display_name,
    upload_cosmic_avatar,
)
from .usage import UsageLedger, estimate_text_tokens


class LoadRequest(BaseModel):
    model_id: str
    mode: str = "balanced"
    engine: str | None = "auto"
    context_length: int | None = None
    kv_cache: str | None = None
    speculative: bool | None = None
    engine_config: dict[str, Any] | None = None
    keep_existing: bool = False
    gpu_ids: str | None = None
    allow_cpu_fallback: bool = False


class DiagnosticRequest(BaseModel, extra="forbid"):
    scope: Literal["all", "gpu", "psu", "cpu", "memory", "disk", "board"] = "all"
    volume: Literal["data", "models"] = "data"
    gpu_uuids: list[str] = Field(default_factory=list, max_length=16)
    gpu_tool: Literal["auto", "dcgm", "gpu_burn", "both"] = "auto"
    psu_duration_s: int = Field(default=35, ge=15, le=120)
    gpu_burn_duration_s: int = Field(default=30, ge=5, le=600)
    gpu_burn_isolated: bool = False
    force_isolate: bool = False


class GpuDiagnosticRequest(BaseModel, extra="forbid"):
    scope: Literal["gpu_burn", "dcgm"]
    gpu_uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
    confirmation: Literal["run-single-gpu-load"]
    gpu_burn_duration_s: int = Field(default=30, ge=5, le=600)
    gpu_burn_isolated: bool = False
    force_isolate: bool = False


class DiagnosticReportRequest(BaseModel):
    job_id: str | None = None
    slot_id: str | None = None
    auto_load_model_id: str | None = None


class BenchmarkSuiteRequest(BaseModel):
    model_id: str
    engines: list[str] | None = None
    gpu_ids: str | None = None
    context_length: int = Field(default=8192, ge=512, le=1048576)
    max_tokens: int = Field(default=256, ge=16, le=4096)
    warmup_runs: int = Field(default=1, ge=0, le=5)
    prompts: list[str] | None = None
    lmstudio_baseline_json: str | None = None
    include_lmstudio: bool = True
    debranded: bool = True


class MultiGpuTestRequest(BaseModel):
    gpu_ids: str | None = None
    engine: str = "standard"


class LibraryScanMachineRequest(BaseModel):
    extra_roots: list[str] | None = None
    max_seconds: float = 12.0


class LibraryAddPathRequest(BaseModel):
    path: str


class ClearVramRequest(BaseModel):
    slot_id: str | None = None
    pids: list[int] | None = None


class UninstallRuntimeRequest(BaseModel):
    target: str
    kill_processes: bool = True


class EnvActionRequest(BaseModel):
    target: str
    action: str
    version: str = ""
    cuda_path: str = ""
    driver_plan: str = ""
    sudo_password: str = ""
    edition: str | None = None


class QuickLaunchRequest(BaseModel):
    choice_id: str
    model_id: str | None = None
    confirm_cpu: bool = False


class EjectRequest(BaseModel):
    slot_id: str | None = None


class SetPrimarySlotRequest(BaseModel):
    slot_id: str


class PlanPreviewRequest(BaseModel):
    gpu_ids: str | None = None
    model_id: str
    mode: str = "balanced"
    engine: str | None = "auto"
    context_length: int | None = None
    kv_cache: str | None = None
    engine_config: dict[str, Any] | None = None


class ApiKeyCreateRequest(BaseModel):
    name: str = ""


class DownloadStartRequest(BaseModel):
    source: str
    repo_id: str
    filename: str
    url: str
    total_bytes: int = 0
    expected_sha256: str = ""
    dest_dir: str | None = None
    avatar_url: str = ""
    alternate_urls: list[str] = Field(default_factory=list)
    group_id: str = ""
    allow_companion: bool = False


class DownloadGroupStartRequest(BaseModel):
    source: str = "modelscope"
    repo_id: str
    files: list[dict[str, Any]]
    dest_dir: str | None = None
    avatar_url: str = ""
    group_id: str = ""


class TurboQuantCalcRequest(BaseModel):
    layers: int = 64
    kv_heads: int = 8
    head_dim: int = 128
    context_tokens: int = 32768


class HardwareCalcRequest(BaseModel):
    gpu_model: str = "rtx_3080_20g"
    gpu_count: int = 1
    ram_gb: int = 128
    pcie_gen: int | str = 4
    ram_type: str = "ddr5"
    ram_channels: int = 4
    ssd_gb: int = 1000
    hdd_gb: int = 4000
    hdd_tb: float | None = None
    quant_level: str = "q4"
    concurrency: int = 1
    context_k: int = 8
    context_tier: str = "custom"
    linux_gpu_unlock: bool = False
    edition: str | None = None
    arch_filter: str = "all"
    inference_mode: str = "auto"
    custom_params_b: float | None = None
    custom_weight_gib: float | None = None
    custom_is_moe: bool = False
    custom_active_b: float | None = None
    extra_gpus: list[dict[str, Any]] | None = None


class ProfileUpdateRequest(BaseModel):
    display_name: str = ""


class AvatarUploadRequest(BaseModel):
    data_url: str = ""
    filename: str = "avatar.png"


class AccountSwitchSiteRequest(BaseModel):
    site: str = "cn"
    return_to_app: bool = False


class AddonInstallRequest(BaseModel):
    addon_id: str
    driver_plan: str = ""
    edition: str | None = None
    sudo_password: str = ""


class QuickDownloadRequest(BaseModel):
    source: str = "modelscope"
    repo_id: str
    preferred_file: str = ""
    reference_bytes: int | None = None
    avatar_url: str = ""


class EngineInstallRequest(BaseModel):
    engine_id: str


class FinetuneStartRequest(BaseModel):
    port: int = 7860
    auto_eject_runtime: bool = True


class FinetuneSampleRequest(BaseModel):
    paradigm: str = "sft"
    edition: str | None = None


class FinetuneDatasetUploadRequest(BaseModel):
    filename: str
    content_base64: str
    paradigm: str = "sft"
    edition: str | None = None


class FinetuneTrainRequest(BaseModel):
    paradigm: str = "sft"
    model_path: str
    model_name: str = ""
    data_dir: str
    train_type: str = "lora"
    distributed: str = "auto"
    gpu_ids: str = ""
    epochs: float = 2.0
    max_steps: int = -1
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 1e-4
    max_length: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: str = "all-linear"
    warmup_ratio: float = 0.05
    save_steps: int = 50
    eval_steps: int = 50
    precision: str = "bf16"
    grad_checkpoint: bool = True
    use_fast_kernel: bool = True
    reward_funcs: list[str] | None = None
    custom_reward_code: str = ""
    num_generations: int = 4
    beta: float = 0.04
    temperature: float = 0.9
    max_completion_length: int = 1024
    use_vllm_rollout: bool = False
    freeze_vit: bool = True
    extra_args: str = ""
    auto_eject_runtime: bool = True


class FinetuneFuseRequest(BaseModel):
    output_name: str = ""
    edition: str | None = None


class AppleFinetuneTrainRequest(BaseModel):
    model_path: str
    model_name: str = ""
    data_dir: str
    paradigm: str = "sft"
    fine_tune_type: str = "lora"
    iters: int = 60
    batch_size: int = 1
    learning_rate: float = 1e-4
    num_layers: int = 8
    max_seq_length: int = 1024
    grad_checkpoint: bool = True
    beta: float = 0.1
    num_generations: int = 4
    temperature: float = 0.8
    max_completion_length: int = 512
    auto_eject_runtime: bool = True


class AppleFinetuneFuseRequest(BaseModel):
    output_name: str = ""


class CosmicBotImportRequest(BaseModel):
    use_tunnel: bool = False


class AccountOAuthStartRequest(BaseModel):
    site: str = "global"
    return_to_app: bool = False


class AccountOAuthStatusRequest(BaseModel):
    state: str
    launch_url: str | None = None


class RemoteUnlockRequest(BaseModel):
    method: str = "pin"
    pin: str = ""
    password: str = ""


class DashboardPasswordRequest(BaseModel):
    password: str


class DashboardPinUpdateRequest(BaseModel):
    pin: str = ""


class CompanionChannelRequest(BaseModel):
    enabled: bool
    label: str = ""


class CloudBindRequest(BaseModel):
    channel_name: str = ""


class RoiSettingsUpdateRequest(BaseModel):
    hardware_cost_cny: float = 0.0


class ChatExtractFileRequest(BaseModel):
    filename: str
    content_base64: str


class AppUpdateDownloadRequest(BaseModel):
    download_url: str
    mirrors: list[str] = []
    version: str = ""
    filename: str = ""
    sha256: str = ""


_COSMIC_UPDATE_MANIFEST_URLS_CN = (
    "https://xn--api-o99fw79b.com/downloads/updates/cosmicvllm.json",
    "https://cosmicagi.cn/downloads/updates/cosmicvllm.json",
    "https://xn--api-o99fw79b.com/downloads/cosmicvllm/latest.json",
    "https://cosmicagi.cn/downloads/cosmicvllm/latest.json",
    "https://cosmicagi.online/downloads/updates/cosmicvllm.json",
)
_COSMIC_UPDATE_MANIFEST_URLS_GLOBAL = (
    "https://cosmicagi.online/downloads/updates/cosmicvllm.json",
    "https://cosmicagi.cn/downloads/updates/cosmicvllm.json",
    "https://xn--api-o99fw79b.com/downloads/updates/cosmicvllm.json",
    "https://cosmicagi.cn/downloads/cosmicvllm/latest.json",
    "https://xn--api-o99fw79b.com/downloads/cosmicvllm/latest.json",
)
_COSMIC_UPDATE_MANIFEST_URLS = _COSMIC_UPDATE_MANIFEST_URLS_CN

_UPDATE_HOSTS = {"cosmicapi.cn", "cosmicagi.cn", "cosmicagi.online", "xn--api-o99fw79b.com"}


def _check_update_url(url: str) -> None:
    p = urllib.parse.urlsplit(url)
    if (p.scheme != "https" or p.netloc not in _UPDATE_HOSTS or not p.path.startswith("/downloads/")
            or p.query or p.fragment or not re.fullmatch(r"/[a-zA-Z0-9._/-]+", p.path)
            or any(part in (".", "..", "") for part in p.path.split("/")[1:])):
        raise ValueError("更新地址不属于官方 HTTPS 下载目录")


def _manual_update(manifest: dict[str, Any], edition: str) -> dict[str, Any] | None:
    """Manual previews are browser links only. They never enter _offers."""
    previews = manifest.get("manualDownloads")
    key = {"windows": "win32-x64", "macos": "darwin-arm64"}.get(edition)
    entry = previews.get(key) if key and isinstance(previews, dict) else None
    if not isinstance(entry, dict) or entry.get("manualOnly") is not True or entry.get("automaticInstall") is not False:
        return None
    version = str(entry.get("version") or "")
    if (not re.fullmatch(r"\d{1,5}\.\d{1,5}\.\d{1,5}", version)
            or _parse_semver(version) <= _parse_semver(__version__)):
        return None
    if edition == "windows":
        kind = "nsis"
        allowed_filenames = (
            f"CosmicFactory-Windows-{version}-x64-Setup.exe",
            f"CosmicVLLM-Windows-{version}-x64-Setup.exe",
        )
    else:
        kind = "dmg"
        allowed_filenames = (
            f"CosmicFactory-macOS-{version}-arm64.dmg",
            f"CosmicVLLM-macOS-{version}-arm64.dmg",
        )
    filename = str(entry.get("filename") or "")
    digest = str(entry.get("sha256") or "").lower()
    if (filename not in allowed_filenames or entry.get("kind") != kind
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        return None
    url = str(entry.get("url") or "")
    try:
        _check_update_url(url)
        if urllib.parse.urlsplit(url).path != f"/downloads/updates/{filename}":
            return None
    except ValueError:
        return None
    return {
        "version": version, "filename": filename, "url": url, "sha256": digest,
        "publisher_signature": str(entry.get("publisherSignature") or "unknown"),
        "notarized": entry.get("notarized") is True,
    }


class _NoUpdateRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("更新地址不允许重定向，请使用官方镜像")


def _open_update(req: urllib.request.Request, timeout: float):
    _check_update_url(req.full_url)
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoUpdateRedirect())
    system = urllib.request.build_opener(_NoUpdateRedirect())
    try:
        return direct.open(req, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except (OSError, urllib.error.URLError) as original:
        try:
            return system.open(req, timeout=timeout)
        except Exception:
            raise original


_MAX_CHAT_FILE_BYTES = 20 * 1024 * 1024
_MAX_EXTRACTED_CHARS = 80_000


def _parse_semver(version: str) -> tuple[int, ...]:
    cleaned = str(version or "").strip().lstrip("vV")
    nums = re.findall(r"\d+", cleaned)
    if not nums:
        return (0, 0, 0)
    parts = [int(n) for n in nums[:4]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _estimate_messages_prompt_tokens(msgs: list[Any]) -> int:
    text_parts: list[str] = []
    image_tokens = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type") or "")
                    if ptype == "text" and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
                    elif ptype in ("image_url", "input_image", "image"):
                        image_tokens += 512
                elif isinstance(part, str):
                    text_parts.append(part)
    return estimate_text_tokens("\n".join(text_parts)) + image_tokens


def _extract_docx_text(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag == "p":
            chunks: list[str] = []
            for sub in elem.iter():
                stag = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
                if stag == "t" and sub.text:
                    chunks.append(sub.text)
                elif stag == "tab":
                    chunks.append("\t")
                elif stag in ("br", "cr"):
                    chunks.append("\n")
            line = "".join(chunks).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _decode_pdf_literal(s: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = s[i + 1]
            esc = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in esc:
                out.append(esc[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = bytes([nxt])
                j = i + 2
                while j < min(n, i + 4) and 48 <= s[j] <= 55:
                    oct_digits += bytes([s[j]])
                    j += 1
                try:
                    out.append(int(oct_digits, 8) & 0xFF)
                except ValueError:
                    pass
                i = j
                continue
            i += 2
            continue
        out.append(ch)
        i += 1
    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="ignore")
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            return out.decode(enc)
        except Exception:
            continue
    return out.decode("utf-8", errors="ignore")


def _extract_pdf_text(raw: bytes) -> str:
    # 1. Prefer pypdf / PyPDF2 / fitz if available in the runtime
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(raw))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        joined = "\n\n".join(p for p in pages if p)
        if joined.strip():
            return joined
    except Exception:
        pass
    try:
        import PyPDF2  # type: ignore
        reader = PyPDF2.PdfReader(io.BytesIO(raw))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        joined = "\n\n".join(p for p in pages if p)
        if joined.strip():
            return joined
    except Exception:
        pass
    try:
        import fitz  # type: ignore
        doc = fitz.open(stream=raw, filetype="pdf")
        pages = [page.get_text("text").strip() for page in doc]
        joined = "\n\n".join(p for p in pages if p)
        if joined.strip():
            return joined
    except Exception:
        pass

    # 2. Pure-stdlib fallback: scan raw & FlateDecode streams for PDF text operators (Tj / TJ)
    streams: list[bytes] = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        blob = m.group(1)
        try:
            streams.append(zlib.decompress(blob))
        except Exception:
            streams.append(blob)

    lines: list[str] = []
    for chunk in streams:
        for bt in re.finditer(rb"BT(.*?)ET", chunk, flags=re.DOTALL):
            seg = bt.group(1)
            parts: list[str] = []
            for lit in re.finditer(rb"\((?:\\.|[^\\()])*\)", seg):
                txt = _decode_pdf_literal(lit.group(0)[1:-1]).strip()
                if txt:
                    parts.append(txt)
            if parts:
                lines.append(" ".join(parts))
    return "\n".join(lines).strip()


def _extract_file_text(filename: str, raw: bytes) -> dict[str, Any]:
    safe_name = os.path.basename(filename or "attachment.txt").strip() or "attachment.txt"
    if len(raw) > _MAX_CHAT_FILE_BYTES:
        raise ValueError(f"文件体积超过 20 MB 上限（当前 {len(raw) / (1024 * 1024):.1f} MB）")
    ext = Path(safe_name).suffix.lower()
    kind = "text"
    text = ""
    if ext == ".docx":
        kind = "docx"
        try:
            text = _extract_docx_text(raw)
        except Exception as e:
            raise ValueError(f"Word 文档 (.docx) 解析失败: {e}")
    elif ext == ".pdf":
        kind = "pdf"
        text = _extract_pdf_text(raw)
        if not text:
            text = "[提示：未从该 PDF 提取到可选中文本，可能是纯图片扫描件，建议截图后直接粘贴图片提问。]"
    else:
        for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
    text = text.replace("\r\n", "\n").strip()
    truncated = len(text) > _MAX_EXTRACTED_CHARS
    if truncated:
        text = text[:_MAX_EXTRACTED_CHARS] + "\n\n...（内容过长，已自动截断至前 80,000 字符）"
    return {
        "ok": True,
        "filename": safe_name,
        "kind": kind,
        "size_bytes": len(raw),
        "char_count": len(text),
        "truncated": truncated,
        "text": text,
    }


def _empty_chat_completion(payload: dict[str, Any]) -> bool:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
            return False
        message = choice.get("message")
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        if isinstance(content, str):
            content = content.strip()
        if content:
            return False
        if any(value for key, value in message.items() if key not in {"role", "content", "name"}):
            return False
    return True


def create_app(data_dir: Path | None = None, *, gateway_port: int | None = None, gateway_host: str = "127.0.0.1") -> FastAPI:
    from .remote_channel import DeviceChannel, identity
    from .tunnel import refresh_cosmic_session

    store = ConfigStore(data_dir)
    store.config.gateway_host = gateway_host
    if gateway_port is not None:
        store.config.gateway_port = gateway_port
    diagnostics = HardwareDiagnostics(data_dir=store.data_dir)

    @asynccontextmanager
    async def channel_lifespan(_):
        channel.start()
        try:
            # Initialize the loop-local transport before the first prompt. This
            # opens no sockets. Keep the lazy retry path for partial installations.
            try:
                _get_local_http()
            except (OSError, RuntimeError, ValueError):
                pass
            yield
        finally:
            try:
                diagnostics.close()
                await channel.close()
            finally:
                client = _loop_http.pop(asyncio.get_running_loop(), None)
                if client is not None:
                    await client.aclose()

    app = FastAPI(title="Cosmic Factory", version=__version__, lifespan=channel_lifespan)
    app.add_middleware(
        CORSMiddleware,
        # Origin:null is used by the signed desktop shell. The gate below also
        # requires the main process's forbidden browser header on actual requests.
        allow_origins=["null"],
        allow_origin_regex=r"http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _authorization_lock = threading.Lock()
    _authorization: dict[str, Any] = {}
    _authorization_seq = [0]

    access_control = access.RemoteAccess()

    def _on_download_complete() -> None:
        """Immediately refresh and persist var/library_index.json whenever any model finishes downloading."""
        try:
            hw_now = get_hardware_snapshot(extra_paths=store.config.model_dirs + [store.config.download_dir])
            scan_library_with_index(
                store.config.model_dirs,
                hw_now,
                downloads.list_tasks(),
                index_path=default_library_index_path(store.data_dir),
            )
        except Exception:
            pass

    supervisor = RuntimeSupervisor(lambda: store.config, on_state_change=None,
                                   timing_path=store.data_dir / "load-timings.json")
    downloads = DownloadManager(store.data_dir, on_complete=_on_download_complete)
    tunnel = CosmicTunnelManager(lambda: store.config, store.update, on_registered=None, gateway_host=gateway_host)
    finetune = LlamaFactoryManager(store.data_dir, download_dir_getter=lambda: store.config.download_dir)
    apple_finetune = AppleMlxFinetuneManager(store.data_dir, download_dir_getter=lambda: store.config.download_dir)
    media_studio = MediaStudioManager(
        store.data_dir,
        on_eject_llm=lambda: supervisor.eject(),
        on_models_change=None,
        config_getter=lambda: store.config,
    )
    usage_ledger = UsageLedger(store.data_dir / "usage_ledger.json")
    _usage_sync_lock = threading.Lock()
    _last_usage_sync_ts = 0.0
    gateway_logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=120)
    _tasks_lock = threading.Lock()
    active_tasks: dict[str, dict[str, Any]] = {}

    def _require_same_login(account: dict[str, Any]) -> dict[str, Any]:
        """Call under access_control.change when committing an asynchronous response."""
        current = dict(store.config.cosmic_account or {})
        fields = ("account_id", "site", "logged_in_at", "username")
        if not current.get("logged_in") or any(account.get(k) != current.get(k) for k in fields):
            raise HTTPException(status_code=409, detail="登录账号已切换，请刷新。")
        return current

    def _persist_account_if_mutated(acc_copy: dict[str, Any]) -> None:
        with access_control.change:
            refreshed = acc_copy.pop("_token_refreshed", False)
            if refreshed or acc_copy.get("cached_quota") is not None:
                cur = dict(store.config.cosmic_account or {})
                if not cur.get("logged_in") or any(
                    cur.get(k) != acc_copy.get(k) for k in ("account_id", "site", "logged_in_at")
                ):
                    return
                for k in (
                    "access_token",
                    "session_cookie",
                    "session_id",
                    "cached_quota",
                    "cached_used_quota",
                    "cached_request_count",
                    "cached_cloud_total_tokens",
                    "cached_cloud_local_vllm_tokens",
                    "cached_cloud_local_vllm_saved_cny",
                    "cached_combined_total_tokens",
                ):
                    if k in {"access_token", "session_cookie", "session_id"} and not refreshed:
                        continue
                    if acc_copy.get(k) is not None:
                        cur[k] = acc_copy[k]
                store.update({"cosmic_account": cur})

    def _push_local_usage_to_cloud(force: bool = False) -> dict[str, Any] | None:
        nonlocal _last_usage_sync_ts
        acc = dict(store.config.cosmic_account or {})
        if not acc.get("logged_in"):
            return None
        now = time.time()
        with _usage_sync_lock:
            if not force and (now - _last_usage_sync_ts) < 25.0:
                return None
            _last_usage_sync_ts = now
        try:
            hw = get_hardware_snapshot()
            gpus = hw.get("gpus") or []
            gpu_sum = f"{len(gpus)}× {gpus[0].get('name', 'GPU')}" if gpus else "CPU"
            summary = usage_ledger.get_summary(hw)
            cloud_data = sync_local_vllm_usage_to_cloud(
                acc,
                device_id=store.config.device_id,
                machine_name=os.environ.get("COMPUTERNAME") or os.uname().nodename if hasattr(os, "uname") else "Cosmic Factory",
                gpu_summary=gpu_sum,
                usage_summary=summary,
            )
            _persist_account_if_mutated(acc)
            if cloud_data is not None:
                usage_ledger.mark_cloud_synced()
            return cloud_data
        except Exception:
            return None

    def _push_local_usage_async(force: bool = False) -> None:
        threading.Thread(target=_push_local_usage_to_cloud, args=(force,), daemon=True).start()

    # Pooled loopback httpx client (avoids per-request Windows SSL cert store allocation & C-heap RSS creep)
    _loop_http: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}

    def _get_local_http() -> httpx.AsyncClient:
        lid = asyncio.get_running_loop()
        cli = _loop_http.get(lid)
        if cli is None or cli.is_closed:
            cli = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=30.0),
                trust_env=False,
                follow_redirects=False,
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
            )
            _loop_http[lid] = cli
        return cli

    def _detect_call_source(request: Request) -> str:
        if request.headers.get("x-cosmic-client") == "workbench":
            return "本地对话"
        if request.headers.get("x-cosmic-request-source") == "tunnel" or request.headers.get("x-cosmic-tunnel-prefix"):
            ua = (request.headers.get("user-agent") or "").lower()
            if "node" in ua or "undici" in ua or "cosmic" in ua or "openai" in ua:
                return "公网穿透 · 奇点智能体"
            return "公网穿透 API"
        host = request.client.host if request.client else ""
        if host in ("127.0.0.1", "::1"):
            return "本机 API"
        return f"局域网 ({host})" if host else "外部 API"

    def _task_start(task_id: str, source: str, path: str, model_id: str, engine_label: str, stream: bool, msg_count: int) -> None:
        now = time.time()
        with _tasks_lock:
            active_tasks[task_id] = {
                "id": task_id,
                "source": source,
                "path": path,
                "model": model_id,
                "engine": engine_label,
                "stream": stream,
                "messages": msg_count,
                "status": "prefill",
                "started_at": now,
                "first_token_at": None,
                "ttft_ms": None,
                "tokens": 0,
                "tps": 0.0,
                "error": "",
            }

    def _task_tick(task_id: str, tokens_delta: int = 0, first_token: bool = False) -> None:
        now = time.time()
        with _tasks_lock:
            t = active_tasks.get(task_id)
            if not t:
                return
            if first_token and t["first_token_at"] is None:
                t["first_token_at"] = now
                t["ttft_ms"] = round((now - t["started_at"]) * 1000.0, 1)
                t["status"] = "generating"
            if tokens_delta > 0:
                t["tokens"] = int(t["tokens"]) + tokens_delta
                gen_s = max(0.05, now - (t["first_token_at"] or t["started_at"]))
                t["tps"] = round(t["tokens"] / gen_s, 1)

    def _task_finish(
        task_id: str,
        status_code: int,
        latency_ms: float,
        ttft_ms: float | None = None,
        tokens: int = 0,
        prompt_tokens: int = 0,
        tps: float = 0.0,
        error: str = "",
    ) -> None:
        with _tasks_lock:
            t = active_tasks.pop(task_id, None)
        if t:
            final_tokens = tokens or int(t.get("tokens") or 0)
            final_prompt = max(0, int(prompt_tokens or 0))
            final_ttft = ttft_ms if ttft_ms is not None else t.get("ttft_ms")
            if final_tokens < 4 or status_code >= 400:
                tps = 0.0
            elif not tps and latency_ms > 50 and t.get("path") != "/v1/chat/completions":
                gen_ms = max(50.0, latency_ms - float(final_ttft or 0.0))
                tps = round(final_tokens / (gen_ms / 1000.0), 1)
            gateway_logs.appendleft({
                "id": task_id,
                "ts": time.time(),
                "source": t.get("source") or "API",
                "path": t.get("path") or "/v1/chat/completions",
                "engine": t.get("engine") or "",
                "model": t.get("model") or "",
                "status": status_code,
                "latency_ms": round(latency_ms, 1),
                "ttft_ms": round(float(final_ttft), 1) if final_ttft is not None else None,
                "prompt_tokens": final_prompt,
                "completion_tokens": final_tokens,
                "tps": round(float(tps), 1) if tps else 0.0,
                "stream": bool(t.get("stream")),
                "error": (error or "")[:240],
            })
            if status_code < 400 and (final_tokens > 0 or final_prompt > 0):
                try:
                    st_now = supervisor.status()
                    m_info = st_now.get("model") if isinstance(st_now.get("model"), dict) else {}
                    usage_ledger.record_inference(
                        model_name=str(t.get("model") or st_now.get("served_model_id") or "local-model"),
                        prompt_tokens=final_prompt,
                        completion_tokens=final_tokens,
                        params_b=float(m_info.get("params_b") or 0.0),
                        size_gib=float(m_info.get("size_gib") or 0.0),
                    )
                    _push_local_usage_async(force=False)
                except Exception:
                    pass

    if store.config.tunnel_enabled:
        try:
            tunnel.start()
        except Exception:
            pass

    def _is_account_logged_in() -> bool:
        return bool((store.config.cosmic_account or {}).get("logged_in"))

    _is_remote_request = access.is_remote

    def _is_remote_unlocked(request: Request) -> bool:
        if not _is_remote_request(request):
            return True
        return _is_account_logged_in() and access_control.check(
            request.cookies.get(access.REMOTE_COOKIE, ""), access.audience(store.config, request),
            touch=request.method not in {"GET", "HEAD"} or request.headers.get("x-cosmic-activity") == "user",
        )

    def _cookie_options(request: Request) -> dict[str, Any]:
        prefix = access._prefix(request)
        return {"path": prefix + "/", "httponly": True, "samesite": "strict",
                "secure": bool(prefix) or request.url.scheme == "https"}

    def _set_remote_cookie(response: Response, request: Request) -> None:
        token = access_control.issue(access.audience(store.config, request), request.cookies.get(access.REMOTE_COOKIE, ""))
        response.set_cookie(access.REMOTE_COOKIE, token, max_age=access.SESSION_MAX_AGE, **_cookie_options(request))

    def _clear_remote_cookie(response: Response, request: Request) -> None:
        access_control.revoke(request.cookies.get(access.REMOTE_COOKIE, ""))
        response.delete_cookie(access.REMOTE_COOKIE, **_cookie_options(request))

    def _mask_identifier(val: str) -> str:
        v = (val or "").strip()
        if not v:
            return ""
        if "@" in v:
            local, dom = v.split("@", 1)
            return (local[:2] + "***@" + dom) if len(local) > 2 else ("***@" + dom)
        if len(v) >= 7 and v.replace("+", "").replace("-", "").isdigit():
            return v[:3] + "****" + v[-4:]
        return v

    def _public_bound_account() -> dict[str, Any] | None:
        acc = store.config.cosmic_account or {}
        if not acc.get("logged_in"):
            return None
        site = "cn" if acc.get("site") == "cn" else "global"
        raw_ident = str(acc.get("login_identifier") or acc.get("phone") or acc.get("email") or acc.get("username") or "")
        return {
            "username": str(acc.get("username") or acc.get("display_name") or "Cosmic 用户"),
            "display_name": str(acc.get("display_name") or acc.get("username") or "Cosmic 用户"),
            "masked_identifier": _mask_identifier(raw_ident),
            "site": site,
            "site_label": "牛来 API" if site == "cn" else "CosmicAPI",
        }

    def _all_valid_api_keys(request: Request) -> set[str]:
        keys: set[str] = set()
        primary = (store.config.api_key or "").strip()
        if primary:
            keys.add(primary)
        for item in (store.config.api_keys or []):
            if isinstance(item, dict):
                if item.get("scope") == "bot_chat":
                    if ((request.method, request.url.path) not in {("GET", "/v1/models"),
                            ("POST", "/v1/chat/completions"), ("POST", "/v1/messages")}
                            or not item.get("owner") or item["owner"] != identity(store.config)):
                        continue
                k = str(item.get("key") or "").strip()
                if k:
                    keys.add(k)
        return keys

    def _has_valid_api_key(request: Request) -> bool:
        valid_keys = _all_valid_api_keys(request)
        if not valid_keys:
            return False
        auth = request.headers.get("authorization") or ""
        bearer = auth[7:].strip() if auth.startswith("Bearer ") else ""
        xkey = (request.headers.get("x-api-key") or "").strip()
        return bool((bearer and bearer in valid_keys) or (xkey and xkey in valid_keys))

    def _is_api_key_controllable_path(path: str, method: str) -> bool:
        """Allow trusted programmatic Cosmic Bot / API callers holding this node's secret API key
        to inspect hardware/library and remotely mount/switch/eject models without browser PIN cookies."""
        if method == "GET":
            return path in {
                "/api/library", "/api/hardware", "/api/engines", "/api/plugins",
                "/api/runtime/status", "/api/runtime/presets", "/api/gateway/live",
                "/api/dashboard/summary",
            }
        return method == "POST" and path in {
            "/api/runtime/plan", "/api/runtime/start", "/api/runtime/load", "/api/runtime/eject",
            "/api/runtime/set-primary", "/api/models/load",
        }

    def _diagnostic_identity():
        a = store.config.cosmic_account or {}
        uid = a.get("account_id") or a.get("username")
        if not a.get("logged_in") or not uid:
            return None
        return (a.get("site"), uid, a.get("session_id"), a.get("logged_in_at"))

    @app.middleware("http")
    async def cosmic_account_login_gate(request: Request, call_next):
        if not access.valid_transport(request, store.config):
            return JSONResponse(status_code=403, content={"detail": "UNTRUSTED_ORIGIN"})
        if request.method == "OPTIONS":
            return await call_next(request)
        path = (request.url.path or "/").rstrip("/") or "/"
        remote = _is_remote_request(request)
        if path.startswith(("/api/", "/v1/", "/finetune-ui")) or path == "/props":
            public = path in {
                "/api/health", "/api/tunnel/status", "/api/account/status", "/api/account/gate-info",
                "/api/account/preferred-site", "/api/account/remote-lock", "/api/account/remote-unlock",
                "/api/account/login-password", "/api/account/login-token",
            }
            if not remote and path.startswith(("/api/account/", "/api/app/update-")):
                public = True
            if remote and not access._prefix(request) and path in ("/api/account/oauth/start", "/api/account/oauth/status", "/api/account/oauth/cancel"):
                return JSONResponse(status_code=403, content={"detail": "请在主机端登录。"})
            if not public:
                if not _is_account_logged_in():
                    return JSONResponse(status_code=401, content={
                        "detail": "COSMIC_AUTH_REQUIRED", "message": "请先在主机端登录并绑定 Cosmic 账号后再进入奇点工厂工作台。"})
                if remote:
                    inference = path.startswith("/v1/") or path == "/props"
                    by_key = (inference or _is_api_key_controllable_path(path, request.method)) and _has_valid_api_key(request)
                    if not by_key and not _is_remote_unlocked(request):
                        return JSONResponse(status_code=401, content={
                            "detail": "REMOTE_UNLOCK_REQUIRED", "message": "远程控制台已锁定，请重新解锁。"})
                    if not inference and access.local_only(path, request.method):
                        return JSONResponse(status_code=403, content={"detail": "请在主机端操作。"})
        if path.startswith("/api/system/diagnostics"):
            request.state.diagnostic_owner = _diagnostic_identity()
        response = await call_next(request)
        if path == "/" or path.startswith(("/api/", "/v1/")):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            if path == "/":
                response.headers["Content-Security-Policy"] = "frame-ancestors 'none'; base-uri 'self'; object-src 'none'"
        return response

    def _hw(force: bool = False) -> dict[str, Any]:
        return get_hardware_snapshot(extra_paths=store.config.model_dirs + [store.config.download_dir], force=force)

    library_index_path = default_library_index_path(store.data_dir)

    def _scan_models(hw: dict[str, Any], *, include_standard_caches: bool | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        if scan_library is not _DEFAULT_SCAN_LIBRARY:
            return scan_library(store.config.model_dirs, hw, downloads.list_tasks()), list(store.config.model_dirs)
        use_std = (data_dir is None) if include_standard_caches is None else bool(include_standard_caches)
        res = scan_library_with_index(
            store.config.model_dirs,
            hw,
            downloads.list_tasks(),
            index_path=library_index_path,
            include_standard_caches=use_std,
        )
        return res["models"], res["model_dirs"]

    def _require_api_key(request: Request) -> None:
        if not _is_remote_request(request) or _is_remote_unlocked(request):
            return
        if _has_valid_api_key(request):
            return
        raise HTTPException(status_code=401, detail="Invalid or missing Cosmic Factory API key")

    # ---------------- Core System & Config ----------------

    @app.api_route("/api/health", methods=["GET", "HEAD"])
    def api_health():
        launch_id = os.environ.get("COSMICVLLM_DESKTOP_LAUNCH_ID", "")
        return {
            **({"desktop_launch_id": launch_id} if re.fullmatch(r"[0-9a-f]{32}", launch_id) else {}),
            "ok": True,
            "product": "CosmicVLLM",
            "version": __version__,
            "edition": resolve_edition(),
            "runtime": supervisor.status()["status"],
            "tunnel_connected": tunnel.status().get("connected", False),
            "account_logged_in": _is_account_logged_in(),
        }

    @app.get("/api/hardware")
    def api_hardware(force: bool = False):
        hw = _hw(force=force)
        # Keep physical telemetry intact. A process may only launch on a subset,
        # possibly in a different order from the driver's display order.
        if hw.get("is_apple_silicon") or "CUDA_VISIBLE_DEVICES" not in os.environ:
            return hw
        allowed = selected_hardware(hw, None)
        return {**hw, "launch_gpu_indices": [g["index"] for g in launch_cards(allowed)]}

    @app.get("/api/doctor")
    def api_doctor(edition: str | None = None):
        return get_doctor_report(store.config, _hw(force=True), edition=edition)

    def _public_config(request: Request):
        data = asdict(store.config)
        data["edition"] = resolve_edition()
        for key in tuple(data):
            if (key in access.DASHBOARD_CONFIG or key in {"cosmic_account", "tunnel_secret", "vllm_python", "strata_data_dir"}
                or key.endswith("_bin") or (_is_remote_request(request) and key in {"api_key", "api_keys", "device_id"})):
                del data[key]
        return data

    @app.get("/api/config")
    def api_get_config(request: Request):
        return _public_config(request)

    @app.patch("/api/config")
    def api_patch_config(patch: dict[str, Any], request: Request):
        for key in tuple(patch):
            if key in access.DASHBOARD_CONFIG or key in {"cosmic_account", "tunnel_secret", "strata_data_dir", "api_keys"} or key.endswith("_bin"):
                patch.pop(key, None)
        store.update(patch)
        return _public_config(request)

    # ---------------- In-App Auto-Update & Chat Document Extraction ----------------

    _update_lock = threading.Lock()
    _download_start = threading.Lock()
    # Only the latest server-validated manifest may grant a download. Never trust a digest supplied by the UI alone.
    _offers: dict[str, tuple] = {}
    _update_state: dict[str, Any] = {
        "status": "idle",  # idle | downloading | ready | error
        "version": "",
        "progress": 0,
        "downloaded_bytes": 0,
        "total_bytes": 0,
        "speed_bps": 0,
        "file_path": "",
        "filename": "",
        "sha256_verified": False,
        "error": "",
    }

    def _update_manifest_urls() -> list[str]:
        env_override = (os.environ.get("COSMICVLLM_UPDATE_URL") or "").strip()
        urls: list[str] = []
        if env_override:
            urls.append(env_override)
        acc_site = str((store.config.cosmic_account or {}).get("site") or "").strip().lower()
        ordered = _COSMIC_UPDATE_MANIFEST_URLS_GLOBAL if acc_site == "global" else _COSMIC_UPDATE_MANIFEST_URLS_CN
        for u in ordered:
            if u not in urls:
                urls.append(u)
        return urls

    @app.get("/api/app/update-check")
    def api_app_update_check(edition: str | None = None):
        ed = resolve_edition(edition)
        with _update_lock:
            _offers.pop(ed, None)
        manifest: dict[str, Any] | None = None
        source_url = ""
        last_err = ""
        for url in _update_manifest_urls():
            try:
                req_obj = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": f"CosmicVLLM/{__version__} ({ed})",
                        "Accept": "application/json",
                        "Cache-Control": "no-cache",
                    },
                )
                with _open_update(req_obj, timeout=4.5) as resp:
                    raw = resp.read(256 * 1024).decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed.get("version"):
                    manifest = parsed
                    source_url = url
                    break
            except Exception as e:
                last_err = str(e)
                continue

        checked_at = int(time.time())
        if not manifest:
            return {
                "ok": True,
                "current_version": __version__,
                "latest_version": __version__,
                "has_update": False,
                "edition": ed,
                "release_notes": "",
                "published_at": "",
                "download_url": "",
                "filename": "",
                "sha256": "",
                "checked_at": checked_at,
                "offline": True,
                "message": "无法连接更新服务器，暂时无法确认是否为最新版本",
                "debug": last_err[:120] if last_err else "",
            }

        latest_version = str(manifest.get("version") or __version__).strip().lstrip("vV")
        has_update = _parse_semver(latest_version) > _parse_semver(__version__)
        assets = manifest.get("assets") or {}
        platforms_map = manifest.get("platforms") or {}
        is_appimage = bool((os.environ.get("APPIMAGE") or "").strip())
        asset = None
        if ed == "linux":
            if is_appimage:
                asset = (platforms_map.get("linux-x64-appimage") if isinstance(platforms_map, dict) else None) or (assets.get("linux") if isinstance(assets, dict) else None)
            else:
                asset = (platforms_map.get("linux-x64-deb") if isinstance(platforms_map, dict) else None) or (assets.get("linux-deb") if isinstance(assets, dict) else None) or (assets.get("linux") if isinstance(assets, dict) else None)
        elif ed == "macos":
            asset = (platforms_map.get("darwin-arm64") if isinstance(platforms_map, dict) else None) or (assets.get("macos") if isinstance(assets, dict) else None)
        else:
            asset = (platforms_map.get("win32-x64") if isinstance(platforms_map, dict) else None) or (assets.get("windows") if isinstance(assets, dict) else None)

        dl_mirrors: list[str] = []
        dl_kind = ""
        if isinstance(asset, str):
            dl_url = asset
            dl_filename = os.path.basename(urllib.parse.urlparse(dl_url).path)
            dl_sha256 = ""
        elif isinstance(asset, dict):
            dl_url = str(asset.get("url") or asset.get("download_url") or "")
            dl_filename = str(asset.get("filename") or os.path.basename(urllib.parse.urlparse(dl_url).path))
            dl_sha256 = str(asset.get("sha256") or "")
            dl_kind = str(asset.get("kind") or "")
            if isinstance(asset.get("mirrors"), list):
                dl_mirrors = [str(m).strip() for m in asset.get("mirrors") if isinstance(m, str) and m.strip()]
            if isinstance(asset.get("version"), str) and asset.get("version").strip():
                latest_version = str(asset.get("version")).strip().lstrip("vV")
                has_update = _parse_semver(latest_version) > _parse_semver(__version__)
        else:
            dl_url = str(manifest.get("download_url") or "")
            dl_filename = os.path.basename(urllib.parse.urlparse(dl_url).path) if dl_url else ""
            dl_sha256 = str(manifest.get("sha256") or "")

        # A manual-only release must not become executable just because an
        # operator also included it under platforms/assets in the manifest.
        preview = _manual_update(manifest, ed)
        duplicate_preview = preview and (
            not dl_url or dl_sha256.lower() == preview["sha256"] or dl_url == preview["url"]
        )
        restricted = duplicate_preview or (isinstance(asset, dict) and (
            asset.get("manualOnly") is True or asset.get("automaticInstall") is False
            or asset.get("publisherSignature") in ("unsigned", "ad-hoc")
            or (ed == "macos" and asset.get("notarized") is False)
        ))
        if restricted:
            has_update = False
            latest_version = __version__
            dl_url, dl_filename, dl_sha256, dl_kind, dl_mirrors = "", "", "", "", []
        manual = preview
        if has_update and manual and _parse_semver(manual["version"]) <= _parse_semver(latest_version):
            manual = None
        if has_update:
            dl_sha256 = dl_sha256.lower()
            allowed_ext = {"windows": (".exe",), "macos": (".dmg",), "linux": (".appimage", ".deb")}[ed]
            try:
                if not re.fullmatch(r"[a-f0-9]{64}", dl_sha256):
                    raise ValueError("缺少有效的 SHA-256 校验值")
                if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9._-]*", dl_filename) or not dl_filename.lower().endswith(allowed_ext):
                    raise ValueError("安装包文件名或系统类型不匹配")
                for address in (dl_url, *dl_mirrors):
                    _check_update_url(address)
                    if not address.lower().endswith(Path(dl_filename).suffix.lower()):
                        raise ValueError("安装包格式与更新清单不一致")
            except ValueError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            with _update_lock:
                _offers[ed] = (dl_url, tuple(dl_mirrors), latest_version, dl_filename, dl_sha256)

        if has_update:
            message = f"发现新版本 v{latest_version}"
        elif manual:
            # Never return the obsolete installer as the download for a newer preview.
            latest_version = manual["version"]
            dl_url, dl_filename, dl_sha256, dl_kind, dl_mirrors = "", "", "", "", []
            message = f"发现手动下载版 v{manual['version']}，当前版本 v{__version__}"
        elif restricted or not dl_url:
            message = f"当前 v{__version__}，暂无适用于本机的自动更新包"
        else:
            message = f"当前已是最新版本 v{__version__}"
        return {
            "ok": True,
            "current_version": __version__,
            "latest_version": latest_version,
            "manual_update": manual,
            "has_update": has_update,
            "edition": ed,
            "release_notes": "" if not has_update else str(
                (asset.get("releaseNotes") if isinstance(asset, dict) else "")
                or ((manifest.get("release_notes") or manifest.get("releaseNotes") or manifest.get("notes"))
                    if latest_version == str(manifest.get("version")).strip().lstrip("vV") else "") or ""
            ),
            "published_at": str(manifest.get("published_at") or manifest.get("releasedAt") or manifest.get("date") or ""),
            "download_url": dl_url,
            "mirrors": dl_mirrors,
            "kind": dl_kind,
            "filename": dl_filename,
            "sha256": dl_sha256,
            "source_url": source_url,
            "checked_at": checked_at,
            "offline": False,
            "message": message,
        }

    @app.get("/api/app/update-status")
    def api_app_update_status():
        with _update_lock:
            return dict(_update_state)

    @app.post("/api/app/update-download")
    def api_app_update_download(req: AppUpdateDownloadRequest):
        with _download_start:
            return _start_update_download(req)

    def _start_update_download(req: AppUpdateDownloadRequest):
        url = req.download_url
        expected_sha = req.sha256.lower()
        offer = (url, tuple(req.mirrors), req.version, req.filename, expected_sha)
        with _update_lock:
            if not re.fullmatch(r"[a-f0-9]{64}", expected_sha) or offer != _offers.get(resolve_edition()):
                raise HTTPException(status_code=400, detail="安装包与本机最新更新清单不一致，请重新检查更新")
            if _update_state.get("status") == "downloading":
                if _update_state.get("sha256") != expected_sha:
                    raise HTTPException(status_code=409, detail="正在下载其他版本")
                return dict(_update_state)

        updates_dir = store.data_dir / "updates"
        updates_dir.mkdir(parents=True, exist_ok=True)
        safe_name = req.filename
        dest_path = updates_dir / safe_name
        tmp_path = updates_dir / f"{safe_name}.{uuid.uuid4().hex}.part"
        if dest_path.is_file() and not dest_path.is_symlink():
            try:
                existing_hash = hashlib.sha256()
                with open(dest_path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        existing_hash.update(chunk)
                if existing_hash.hexdigest().lower() == expected_sha:
                    sz = dest_path.stat().st_size
                    with _update_lock:
                        _update_state.update({
                            "status": "ready",
                            "version": req.version or "",
                            "progress": 100,
                            "downloaded_bytes": sz,
                            "total_bytes": sz,
                            "speed_bps": 0,
                            "file_path": str(dest_path),
                            "filename": safe_name,
                            "sha256_verified": True,
                            "sha256": expected_sha,
                            "error": "",
                        })
                        return dict(_update_state)
            except OSError:
                pass

        # Build ordered candidate URLs with automatic CN/Global mirror failover
        candidate_urls: list[str] = []
        for u in [url, *(req.mirrors or [])]:
            u_clean = (u or "").strip()
            if u_clean and u_clean not in candidate_urls:
                candidate_urls.append(u_clean)
        for origin_a, origin_b in (
            ("https://cosmicagi.cn/downloads/", "https://xn--api-o99fw79b.com/downloads/"),
            ("https://xn--api-o99fw79b.com/downloads/", "https://cosmicagi.cn/downloads/"),
            ("https://cosmicapi.cn/downloads/", "https://xn--api-o99fw79b.com/downloads/"),
            ("https://cosmicapi.cn/downloads/", "https://cosmicagi.cn/downloads/"),
        ):
            if url.startswith(origin_a):
                alt = url.replace(origin_a, origin_b, 1)
                if alt not in candidate_urls:
                    candidate_urls.append(alt)

        # Clean up stale previous update installers in cache
        try:
            for stale in updates_dir.iterdir():
                if stale.is_file() and stale.name not in (safe_name, f"{safe_name}.part") and stale.suffix.lower() in (".exe", ".dmg", ".appimage", ".deb", ".part"):
                    stale.unlink(missing_ok=True)
        except OSError:
            pass

        with _update_lock:
            _update_state.update({
                "status": "downloading",
                "version": req.version or "",
                "progress": 0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_bps": 0,
                "file_path": str(dest_path),
                "filename": safe_name,
                "sha256_verified": False,
                "sha256": expected_sha,
                "error": "",
            })

        def _worker() -> None:
            last_error = ""
            for candidate in candidate_urls:
                t0 = time.monotonic()
                hasher = hashlib.sha256()
                try:
                    req_obj = urllib.request.Request(candidate, headers={"User-Agent": f"CosmicVLLM/{__version__}"})
                    with _open_update(req_obj, timeout=30) as resp:
                        total = int(resp.headers.get("Content-Length") or 0)
                        done = 0
                        with open(tmp_path, "xb") as fh:
                            while True:
                                chunk = resp.read(256 * 1024)
                                if not chunk:
                                    break
                                fh.write(chunk)
                                hasher.update(chunk)
                                done += len(chunk)
                                dt = max(time.monotonic() - t0, 0.05)
                                pct = int(min(99, round(done * 100 / total))) if total > 0 else 50
                                with _update_lock:
                                    _update_state.update({
                                        "downloaded_bytes": done,
                                        "total_bytes": total,
                                        "progress": pct,
                                        "speed_bps": int(done / dt),
                                    })
                    digest = hasher.hexdigest().lower()
                    if digest != expected_sha:
                        tmp_path.unlink(missing_ok=True)
                        last_error = "安装包 SHA-256 校验未通过，已自动切换镜像重试"
                        continue
                    os.replace(tmp_path, dest_path)
                    with _update_lock:
                        _update_state.update({
                            "status": "ready",
                            "progress": 100,
                            "file_path": str(dest_path),
                            "sha256_verified": True,
                            "error": "",
                        })
                    return
                except Exception as e:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    last_error = f"更新包下载失败: {e}"
                    continue

            with _update_lock:
                _update_state.update({
                    "status": "error",
                    "error": last_error or "更新包下载失败，请稍后重试",
                })

        threading.Thread(target=_worker, name="cosmic-updater", daemon=True).start()
        with _update_lock:
            return dict(_update_state)

    @app.post("/api/chat/extract-file")
    def api_chat_extract_file(req: ChatExtractFileRequest):
        b64 = (req.content_base64 or "").strip()
        if "," in b64 and b64.lower().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64, validate=False)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"文件编码无效: {e}")
        try:
            return _extract_file_text(req.filename, raw)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    def _scrub_customer_payload(obj: Any) -> Any:
        text_keys = {
            "summary",
            "warning",
            "error",
            "launch_error",
            "engine_label",
            "backend_display",
            "backend_name",
            "plan_summary",
            "plan_warning",
            "load_stage",
            "speed_note",
            "status_label",
            "tagline",
            "role",
            "description",
            "message",
            "note",
            "name",
            "label",
            "quant",
        }
        preserve_keys = {
            "engine_id",
            "backend_driver",
            "id",
            "product",
            "model_id",
            "served_model_id",
            "slot_id",
            "gpu_ids",
            "binary",
            "url",
            "download_url",
            "web_url",
            "openai_url",
            "anthropic_url",
            "dashboard_url",
            "api_url",
            "command",
            "repo",
            "install_method",
        }
        if isinstance(obj, list):
            return [_scrub_customer_payload(item) for item in obj]
        if isinstance(obj, dict):
            is_companion = obj.get("category") in ("ops_tool", "ai_app")
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k in preserve_keys:
                    out[k] = v
                elif k == "name" and (is_companion or "repo_id" in obj or "path" in obj):
                    out[k] = v
                elif k in text_keys and isinstance(v, str):
                    out[k] = scrub_customer_text(v)
                elif k == "error_tail" and isinstance(v, list):
                    out[k] = [scrub_customer_text(str(x)) for x in v]
                elif isinstance(v, (dict, list)):
                    out[k] = _scrub_customer_payload(v)
                else:
                    out[k] = v
            return out
        return obj

    @app.get("/api/engines")
    def api_engines(edition: str | None = None):
        ed = resolve_edition(edition)
        engines = detect_all_engines(store.config, edition=ed)
        if ed != "macos":
            from .runtimes import dedicated_update_info
            binaries = store.config.resolved_binaries()
            for eng in engines:
                component = {"cosmic_turbo": "freetoken", "cosmic_compress": "strata"}.get(eng["id"])
                if component and binaries.get(component):
                    eng["update"] = dedicated_update_info(eng["id"], binaries[component])
        return _scrub_customer_payload({"edition": ed, "engines": engines, "modes": get_performance_modes(edition=ed)})

    @app.get("/api/engines/install-status")
    def api_engines_install_status():
        return {"tasks": get_install_states()}

    @app.post("/api/engines/install")
    def api_engines_install(req: EngineInstallRequest):
        key = req.engine_id.strip().lower()
        shared = {"cosmic_compress", "cosmic_universe"}
        group = shared if key in shared else {key}
        if key == "cosmic_suite":
            group = shared | {"cosmic_turbo"}
        if resolve_edition() == "macos" and group & (shared | {"cosmic_turbo", "vllm"}):
            group = shared | {"cosmic_turbo", "vllm"}
        if any(s["engine_id"] in group and s["status"] in ("ready", "loading")
               for s in supervisor.status()["slots"]):
            return {"ok": False, "message": "推理引擎正在使用，请卸载此引擎的模型后再更新。"}
        return install_engine_async(req.engine_id, store.config)

    @app.get("/api/plugins")
    def api_plugins(edition: str | None = None):
        return _scrub_customer_payload(get_all_plugins(store.config, _hw(), edition=edition))

    @app.get("/api/addons")
    def api_addons(edition: str | None = None):
        return _scrub_customer_payload({"edition": resolve_edition(edition), "addons": get_addons(store.config, _hw(), edition=edition)})

    @app.post("/api/addons/check-driver")
    def api_check_driver(edition: str | None = None):
        return check_nvidia_driver(_hw(force=True), edition=edition)

    @app.get("/api/addons/tasks")
    def api_addon_tasks():
        return {"tasks": ADDON_TASKS.list_recent()}

    @app.get("/api/addons/tasks/{task_id}")
    def api_addon_task_detail(task_id: str):
        t = ADDON_TASKS.get(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Addon task not found")
        return t

    @app.post("/api/addons/install")
    def api_install_addon(req: AddonInstallRequest, request: Request):
        return install_addon(
            req.addon_id,
            store.config,
            driver_plan=req.driver_plan,
            edition=req.edition,
            sudo_password=req.sudo_password,
            is_remote=_is_remote_request(request),
        )

    @app.post("/api/system/env-action")
    def api_system_env_action(req: EnvActionRequest, request: Request):
        try:
            return execute_env_action(
                target=req.target,
                action=req.action,
                cfg=store.config,
                hw=_hw(force=True),
                config_store=store,
                edition=req.edition,
                version=req.version,
                cuda_path=req.cuda_path,
                sudo_password=req.sudo_password,
                driver_plan=req.driver_plan,
                is_remote=_is_remote_request(request),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/plugins/companion-install")
    def api_install_companion_tool(req: AddonInstallRequest, request: Request):
        try:
            return install_companion_tool(
                req.addon_id,
                store.config,
                edition=req.edition,
                sudo_password=req.sudo_password,
                is_remote=_is_remote_request(request),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/plugins/hyper-core/verify")
    def api_verify_hyper_core():
        return probe_cosmic_hyper_status(store.config, _hw(force=True), force=True)

    # /api/system/ is host-only, including reads. Never accept a path from the client.
    def _diagnostic_owner(request: Request):
        owner = request.state.diagnostic_owner
        if not owner or owner != _diagnostic_identity():
            raise HTTPException(401, detail="COSMIC_AUTH_REQUIRED")
        return owner

    @app.get("/api/system/diagnostics")
    def api_diagnostic_status(request: Request):
        return diagnostics.snapshot(_diagnostic_owner(request))

    @app.get("/api/system/diagnostics/latest")
    def api_diagnostic_latest(request: Request):
        _diagnostic_owner(request)
        tel = diagnostics.latest_telemetry(store.data_dir) or load_latest_telemetry(store.data_dir)
        if not tel:
            return {"available": False, "telemetry": None}
        return {"available": True, "telemetry": tel}

    @app.post("/api/system/diagnostics/report")
    def api_diagnostic_report(req: DiagnosticReportRequest, request: Request):
        owner = _diagnostic_owner(request)
        snap = diagnostics.snapshot(owner)
        telemetry_or_job: dict[str, Any] | None = None
        if req.job_id:
            if snap.get("id") == req.job_id and snap.get("state") not in (None, "idle"):
                telemetry_or_job = snap
            else:
                persisted = load_latest_telemetry(store.data_dir)
                if persisted and (not persisted.get("job_id") or persisted.get("job_id") == req.job_id):
                    telemetry_or_job = persisted
        elif snap.get("state") not in (None, "idle"):
            telemetry_or_job = snap

        def _reload_local_model(model_id: str, prior_slot_config: dict[str, Any] | None = None):
            cfg_dict = prior_slot_config if isinstance(prior_slot_config, dict) else {}
            load_req = LoadRequest(
                model_id=model_id,
                mode=str(cfg_dict.get("mode") or "balanced"),
                engine=str(cfg_dict.get("engine_id") or "auto"),
                context_length=cfg_dict.get("context_length"),
                gpu_ids=cfg_dict.get("gpu_ids") or None,
            )
            try:
                return _load_from_snapshot(load_req, _hw(force=True))
            except HTTPException as exc:
                model_obj = cfg_dict.get("model")
                if isinstance(model_obj, dict) and model_obj.get("path"):
                    return supervisor.load(
                        model=model_obj,
                        mode=load_req.mode,
                        engine_override=load_req.engine,
                        context_length=load_req.context_length,
                        gpu_ids=load_req.gpu_ids,
                    )
                raise LocalReportError(str(exc.detail), status_code=exc.status_code) from exc

        try:
            res = generate_local_diagnostic_report(
                supervisor,
                telemetry_or_job,
                slot_id=req.slot_id or "",
                auto_load_model_id=req.auto_load_model_id or "",
                model_manager=_reload_local_model,
                data_dir=store.data_dir,
            )
            return _scrub_customer_payload(res)
        except LocalModelRequiredError as exc:
            return JSONResponse(status_code=503, content=exc.to_dict())
        except LocalReportError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": scrub_customer_text(exc.message), "code": "LOCAL_REPORT_ERROR"},
            )

    @app.post("/api/system/diagnostics")
    def api_diagnostic_start(req: DiagnosticRequest, request: Request):
        owner = _diagnostic_owner(request)
        directory = store.data_dir if req.volume == "data" else Path(store.config.download_dir or "")
        gpu_targets: list[tuple[int, str]] = []
        if req.gpu_uuids:
            cards = selected_hardware(_hw(force=True), None).get("gpus") or []
            by_uuid = {
                g.get("gpu_uuid"): g for g in cards
                if g.get("gpu_uuid") and not g.get("unified_memory") and g.get("compute_available") is not False
            }
            for u in dict.fromkeys(req.gpu_uuids):
                card = by_uuid.get(u)
                if not card:
                    raise HTTPException(409, detail="显卡清单已变化，请刷新并重新选择目标卡。")
                gpu_targets.append((int(card.get("index", 0)), u))
        if req.scope == "gpu" and not gpu_targets:
            raise HTTPException(400, detail="请至少勾选一张可用显卡后再开始显卡检测。")
        try:
            job = diagnostics.start(
                owner,
                req.scope,
                req.volume,
                directory,
                gpu_targets=gpu_targets or None,
                gpu_tool=req.gpu_tool,
                psu_duration_s=req.psu_duration_s,
                gpu_burn_duration_s=req.gpu_burn_duration_s,
                gpu_burn_isolated=req.gpu_burn_isolated,
                force_isolate=req.force_isolate,
                supervisor=supervisor,
                data_dir=store.data_dir,
            )
        except GpuIsolationConflictError as exc:
            return JSONResponse(status_code=409, content=exc.to_dict())
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        except NotImplementedError:
            raise HTTPException(400, detail="硬件自检支持 Windows 和 Linux（显卡深度检测仅支持 Linux）。") from None
        except RuntimeError:
            raise HTTPException(503, detail="未能启动硬件自检，请稍后重试。") from None
        if job is None:
            raise HTTPException(409, detail="已有检测正在进行，请等待结束。")
        return job

    @app.post("/api/system/diagnostics/gpu")
    def api_gpu_diagnostic_start(req: GpuDiagnosticRequest, request: Request):
        owner = _diagnostic_owner(request)
        # Resolve from the same local inventory as the plugin, never a client-supplied index.
        cards = selected_hardware(_hw(force=True), None).get("gpus") or []
        matches = [g for g in cards if g.get("gpu_uuid") == req.gpu_uuid
                   and not g.get("unified_memory") and g.get("compute_available") is not False]
        if len(matches) != 1:
            raise HTTPException(409, detail="显卡清单已变化，请刷新并重新选择目标卡。")
        try:
            job = diagnostics.start(
                owner,
                req.scope,
                "data",
                store.data_dir,
                gpu_uuid=req.gpu_uuid,
                gpu_index=matches[0].get("index"),
                gpu_burn_duration_s=req.gpu_burn_duration_s,
                gpu_burn_isolated=req.gpu_burn_isolated,
                force_isolate=req.force_isolate,
                supervisor=supervisor,
                data_dir=store.data_dir,
            )
        except GpuIsolationConflictError as exc:
            return JSONResponse(status_code=409, content=exc.to_dict())
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        except NotImplementedError:
            raise HTTPException(400, detail="这两项显卡测试仅支持 Linux。") from None
        except RuntimeError:
            raise HTTPException(503, detail="未能启动显卡检测。") from None
        if job is None:
            raise HTTPException(409, detail="已有检测正在进行，请等待结束。")
        return job

    @app.post("/api/system/diagnostics/{job_id}/stop")
    def api_diagnostic_stop(job_id: str, request: Request):
        job = diagnostics.stop(_diagnostic_owner(request), job_id)
        if job is None:
            raise HTTPException(404, detail="本次自检已结束或已被替换。")
        return job

    @app.post("/api/hardware/test-multi-gpu")
    def api_test_multi_gpu(req: MultiGpuTestRequest | None = None):
        hw = _hw(force=True)
        return test_multi_gpu_configuration(
            hw,
            gpu_ids=req.gpu_ids if req else None,
            engine=req.engine if req else "standard",
        )

    @app.get("/api/system/processes")
    def api_system_processes(force: bool = False):
        data = list_gpu_and_ai_processes(supervisor, cache_ttl=0.0 if force else 5.0)
        data["runtimes"] = list_installed_runtimes(store.config, cache_ttl=0.0 if force else 120.0)
        return _scrub_customer_payload(data)

    @app.post("/api/system/clear-vram")
    def api_system_clear_vram(req: ClearVramRequest):
        try:
            return clear_vram_processes(
                pids=req.pids, slot_id=req.slot_id, supervisor=supervisor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/system/uninstall-runtime")
    def api_system_uninstall_runtime(req: UninstallRuntimeRequest):
        target = req.target
        kill_procs = req.kill_processes
        try:
            return uninstall_runtime(
                target=target,
                cfg=store.config,
                supervisor=supervisor,
                config_store=store,
                also_kill_processes=kill_procs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- Unified Fine-Tune & RL Studio (Win/Linux Cosmic Studio + Apple Silicon Metal RL/VLM) ----------------

    @app.get("/api/finetune/status")
    def api_finetune_status(edition: str | None = None):
        if resolve_edition(edition) == "macos":
            return apple_finetune.status()
        st = finetune.status()
        st.setdefault("backend", "cosmic_studio")
        return st

    @app.get("/api/finetune/preset")
    def api_finetune_preset(edition: str | None = None, paradigm: str = "sft", model_size_gib: float = 8.0):
        ed = resolve_edition(edition)
        return recommend_finetune_preset(_hw(), edition=ed, paradigm=paradigm, model_size_gib=model_size_gib)

    @app.post("/api/finetune/install")
    def api_finetune_install(edition: str | None = None, upgrade_extras: bool = False):
        if resolve_edition(edition) == "macos":
            return apple_finetune.install(upgrade_extras=upgrade_extras)
        return finetune.install()

    @app.post("/api/finetune/sample-dataset")
    def api_finetune_sample(req: FinetuneSampleRequest | None = None, edition: str | None = None):
        p = req.paradigm if req else "sft"
        ed = resolve_edition((req.edition if req and req.edition else None) or edition)
        if ed == "macos":
            return apple_finetune.create_sample_dataset(paradigm=p)
        return finetune.create_sample_dataset(paradigm=p)

    @app.post("/api/finetune/upload-dataset")
    def api_finetune_upload_dataset(req: FinetuneDatasetUploadRequest, edition: str | None = None):
        ed = resolve_edition(req.edition or edition)
        try:
            if ed == "macos":
                return apple_finetune.upload_dataset(req.filename, req.content_base64, paradigm=req.paradigm)
            return finetune.upload_dataset(req.filename, req.content_base64, paradigm=req.paradigm)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/finetune/train")
    def api_finetune_train(req: FinetuneTrainRequest):
        ejected_model: str | None = None
        rt_st = supervisor.status()
        if rt_st.get("status") in ("loading", "ready"):
            active_name = str(rt_st.get("served_model_id") or (rt_st.get("model") or {}).get("name") or "当前推理模型")
            if not req.auto_eject_runtime:
                raise HTTPException(
                    status_code=409,
                    detail=f"VRAM_OCCUPIED: 当前推理模型「{active_name}」正在占用显存，请先卸载模型或开启自动释放显存后再启动训练。",
                )
            supervisor.eject()
            ejected_model = active_name
        try:
            res = finetune.start_train(
                paradigm=req.paradigm,
                model_path=req.model_path,
                model_name=req.model_name,
                data_dir=req.data_dir,
                train_type=req.train_type,
                distributed=req.distributed,
                gpu_ids=req.gpu_ids,
                epochs=req.epochs,
                max_steps=req.max_steps,
                batch_size=req.batch_size,
                grad_accum=req.grad_accum,
                learning_rate=req.learning_rate,
                max_length=req.max_length,
                lora_rank=req.lora_rank,
                lora_alpha=req.lora_alpha,
                target_modules=req.target_modules,
                warmup_ratio=req.warmup_ratio,
                save_steps=req.save_steps,
                eval_steps=req.eval_steps,
                precision=req.precision,
                grad_checkpoint=req.grad_checkpoint,
                use_fast_kernel=req.use_fast_kernel,
                reward_funcs=req.reward_funcs,
                custom_reward_code=req.custom_reward_code,
                num_generations=req.num_generations,
                beta=req.beta,
                temperature=req.temperature,
                max_completion_length=req.max_completion_length,
                use_vllm_rollout=req.use_vllm_rollout,
                freeze_vit=req.freeze_vit,
                extra_args=req.extra_args,
            )
            if ejected_model:
                res["ejected_runtime_model"] = ejected_model
            return _scrub_customer_payload(res)
        except Exception as e:
            raise HTTPException(status_code=400, detail=scrub_customer_text(str(e)))

    @app.post("/api/finetune/fuse")
    def api_finetune_fuse(req: FinetuneFuseRequest, edition: str | None = None):
        ed = resolve_edition(req.edition or edition)
        try:
            if ed == "macos":
                return apple_finetune.fuse_model(output_name=req.output_name)
            return finetune.fuse_model(output_name=req.output_name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/finetune/start")
    def api_finetune_start(req: FinetuneStartRequest):
        ejected_model: str | None = None
        rt_st = supervisor.status()
        if rt_st.get("status") in ("loading", "ready"):
            active_name = str(rt_st.get("served_model_id") or (rt_st.get("model") or {}).get("name") or "当前推理模型")
            if not req.auto_eject_runtime:
                raise HTTPException(
                    status_code=409,
                    detail=f"VRAM_OCCUPIED: 当前推理模型「{active_name}」正在占用显存，请先卸载模型或开启自动释放显存后再启动微调。",
                )
            supervisor.eject()
            ejected_model = active_name
        try:
            res = finetune.start(port=req.port)
            if ejected_model:
                res["ejected_runtime_model"] = ejected_model
            return _scrub_customer_payload(res)
        except Exception as e:
            raise HTTPException(status_code=400, detail=scrub_customer_text(str(e)))

    @app.post("/api/finetune/stop")
    def api_finetune_stop(edition: str | None = None):
        if resolve_edition(edition) == "macos":
            return apple_finetune.stop()
        return finetune.stop()

    @app.post("/api/finetune/apple/sample-dataset")
    def api_apple_finetune_sample(req: FinetuneSampleRequest | None = None):
        return apple_finetune.create_sample_dataset(paradigm=req.paradigm if req else "sft")

    @app.post("/api/finetune/apple/train")
    def api_apple_finetune_train(req: AppleFinetuneTrainRequest):
        ejected_model: str | None = None
        rt_st = supervisor.status()
        if rt_st.get("status") in ("loading", "ready"):
            active_name = str(rt_st.get("served_model_id") or (rt_st.get("model") or {}).get("name") or "当前推理模型")
            if not req.auto_eject_runtime:
                raise HTTPException(
                    status_code=409,
                    detail=f"MEMORY_OCCUPIED: 当前推理模型「{active_name}」正在占用统一内存，请先卸载模型后再启动微调。",
                )
            supervisor.eject()
            ejected_model = active_name
        try:
            res = apple_finetune.start_train(
                model_path=req.model_path,
                data_dir=req.data_dir,
                fine_tune_type=req.fine_tune_type,
                iters=req.iters,
                batch_size=req.batch_size,
                learning_rate=req.learning_rate,
                num_layers=req.num_layers,
                max_seq_length=req.max_seq_length,
                grad_checkpoint=req.grad_checkpoint,
                model_name=req.model_name,
                paradigm=req.paradigm,
                beta=req.beta,
                num_generations=req.num_generations,
                temperature=req.temperature,
                max_completion_length=req.max_completion_length,
            )
            if ejected_model:
                res["ejected_runtime_model"] = ejected_model
            return _scrub_customer_payload(res)
        except Exception as e:
            raise HTTPException(status_code=400, detail=scrub_customer_text(str(e)))

    @app.post("/api/finetune/apple/fuse")
    def api_apple_finetune_fuse(req: AppleFinetuneFuseRequest):
        try:
            return apple_finetune.fuse_model(output_name=req.output_name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/plugins/turboquant/calc")
    def api_tq_calc(req: TurboQuantCalcRequest):
        return calc_turboquant_vram(req.layers, req.kv_heads, req.head_dim, req.context_tokens)

    # ---------------- Built-in Zero-Login Reverse Tunnel ----------------

    @app.get("/api/tunnel/status")
    def api_tunnel_status(request: Request):
        st = tunnel.status()
        if not _is_account_logged_in() or _is_remote_request(request):
            st["api_key"] = ""
        if _is_remote_request(request) and not _is_remote_unlocked(request):
            return {"connected": bool(st.get("connected")), "api_key": ""}
        return st

    @app.post("/api/tunnel/start")
    def api_tunnel_start():
        return tunnel.start()

    @app.post("/api/tunnel/stop")
    def api_tunnel_stop():
        return tunnel.stop()

    @app.post("/api/tunnel/regenerate-key")
    def api_tunnel_regen_key():
        new_key = tunnel.regenerate_api_key()
        return {"api_key": new_key, "tunnel": tunnel.status()}

    # ---------------- One-Click Local Cosmic Bot Import ----------------

    @app.post("/api/integrations/cosmic-bot/import")
    def api_import_cosmic_bot(req: CosmicBotImportRequest):
        current = identity(store.config)
        if not current:
            raise HTTPException(status_code=409, detail="请先确认当前工厂账号，再导入奇点。")
        hw = selected_hardware(_hw(), None)
        items = scan_library(store.config.model_dirs, hw)
        st = supervisor.status()
        active = st.get("served_model_id") or (st.get("model") or {}).get("name")
        models = [m["name"] for m in items if m.get("name")]
        if not active and not models:
            raise HTTPException(status_code=409, detail="请先选择或下载至少一个对话模型。")
        with store.locked():
            cfg = store.config
            if identity(cfg) != current:
                raise HTTPException(status_code=409, detail="登录状态变化，请刷新后重试。")
            remote = ""
            if req.use_tunnel:
                status = tunnel.status()
                origins = resolve_relay_origins(cfg.cosmic_account.get("site"), cfg.tunnel_public_origin)
                remote = verified_remote(status, origins)
                if not remote or status.get("tunnel_id") != cfg.tunnel_id:
                    raise HTTPException(status_code=409, detail="公网穿透未连接或地址已变更，未导入。")
            target = remote or f"http://127.0.0.1:{cfg.gateway_port}/v1"
            # The picker's credential can chat, but cannot control the host or switch models.
            before = list(cfg.api_keys or [])
            cur = [k for k in before if not (isinstance(k, dict) and k.get("scope") == "bot_chat")]
            existing = next((k for k in before if isinstance(k, dict) and k.get("scope") == "bot_chat"
                             and k.get("owner") == current and k.get("key")), None)
            if existing is None:
                if len(cur) >= 32:
                    raise HTTPException(status_code=409, detail="设备密钥已达上限，请先移除一个未用密钥。")
                entry = {"id": uuid.uuid4().hex[:12], "name": "奇点 · 仅对话", "scope": "bot_chat",
                         "owner": current, "key": "sk-cvllm-" + secrets.token_hex(24), "created_at": time.time()}
                store.update({"api_keys": [entry, *cur]})
            else:
                entry = existing
            try:
                return import_to_local_cosmic_bot(
                    base_url=target, api_key=entry["key"], models=models, active_model=active,
                    tunnel_url=remote, account=cfg.cosmic_account,
                )
            except Exception as exc:
                if existing is None:
                    store.update({"api_keys": before})
                if isinstance(exc, ImportConflict):
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                raise HTTPException(status_code=500, detail="奇点配置未能完成写入，请检查磁盘空间和目录权限。") from exc

    # ---------------- CosmicAPI Account Login & Cloud Compute Channel Binding ----------------

    def _renew_channel_account(acc: dict[str, Any]) -> bool:
        if not refresh_cosmic_session(acc):
            return False
        _persist_account_if_mutated(acc)
        return True

    channel = DeviceChannel(store, access_control, app, _renew_channel_account)
    app.state.owner_channel = channel

    @app.get("/api/companion/remote")
    def api_companion_status(request: Request):
        if _is_remote_request(request):
            raise HTTPException(403)
        return {**channel.status(), "label": store.config.channel_label}

    @app.post("/api/companion/remote")
    async def api_companion_set(req: CompanionChannelRequest, request: Request):
        if _is_remote_request(request):
            raise HTTPException(403)
        import unicodedata
        label = req.label.strip() or store.config.channel_label or "Cosmic Factory"
        if len(label.encode()) > 128 or any(unicodedata.category(c) in {"Cc", "Cf"} for c in label):
            raise HTTPException(400, detail="请使用简短的设备名。")
        with access_control.change:
            cfg = store.config
            owner = identity(cfg) if req.enabled else ""
            if req.enabled and not owner:
                raise HTTPException(401, detail="请先在本机登录。")
            if req.enabled and not cfg.dashboard_password_hash:
                raise HTTPException(409, detail="请先设置远程管理密码。")
            store.update({"channel_owner": owner, "channel_label": label, "channel_epoch": cfg.channel_epoch+1})
            channel.revoke()
        # Do not wait for the next long poll to retire the previous registration.
        await channel.close(grace=0.12)
        if req.enabled:
            channel.start()
        return api_companion_status(request)

    def _legacy_channel_possible(account: dict[str, Any]) -> bool:
        # Old clients might not have recorded whether they enrolled. New OAuth
        # sessions explicitly disable enrollment and never send legacy secrets.
        return bool(account.get("account_id") and
                    (account.get("channel_bound") or account.get("channel") or account.get("auto_bind_cloud") is not False))

    def _unbind_previous_account_if_changed(prev_acc: dict[str, Any], new_acc: dict[str, Any]) -> bool:
        """Unbind previous site's cloud compute channel before binding a new site or account.
        Returns True if the site changed (cn <-> global)."""
        if not prev_acc.get("logged_in"):
            return False
        prev_aid = str(prev_acc.get("account_id") or "")
        prev_site = str(prev_acc.get("site") or "").strip().lower()
        new_aid = str(new_acc.get("account_id") or "")
        new_site = str(new_acc.get("site") or "").strip().lower()
        site_changed = bool(prev_site and new_site and prev_site != new_site)
        if prev_aid and _legacy_channel_possible(prev_acc) and (site_changed or prev_aid != new_aid):
            try:
                unbind_cloud_compute_channel(
                    store.config.tunnel_public_origin,
                    prev_aid,
                    store.config.device_id,
                    tunnel_secret=store.config.tunnel_secret,
                    site=prev_site or None,
                )
            except Exception:
                pass
        return site_changed

    @app.get("/api/account/preferred-site")
    def api_account_preferred_site(force: bool = False):
        site = detect_preferred_site(force=force)
        return {
            "site": site,
            "default_site": site,
            "sites": COSMIC_API_SITES,
        }

    @app.get("/api/account/gate-info")
    def api_account_gate_info(request: Request, edition: str | None = None, brief: bool = False):
        is_remote = _is_remote_request(request)
        unlocked = _is_remote_unlocked(request)
        # Rendering the first sign-in button must not wait for a driver probe
        # or the filesystem containing a previously configured model library.
        show_host = (not is_remote or unlocked) and not brief
        hw = _hw() if show_host else {}
        gpus = hw.get("gpus") or []
        t_st = tunnel.status() if show_host else {}
        return {
            "logged_in": _is_account_logged_in(),
            "is_remote": is_remote,
            "remote_unlocked": unlocked,
            "bound_account": _public_bound_account() if not is_remote and not brief else None,
            "dashboard_auth": "password" if store.config.dashboard_password_hash else "pin",
            "version": __version__,
            "edition": resolve_edition(edition),
            "hostname": hw.get("hostname") or "CosmicVLLM",
            "gpu_name": gpus[0]["name"] if gpus else "",
            "gpu_count": len(gpus),
            "total_vram_gib": hw.get("total_vram_gib") or 0,
            "ram_total_gib": round((hw.get("ram") or {}).get("total_gib") or 0),
            "tunnel_connected": bool(t_st.get("connected")),
            "default_site": (store.config.cosmic_account or {}).get("site"),
            "sites": COSMIC_API_SITES,
        }

    @app.get("/api/account/status")
    def api_account_status(request: Request, brief: bool = False):
        is_remote = _is_remote_request(request)
        remote_unlocked = _is_remote_unlocked(request)
        acc = dict(store.config.cosmic_account or {})
        can_view_details = bool(acc.get("logged_in")) and not is_remote
        channels: list[dict[str, Any]] = []
        # Retired account-ID discovery. Never put an old channel/API credential
        # from the configuration file back into a browser response.
        fields = {"account_id", "site", "logged_in", "username", "display_name", "avatar_url"}
        full = can_view_details and not brief
        if full:
            fields.update(("origin", "auth_method", "local_avatar_url", "email", "token_verified",
                           "channel_bound", "channel_synced_at", "logged_in_at"))
            acc["channel_bound"] = channel.status()["online"]
        return {
            "logged_in": bool(acc.get("logged_in")),
            "is_remote": is_remote,
            "remote_unlocked": remote_unlocked,
            "account": {
                key: value for key, value in acc.items()
                if key in fields and isinstance(value, (str, int, float, bool))
            } if can_view_details else {},
            "dashboard_pin": store.config.dashboard_pin if full and not store.config.dashboard_password_hash else "",
            "dashboard_auth": "password" if store.config.dashboard_password_hash else "pin",
            "channels": channels,
            "device_id": store.config.device_id if full else "",
        }

    @app.post("/api/account/login-password", include_in_schema=False)
    @app.post("/api/account/login-token", include_in_schema=False)
    def api_account_legacy_login(request: Request):
        # Old clients get a migration message. Never accept desktop credentials here.
        raise HTTPException(status_code=403 if _is_remote_request(request) else 400,
                            detail="请在主机端使用浏览器授权登录。")

    def _require_remote_unlocked_if_remote(request: Request) -> None:
        if _is_remote_request(request) and not _is_remote_unlocked(request):
            raise HTTPException(
                status_code=401,
                detail="REMOTE_UNLOCK_REQUIRED",
            )

    @app.post("/api/account/remote-unlock")
    def api_account_remote_unlock(req: RemoteUnlockRequest, request: Request, response: Response):
        if not _is_account_logged_in():
            raise HTTPException(status_code=400, detail="主机尚未绑定 Cosmic 账号，请先完成首次账号绑定。")
        if not _is_remote_request(request):
            raise HTTPException(status_code=400, detail="请通过远程控制台地址解锁。")
        if not access._prefix(request) and request.url.scheme != "https":
            raise HTTPException(status_code=403, detail="请使用主机生成的 HTTPS 控制台地址。")
        method = (req.method or "").strip().lower()
        client = request.client.host if request.client else "unknown"
        with access_control.change:
            cfg = store.config
            has_password = bool(cfg.dashboard_password_hash)
            def verify() -> bool:
                if has_password:
                    return method == "password" and access.check_password(req.password, cfg.dashboard_password_hash)
                return method == "pin" and access.valid_pin(req.pin.strip(), cfg.dashboard_pin)
            code = access_control.attempt(client, verify)
            if code == 429:
                raise HTTPException(status_code=429, detail="连续输入错误，请 10 分钟后重试。")
            if code != 200:
                raise HTTPException(status_code=400, detail="管理员密码错误。" if has_password else "控制台 PIN 错误。")
            _set_remote_cookie(response, request)
        return {"ok": True, "remote_unlocked": True, "method": method}

    @app.post("/api/account/dashboard-password")
    def api_set_dashboard_password(req: DashboardPasswordRequest, request: Request):
        if not _is_account_logged_in() or _is_remote_request(request):
            raise HTTPException(status_code=403, detail="请在已登录的主机上设置管理员密码。")
        try:
            digest = access.hash_password(req.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with access_control.change:
            version = int(store.config.dashboard_pin_version or 1) + 1
            store.update({"dashboard_pin_version": version, "dashboard_password_hash": digest})
            access_control.reset()
            channel.revoke()
        return {"ok": True, "dashboard_auth": "password", "version": version}

    @app.post("/api/account/remote-lock")
    def api_account_remote_lock(request: Request, response: Response):
        _clear_remote_cookie(response, request)
        return {"ok": True, "remote_unlocked": False}

    @app.get("/api/account/dashboard-pin")
    def api_get_dashboard_pin(request: Request):
        if not _is_account_logged_in():
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        if _is_remote_request(request) and not _is_remote_unlocked(request):
            raise HTTPException(status_code=401, detail="UNAUTHORIZED")
        if store.config.dashboard_password_hash:
            return {"pin": "", "version": store.config.dashboard_pin_version, "dashboard_auth": "password"}
        return {"pin": store.config.dashboard_pin, "version": store.config.dashboard_pin_version, "dashboard_auth": "pin"}

    @app.post("/api/account/dashboard-pin")
    def api_set_dashboard_pin(req: DashboardPinUpdateRequest, request: Request, response: Response):
        if not _is_account_logged_in():
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        if _is_remote_request(request) and not _is_remote_unlocked(request):
            raise HTTPException(status_code=401, detail="UNAUTHORIZED")
        if store.config.dashboard_password_hash:
            raise HTTPException(status_code=409, detail="已启用管理员密码，旧 PIN 已停用。")
        raw = (req.pin or "").strip()
        if raw.lower() == "random" or not raw:
            new_pin = f"{secrets.randbelow(900000) + 100000}"
        else:
            if not re.fullmatch(r"[0-9]{4,6}", raw):
                raise HTTPException(status_code=400, detail="远程控制台数字密码必须为 4 至 6 位纯数字。")
            new_pin = raw
        with access_control.change:
            next_ver = int(store.config.dashboard_pin_version or 1) + 1
            store.update({"dashboard_pin": new_pin, "dashboard_pin_version": next_ver})
            access_control.reset()
        return {"ok": True, "pin": new_pin, "version": next_ver}

    def _require_local_login(request: Request) -> None:
        if (request.headers.get("x-cosmic-tunnel-prefix") or "").strip():
            _require_remote_unlocked_if_remote(request)
        if _is_remote_request(request) or not request.client or request.client.host not in {"127.0.0.1", "::1"}:
            raise HTTPException(status_code=403, detail="请在主机端登录。")

    def _begin_login(site: str, request: Request, *, return_to_app: bool):
        _require_local_login(request)
        # The configured default can belong to another model server. Use the socket
        # accepted by Uvicorn, not the untrusted Host header or a stale saved port.
        server = request.scope.get("server")
        port = int(server[1]) if server and server[1] else store.config.gateway_port
        with _authorization_lock:
            # Once a new attempt starts, a tab from a previous attempt must
            # not be able to change the account, even if this attempt fails.
            _authorization_seq[0] += 1
            attempt_seq = _authorization_seq[0]
            _authorization.clear()
            cancel_cosmicapi_oauth()
        try:
            # Never hold _authorization_lock across network I/O so /status, /cancel,
            # /logout and /callback remain responsive even when upstream is slow.
            result = start_cosmicapi_oauth(site, port)
        except DesktopLoginError as exc:
            return JSONResponse(status_code=exc.status, content={"detail": str(exc), "reason": exc.reason})
        except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(status_code=502, detail="登录服务未返回有效的授权信息，请重试。") from exc
        with _authorization_lock:
            if _authorization_seq[0] != attempt_seq:
                cancel_cosmicapi_oauth(result.get("state"))
                raise HTTPException(status_code=409, detail="已有新的登录请求正在进行，请重试。")
            _authorization.update(state=result["state"], expires_at=result["expires_at"],
                                  status="pending", return_to_app=return_to_app,
                                  launch_url=result.get("auth_url"))
            return result

    @app.post("/api/account/oauth/start")
    def api_account_oauth_start(req: AccountOAuthStartRequest, request: Request):
        return _begin_login(req.site, request, return_to_app=req.return_to_app)

    @app.post("/api/account/oauth/status")
    def api_account_oauth_status(req: AccountOAuthStatusRequest, request: Request):
        _require_local_login(request)
        # Poll only the flow started by this client. Do not fetch cloud channels,
        # credentials or dashboard PINs while waiting for a browser handoff.
        with _authorization_lock:
            if req.state != _authorization.get("state"):
                return {"status": "expired"}
            raw_status = _authorization.get("status", "expired")
            if raw_status == "pending" and time.time() >= _authorization["expires_at"]:
                return {"status": "expired"}
            public_status = "pending" if raw_status == "exchanging" else raw_status
            result: dict[str, Any] = {"status": public_status}
            if public_status == "failed" and _authorization.get("reason"):
                result["reason"] = _authorization["reason"]
            if req.launch_url is not None:
                # Only the locally initiated, still-pending desktop flow may
                # open an external tab. Never echo the URL or PKCE state.
                result["launch_allowed"] = bool(
                    raw_status == "pending" and not _authorization.get("return_to_app")
                    and req.launch_url and req.launch_url == _authorization.get("launch_url")
                )
            return result

    @app.post("/api/account/oauth/cancel")
    def api_account_oauth_cancel(req: AccountOAuthStatusRequest, request: Request):
        _require_local_login(request)
        # A delayed cancel for attempt A must never invalidate attempt B.
        with _authorization_lock:
            if _authorization.get("state") == req.state and _authorization.get("status") == "pending":
                _authorization_seq[0] += 1
                _authorization.clear()
                cancel_cosmicapi_oauth(req.state)
        return {"ok": True}

    def _login_page(request: Request, ok: bool, *, browser: bool = False):
        # A loopback browser returns to this server. Never accept a free-form
        # redirect, and never put a code, state, or account ID in the Location.
        if ok and browser:
            return RedirectResponse("/", status_code=303, headers={
                "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            })
        lang = request.headers.get("accept-language", "zh").split(",", 1)[0].lower()
        chinese = lang.startswith("zh")
        if chinese:
            title = "已登录奇点工厂" if ok else "登录未完成"
            caption = "可以关闭此页面，返回应用。" if ok else "请返回奇点工厂重新登录。"
        else:
            title = "Signed in to Cosmic Factory" if ok else "Sign-in incomplete"
            caption = "You can close this tab and return to the app." if ok else "Return to Cosmic Factory and sign in again."
        if not ok and browser:
            label = "返回奇点工厂" if chinese else "Back to Cosmic Factory"
            caption = f'<a href="/" rel="noreferrer">{label}</a>'
        locale = "zh-CN" if chinese else "en"
        return HTMLResponse(
            f"""<!doctype html><html lang="{locale}"><meta charset="utf-8">
            <meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
            <body style="margin:0;display:grid;place-items:center;min-height:100dvh;text-align:center;color:#161921;background:white;font:16px/1.5 system-ui,sans-serif">
            <main><h1 style="font-size:26px">{title}</h1><p style="color:#5a6070">{caption}</p></main></body></html>""",
            status_code=200 if ok else 400,
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                     "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"},
        )

    @app.get("/callback")
    def api_oauth_callback(request: Request, code: str = "", state: str = ""):
        _require_local_login(request)
        if not code or not state or len(request.query_params.getlist("code")) != 1 or len(request.query_params.getlist("state")) != 1:
            return _login_page(request, False)
        with _authorization_lock:
            if _authorization.get("state") != state or _authorization.get("status") != "pending":
                return _login_page(request, False)
            browser = bool(_authorization.get("return_to_app"))
            attempt_seq = _authorization_seq[0]
            _authorization["status"] = "exchanging"
            prev_acc = dict(store.config.cosmic_account or {})
        try:
            acc = exchange_cosmicapi_oauth(code, state)
        except DesktopLoginError as exc:
            with _authorization_lock:
                if _authorization_seq[0] == attempt_seq and _authorization.get("state") == state:
                    _authorization.update(status="failed", reason=exc.reason)
            return _login_page(request, False, browser=browser)
        except Exception:
            with _authorization_lock:
                if _authorization_seq[0] == attempt_seq and _authorization.get("state") == state:
                    _authorization["status"] = "failed"
            return _login_page(request, False, browser=browser)
        with _authorization_lock:
            if _authorization_seq[0] != attempt_seq or _authorization.get("state") != state:
                return _login_page(request, False, browser=browser)
            try:
                acc["auto_bind_cloud"] = False
                should_sync = bool(store.config.tunnel_enabled)
                site_changed = _unbind_previous_account_if_changed(prev_acc, acc)
                with access_control.change:
                    channel.revoke()
                    access_control.reset()
                    store.update({"cosmic_account": acc, "channel_owner": ""})
            except Exception:
                _authorization["status"] = "failed"
                return _login_page(request, False, browser=browser)
            _authorization["status"] = "complete"
        # A cloud relay failure must not turn a valid browser login into an error.
        # First login does not opt the user into exposing a local service.
        if should_sync:
            try:
                t_st = tunnel.restart() if (site_changed and tunnel.status().get("enabled")) else tunnel.start()
            except Exception:
                pass
        return _login_page(request, True, browser=browser)

    @app.post("/api/account/bind-channel")
    def api_account_bind_channel(req: CloudBindRequest, request: Request):
        _require_remote_unlocked_if_remote(request)
        acc = dict(store.config.cosmic_account or {})
        if not acc.get("logged_in"):
            raise HTTPException(status_code=401, detail="请先登录 CosmicAPI 账号")
        raise HTTPException(410, detail="旧设备同步已关闭，请使用同账号远程管理。")

    @app.post("/api/account/unbind-channel")
    def api_account_unbind_channel(request: Request):
        _require_remote_unlocked_if_remote(request)
        acc = dict(store.config.cosmic_account or {})
        if acc.get("account_id"):
            try:
                unbind_cloud_compute_channel(
                    store.config.tunnel_public_origin,
                    str(acc["account_id"]),
                    store.config.device_id,
                    tunnel_secret=store.config.tunnel_secret,
                    site=str(acc.get("site") or "") or None,
                )
            except Exception:
                pass
        with access_control.change:
            cur = _require_same_login(acc)
            cur["channel_bound"] = False
            cur["auto_bind_cloud"] = False
            cur.pop("channel", None)
            store.update({"cosmic_account": cur, "channel_owner": ""})
            channel.revoke()
        return {"ok": True}

    def _end_cloud_session(acc: dict[str, Any], relay: str, device_id: str, secret: str) -> None:
        # Called after the response. Work only on this session snapshot, never
        # credentials belonging to a later sign-in.
        if not revoke_cosmic_session(acc):
            import logging
            logging.getLogger(__name__).warning("本地已退出，未能确认云端会话撤销。")
        if _legacy_channel_possible(acc):
            try:
                unbind_cloud_compute_channel(relay, str(acc["account_id"]), device_id,
                                             tunnel_secret=secret, site=str(acc.get("site") or "") or None)
            except Exception:
                pass

    @app.post("/api/account/logout")
    def api_account_logout(request: Request, response: Response, background: BackgroundTasks):
        _require_remote_unlocked_if_remote(request)
        with _authorization_lock, access_control.change:
            cfg = store.config
            acc = dict(cfg.cosmic_account or {})
            _authorization_seq[0] += 1
            _authorization.clear()
            cancel_cosmicapi_oauth()
            store.update({"cosmic_account": {}, "channel_owner": ""})
            channel.revoke()
            access_control.reset()
        _clear_remote_cookie(response, request)
        if acc.get("logged_in"):
            background.add_task(_end_cloud_session, acc, cfg.tunnel_public_origin, cfg.device_id, cfg.tunnel_secret)
        return {"ok": True}

    def _local_avatar_paths(account: dict[str, Any]) -> tuple[Path, Path]:
        # IDs are only unique inside a site. Never assign a shared, unowned
        # avatar.bin from older installations to the next person who signs in.
        ident = str(account.get("account_id") or account.get("username") or "")
        if not ident or not account.get("logged_in"):
            raise HTTPException(status_code=404, detail="No local account")
        scope = json.dumps([account.get("site"), ident], ensure_ascii=False).encode("utf-8")
        key = hashlib.sha256(scope).hexdigest()
        directory = store.data_dir / "avatars"
        return directory / (key + ".bin"), directory / (key + ".json")

    @app.get("/api/account/profile")
    def api_account_profile(request: Request):
        _require_remote_unlocked_if_remote(request)
        acc = dict(store.config.cosmic_account or {})
        if not acc.get("logged_in"):
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        hw = get_hardware_snapshot()
        local_usage = usage_ledger.get_summary(hw)
        # Push local vLLM token ledger first so /api/user/self reflects latest combined totals
        cloud_vllm_sync = _push_local_usage_to_cloud(force=True)
        # Re-read acc in case _push_local_usage_to_cloud refreshed tokens
        with access_control.change:
            acc = _require_same_login(acc)
        prof = fetch_cosmic_profile(acc)
        _persist_account_if_mutated(acc)
        av_bin, _ = _local_avatar_paths(acc)
        if av_bin.is_file():
            ts = int(acc.get("local_avatar_ts") or av_bin.stat().st_mtime)
            prof["local_avatar_url"] = f"/api/account/avatar/local?v={ts}"
            if not prof.get("avatar_url"):
                prof["avatar_url"] = prof["local_avatar_url"]
        else:
            prof["local_avatar_url"] = ""
        with access_control.change:
            cur_acc = _require_same_login(acc)
            changed = False
            for k in ("display_name", "email", "phone", "group"):
                if prof.get(k) and prof[k] != cur_acc.get(k):
                    cur_acc[k] = prof[k]
                    changed = True
            if changed:
                store.update({"cosmic_account": cur_acc})
        t_st = tunnel.status()
        prof["channel_bound"] = channel.status()["online"]
        prof.pop("channel", None)
        prof["channel_label"] = store.config.channel_label
        prof["tunnel_connected"] = bool(t_st.get("connected"))
        prof["tunnel_dashboard_url"] = t_st.get("dashboard_url") or ""
        prof["device_id"] = store.config.device_id
        prof["sites"] = COSMIC_API_SITES
        prof["local_usage"] = usage_ledger.get_summary(hw)
        prof["cloud_vllm_summary"] = cloud_vllm_sync
        # Compute accurate combined total even if cloud endpoint hasn't deployed yet
        cloud_tok = int(prof.get("cloud_total_tokens") or 0)
        local_all_tok = max(int(prof.get("cloud_local_vllm_tokens") or 0), int(local_usage.get("total_tokens") or 0))
        prof["combined_total_tokens"] = max(int(prof.get("combined_total_tokens") or 0), cloud_tok + local_all_tok)
        return prof

    @app.get("/api/account/usage")
    def api_account_usage(request: Request):
        _require_remote_unlocked_if_remote(request)
        if not _is_account_logged_in():
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        hw = get_hardware_snapshot()
        return usage_ledger.get_summary(hw)

    @app.put("/api/account/roi-settings")
    def api_update_roi_settings(req: RoiSettingsUpdateRequest, request: Request):
        _require_remote_unlocked_if_remote(request)
        if not _is_account_logged_in():
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        saved = usage_ledger.set_hardware_cost_cny(req.hardware_cost_cny)
        hw = get_hardware_snapshot()
        return {"ok": True, "hardware_cost_cny": saved, "local_usage": usage_ledger.get_summary(hw)}

    @app.put("/api/account/profile")
    def api_update_account_profile(req: ProfileUpdateRequest, request: Request):
        _require_remote_unlocked_if_remote(request)
        acc = dict(store.config.cosmic_account or {})
        if not acc.get("logged_in"):
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        try:
            res = update_cosmic_display_name(acc, req.display_name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        with access_control.change:
            _persist_account_if_mutated(acc)
            cur = _require_same_login(acc)
            cur["display_name"] = res["display_name"]
            store.update({"cosmic_account": cur})
        return res

    @app.post("/api/account/avatar")
    def api_upload_account_avatar(req: AvatarUploadRequest, request: Request):
        _require_remote_unlocked_if_remote(request)
        acc = dict(store.config.cosmic_account or {})
        if not acc.get("logged_in"):
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        raw_url = (req.data_url or "").strip()
        m = re.match(r"^data:(image/(?:png|jpeg|jpg|webp|gif));base64,(.+)$", raw_url, re.I | re.S)
        if not m:
            raise HTTPException(status_code=400, detail="请上传 PNG / JPG / WEBP / GIF 格式的头像图片")
        ct = m.group(1).lower()
        if ct == "image/jpg":
            ct = "image/jpeg"
        try:
            img_bytes = base64.b64decode(m.group(2), validate=True)
        except Exception:
            raise HTTPException(status_code=400, detail="图片数据解析失败，请重新选择图片")
        if not img_bytes or len(img_bytes) > 4 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="头像图片大小不能超过 4 MB")
        up_res = upload_cosmic_avatar(acc, img_bytes, content_type=ct, filename=req.filename or "avatar.png")
        with access_control.change:
            _persist_account_if_mutated(acc)
            cur = _require_same_login(acc)
            av_bin, av_meta = _local_avatar_paths(cur)
            av_bin.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            ts = int(time.time())
            for path, payload in ((av_bin, img_bytes), (av_meta, json.dumps({"content_type": ct, "updated_at": ts}).encode())):
                tmp = path.with_name(path.name + "." + secrets.token_hex(12) + ".tmp")
                try:
                    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_EXCL | os.O_CREAT | getattr(os,"O_BINARY",0), 0o600), "wb") as handle:
                        handle.write(payload)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            cur["local_avatar_ts"] = ts
            if up_res.get("avatar_url"):
                cur["avatar_url"] = up_res["avatar_url"]
            store.update({"cosmic_account": cur})
        return {
            "ok": True,
            "local_avatar_url": f"/api/account/avatar/local?v={ts}",
            "avatar_url": up_res.get("avatar_url") or f"/api/account/avatar/local?v={ts}",
            "cloud_synced": bool(up_res.get("cloud_synced")),
            "message": up_res.get("message") or "头像已更新",
        }

    @app.get("/api/account/avatar/local")
    def api_get_local_avatar():
        if not _is_account_logged_in():
            raise HTTPException(status_code=404, detail="No avatar")
        with access_control.change:
            av_bin, av_meta = _local_avatar_paths(store.config.cosmic_account or {})
            if not av_bin.is_file() or av_bin.is_symlink() or av_bin.stat().st_size > 4 * 1024 * 1024:
                raise HTTPException(status_code=404, detail="No local avatar")
            ct = "image/png"
            if av_meta.is_file() and not av_meta.is_symlink():
                try:
                    stored = json.loads(av_meta.read_text(encoding="utf-8")).get("content_type")
                    if stored in {"image/png","image/jpg","image/jpeg","image/gif","image/webp"}:
                        ct = stored
                except (OSError, ValueError, AttributeError):
                    pass
            return Response(content=av_bin.read_bytes(), media_type=ct,
                            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    @app.post("/api/account/switch-site")
    def api_account_switch_site(req: AccountSwitchSiteRequest, request: Request):
        _require_remote_unlocked_if_remote(request)
        if not _is_account_logged_in():
            raise HTTPException(status_code=401, detail="COSMIC_AUTH_REQUIRED")
        started = _begin_login(req.site, request, return_to_app=req.return_to_app)
        return started if isinstance(started, JSONResponse) else {"ok": True, **started}

    # ---------------- Hardware Tokens Calculator ----------------

    @app.post("/api/calculator/estimate")
    def api_calc_estimate(req: HardwareCalcRequest):
        ed = resolve_edition(req.edition)
        try:
            return estimate_hardware_performance(
                gpu_model=req.gpu_model,
                gpu_count=req.gpu_count,
                ram_gb=req.ram_gb,
                pcie_gen=req.pcie_gen,
                ram_type=req.ram_type,
                ram_channels=req.ram_channels,
                ssd_gb=req.ssd_gb,
                hdd_gb=req.hdd_gb,
                hdd_tb=req.hdd_tb,
                quant_level=req.quant_level,
                concurrency=req.concurrency,
                context_k=req.context_k,
                context_tier=req.context_tier,
                linux_gpu_unlock=req.linux_gpu_unlock,
                edition=ed,
                arch_filter=req.arch_filter,
                inference_mode=req.inference_mode,
                custom_params_b=req.custom_params_b,
                custom_is_moe=req.custom_is_moe,
                custom_active_b=req.custom_active_b,
                extra_gpus=req.extra_gpus,
                custom_weight_gib=req.custom_weight_gib,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ---------------- Local Model Library ----------------

    @app.get("/api/library")
    def api_library():
        hw = _hw()
        items, effective_dirs = _scan_models(hw)
        clean_dirs = [d for d in effective_dirs if "freetoken" not in d.lower() and "strata" not in d.lower()]
        return _scrub_customer_payload({
            "models": items,
            "model_dirs": clean_dirs or [store.config.download_dir],
            "count": len(items),
            "index_path": str(library_index_path),
        })

    @app.post("/api/library/scan-machine")
    def api_library_scan_machine(req: LibraryScanMachineRequest | None = None):
        hw = _hw()
        res = scan_machine_models(
            store.config.model_dirs,
            hw,
            downloads.list_tasks(),
            index_path=library_index_path,
            extra_roots=req.extra_roots if req else None,
            max_seconds=min(30.0, max(2.0, float(req.max_seconds if req else 12.0))),
        )
        # Also keep newly discovered dirs synced in config.model_dirs for seamless restart persistence
        merged_cfg_dirs = list(store.config.model_dirs)
        changed = False
        for d in res.get("discovered_dirs") or []:
            if d and os.path.isdir(d) and d not in merged_cfg_dirs:
                merged_cfg_dirs.append(d)
                changed = True
        if changed:
            store.update({"model_dirs": merged_cfg_dirs[:120]})
        return res

    @app.post("/api/library/add-path")
    def api_library_add_path(req: LibraryAddPathRequest):
        try:
            added = add_library_path(req.path, index_path=library_index_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if added["is_dir"] and added["path"] not in store.config.model_dirs:
            store.update({"model_dirs": [*store.config.model_dirs, added["path"]]})
        hw = _hw()
        items, effective_dirs = _scan_models(hw)
        return {"ok": True, "added": added, "models": items, "model_dirs": effective_dirs, "count": len(items)}

    @app.delete("/api/library/{model_id}")
    def api_delete_model(model_id: str):
        hw = _hw()
        items, _ = _scan_models(hw)
        target = next((m for m in items if m["id"] == model_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Model not found")
        st = supervisor.status()
        if st.get("model") and st["model"].get("id") == model_id:
            supervisor.eject()
        p = target["path"]
        if target.get("format") == "gguf" and int(target.get("shards") or 1) > 1 and os.path.isfile(p):
            fn = os.path.basename(p)
            m = SHARD_RE.match(fn)
            if m:
                prefix = m.group(1)
                parent = os.path.dirname(p)
                for sibling in os.listdir(parent):
                    sm = SHARD_RE.match(sibling)
                    if sm and sm.group(1) == prefix:
                        sp = os.path.join(parent, sibling)
                        if os.path.isfile(sp):
                            os.remove(sp)
            elif os.path.isfile(p):
                os.remove(p)
        elif os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.isfile(p):
            os.remove(p)
        remove_library_path(p, index_path=library_index_path)
        return {"deleted": True, "id": model_id}

    # ---------------- Runtime Load / Plan / Eject / Logs ----------------

    @app.get("/api/dashboard/summary")
    def api_dashboard_summary():
        with _tasks_lock:
            count = len(active_tasks)
        return dashboard_summary(_hw(), supervisor.status(), version=__version__, requests_active=count)

    @app.get("/api/runtime/status")
    def api_runtime_status():
        return _scrub_customer_payload(supervisor.status())

    @app.get("/api/runtime/logs")
    def api_runtime_logs(tail: int = 120, slot_id: str | None = None):
        return {"lines": supervisor.logs(tail=tail, slot_id=slot_id)}

    def _match_library_model(items: list[dict[str, Any]], model_id: str) -> dict[str, Any] | None:
        key = (model_id or "").strip()
        if not key:
            return None
        low = key.lower()
        return (
            next((m for m in items if m["id"] == key), None)
            or next((m for m in items if str(m.get("name") or "").strip() == key), None)
            or next((m for m in items if str(m.get("name") or "").strip().lower() == low), None)
            or next((m for m in items if low in str(m.get("name") or "").lower() or low in str(m.get("id") or "").lower()), None)
        )

    def _selected_hw(hw: dict, ids: str | None) -> dict:
        try:
            return selected_hardware(hw, ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _check_remote_plan(request: Request, req: LoadRequest | PlanPreviewRequest) -> None:
        if not _is_remote_request(request):
            return
        if req.engine_config or (req.context_length is not None and not 1 <= req.context_length <= 1048576):
            raise HTTPException(status_code=400, detail="自定义启动参数仅可在主机上设置。")
        if any(v and not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", v) for v in (req.engine, req.kv_cache, req.mode)):
            raise HTTPException(status_code=400, detail="请使用主机支持的启动配置。")

    @app.post("/api/runtime/plan")
    def api_runtime_plan(req: PlanPreviewRequest, request: Request):
        _check_remote_plan(request, req)
        hw = _selected_hw(_hw(), req.gpu_ids)
        items, _ = _scan_models(hw)
        target = _match_library_model(items, req.model_id)
        if not target:
            raise HTTPException(status_code=404, detail=f"Model {req.model_id} not found in library")
        return _scrub_customer_payload(preview_load_plan(
            model={**target, "explicit_gpu_ids": bool(req.gpu_ids)},
            cfg=store.config,
            hw=hw,
            mode=req.mode,
            engine_override=req.engine,
            context_length=req.context_length,
            kv_cache=req.kv_cache,
            engine_config=req.engine_config,
        ))

    # Bind the same hardware inventory and model scan that were verified by
    # the picker. Re-reading indices after a hotplug can select another GPU.
    launch_lock = threading.Lock()

    @app.post("/api/runtime/load")
    def api_runtime_load(req: LoadRequest, request: Request):
        _check_remote_plan(request, req)
        if not launch_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="已有启动请求正在执行。")
        try:
            return _load_from_snapshot(req, _hw(force=True))
        finally:
            launch_lock.release()

    def _load_from_snapshot(req: LoadRequest, inventory: dict, items: list[dict] | None = None):
        from .parallel import gpu_bindings

        hw = _selected_hw(inventory, req.gpu_ids)
        gpus = hw.get("gpus") or []
        is_apple = bool(hw.get("is_apple_silicon")) or resolve_edition() == "macos"
        has_gpu = bool(is_apple or len(gpus) > 0 or float(hw.get("total_vram_gib") or 0.0) > 0.5)
        allow_cpu = bool(req.allow_cpu_fallback or (req.engine_config or {}).get("allow_cpu_fallback"))
        if not has_gpu and not allow_cpu:
            raise HTTPException(status_code=400, detail=GPU_REQUIRED_ERROR)

        if items is None:
            items, _ = _scan_models(hw)
        target = _match_library_model(items, req.model_id)
        if not target:
            raise HTTPException(status_code=404, detail=f"Model {req.model_id} not found in library")
        if target.get("complete_shards") is False:
            raise HTTPException(status_code=409, detail="模型分片不完整，请在「模型库」点「修复分片」。")
        target = dict(target)
        ram = hw.get("ram") or {}
        target["host_cards"] = launch_cards(hw)
        target["explicit_gpu_ids"] = bool(req.gpu_ids)
        target["host_gpu_available"] = has_gpu
        target["is_apple_silicon"] = is_apple
        target["host_vram_gib"] = hw.get("total_vram_gib") or 0.0
        target["host_free_vram_gib"] = round(sum(float(g.get("vram_free_mib") or 0.0) for g in gpus) / 1024.0, 2)
        target["host_free_ram_gib"] = float(ram.get("available_gib") or 0.0)
        target["host_total_ram_gib"] = float(ram.get("total_gib") or 0.0)
        target["host_gpu_name"] = str(gpus[0].get("name") or "") if gpus else ""
        target["host_has_volta_gpu"] = bool(hw.get("has_volta_gpu"))
        target["host_cpu_threads"] = int(hw.get("cpu_threads") or os.cpu_count() or 8)
        try:
            res = supervisor.load(
                model=target,
                mode=req.mode,
                engine_override=req.engine,
                context_length=req.context_length,
                kv_cache=req.kv_cache,
                speculative=req.speculative,
                engine_config=req.engine_config,
                keep_existing=req.keep_existing,
                gpu_ids=req.gpu_ids,
                **({"allow_cpu_fallback": True} if allow_cpu else {}),
            )
            store.update({
                "last_loaded_model": {
                    "model_id": target["id"],
                    "model_name": target.get("name") or "",
                    "path": target.get("path") or "",
                    "mode": req.mode,
                    "engine": req.engine or "",
                    "context_length": req.context_length,
                    "kv_cache": req.kv_cache,
                    "speculative": req.speculative,
                    "engine_config": req.engine_config,
                    "gpu_ids": req.gpu_ids,
                    "gpu_bindings": gpu_bindings(hw, req.gpu_ids),
                    "was_loaded": True,
                    "saved_at": time.time(),
                }
            })
            return _scrub_customer_payload(res)
        except Exception as e:
            raise HTTPException(status_code=400, detail=scrub_customer_text(str(e)))

    @app.get("/api/runtime/presets")
    def api_runtime_presets(model_id: str | None = None):
        from .quickstart import recommendations

        hw = _hw()
        models, _ = _scan_models(hw)
        targets: dict[str, float] = {}
        choices = [p.public for p in recommendations(models, hw, store.config, model_id, memory_targets=targets)]
        response = {"choices": choices}
        if not choices and models:
            if all(m.get("complete_shards") is False for m in models):
                response["hint"] = "模型分片不完整，请在「模型库」点「修复分片」。"
            elif targets:
                import math
                available = float(hw["ram"]["available_gib"])
                needed = min(targets.values())
                missing = max(.1, math.ceil((needed - available) * 10 - 1e-9) / 10)
                response["retry_memory"] = True
                response["memory"] = {"available_gib": available, "target_gib": needed, "shortfall_gib": missing}
                response["hint"] = (f"可用统一内存 {available:.1f} GiB，2K 上下文预计需要 {needed:.1f} GiB。"
                                    f"请再释放约 {missing:.1f} GiB，或选择更小的模型。")
            elif hw.get("is_apple_silicon"):
                response["hint"] = "暂时没有匹配的启动方案。请检查推理引擎，或选择更小的对话模型。"
            else:
                response["hint"] = "已发现本地模型，暂未匹配可用的推理方案。请检查硬件与引擎。"
        return response

    @app.post("/api/runtime/start")
    def api_runtime_start(req: QuickLaunchRequest):
        # Never accept raw options from a recommendation. A card could have
        # been unplugged or become busy since its recommendation was rendered.
        if not launch_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="已有启动请求正在执行。")
        try:
            if supervisor.status().get("active_count"):
                raise HTTPException(status_code=409, detail="已有加载中的模型或服务，请在管理面板切换。")
            from .quickstart import recommendations

            hw = _hw(force=True)
            models, _ = _scan_models(hw)
            match = next(iter(recommendations(models, hw, store.config, req.model_id,
                                              revalidate=req.choice_id)), None)
            if not match:
                reason = "资源或模型已变化，请刷新推荐后再启动。"
                if hw.get("is_apple_silicon"):
                    available = float((hw.get("ram") or {}).get("available_gib") or 0)
                    reason = f"可用统一内存 {available:.1f} GiB，原方案已不适用。请刷新推荐后再启动。"
                raise HTTPException(status_code=409, detail=reason)
            if match.public["cpu"] and not req.confirm_cpu:
                raise HTTPException(status_code=409, detail="请先确认使用 CPU 和系统内存。")
            return _load_from_snapshot(LoadRequest(**match.options), hw, models)
        finally:
            launch_lock.release()

    @app.post("/api/companion/eject")
    def api_channel_eject(request: Request, req: EjectRequest):
        if _is_remote_request(request):
            raise HTTPException(403)
        return _eject_checked(req.slot_id, True)

    @app.post("/api/runtime/eject")
    def api_runtime_eject(request: Request, req: EjectRequest | None = None):
        return _eject_checked(req.slot_id if req else None, _is_remote_request(request))

    def _eject_checked(slot_id: str | None, remote: bool):
        if remote:
            if not slot_id:
                raise HTTPException(status_code=400, detail="请选择一个具体的运行实例。")
            if not any(s["slot_id"] == slot_id for s in supervisor.status().get("slots", [])):
                raise HTTPException(status_code=409, detail="该运行实例已不在主机上，请刷新。")
            with _tasks_lock:
                if active_tasks:
                    raise HTTPException(status_code=409, detail="主机正在处理请求，请等任务结束后再卸载。")
        res = supervisor.eject(slot_id=slot_id)
        if not res.get("active_count"):
            last = dict(store.config.last_loaded_model or {})
            if last.get("was_loaded"):
                last["was_loaded"] = False
                store.update({"last_loaded_model": last})
        return res

    @app.post("/api/runtime/set-primary")
    def api_runtime_set_primary(req: SetPrimarySlotRequest):
        try:
            return supervisor.set_primary(req.slot_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/api/hardware/speed-matrix")
    def api_hardware_speed_matrix(model_id: str = "", context_length: int = 32768):
        """Hardware-aware speed estimation table tailored to THIS machine's detected GPU & RAM."""
        hw = _selected_hw(_hw(), None)
        items = scan_library(store.config.model_dirs, hw, downloads.list_tasks())
        st = supervisor.status()
        target = None
        if model_id:
            target = next((m for m in items if m["id"] == model_id), None)
        if not target and st.get("model"):
            target = st["model"]
        if not target and items:
            target = items[0]
        if not target:
            # Reference 35B MoE model so hardware page always shows concrete per-mode speed expectations
            target = {
                "id": "reference-qwen36-35b",
                "name": "Qwen3.6-35B-A3B (参考 35B MoE · 20.2 GB)",
                "size_gib": 20.22,
                "is_moe": True,
                "is_hybrid_ssm": True,
                "block_count": 40,
                "expert_count": 256,
                "expert_used_count": 8,
                "kv_heads": 2,
                "max_context": 262144,
            }
        gpus = hw.get("gpus") or []
        gpu_name = " + ".join(str(card.get("name") or "GPU") for card in gpus) or "CPU"
        modes = estimate_mode_speeds(target, hw, context_length=context_length)
        return {
            "gpu_name": gpu_name,
            "gpu_count": len(gpus),
            "total_vram_gib": hw.get("total_vram_gib") or 0.0,
            "total_ram_gib": (hw.get("ram") or {}).get("total_gib") or 0.0,
            "model_name": target.get("name") or "Reference 35B MoE",
            "model_size_gib": target.get("size_gib") or 20.22,
            "context_length": context_length,
            "modes": modes,
        }

    @app.post("/api/runtime/benchmark")
    async def api_runtime_benchmark():
        """Measure the active slot. Only the engine may report decoder throughput."""
        st = supervisor.status()
        if st["status"] != "ready" or not st.get("backend_url"):
            raise HTTPException(status_code=400, detail="当前尚未加载模型，请先加载一个模型再运行本机实测测速。")
        # Labels describe the slot's selected device pool, not measured per-card load.
        # Prefer the launch snapshot. A fresh inventory may have different card indices.
        cards = (st.get("model") or {}).get("host_cards")
        if cards is None:
            cards = _selected_hw(_hw(force=True), st.get("gpu_ids")).get("gpus") or []
        elif not cards and (st.get("model") or {}).get("is_apple_silicon"):
            cards = [{"name": st["model"].get("host_gpu_name") or "Apple Silicon"}]
        gpu_name = " + ".join(str(card.get("name") or "GPU") for card in cards) or "CPU"
        url = f"{st['backend_url']}/v1/chat/completions"
        payload = {
            "model": st["served_model_id"],
            "messages": [{"role": "user", "content": "请用简洁的中文列举 GPU 本地推理提速的 5 个关键技术点，每点不超过 15 字。"}],
            "max_tokens": 64,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        client = _get_local_http()
        t0 = time.perf_counter()
        first_t: float | None = None
        stats = CompletionStats(0)
        done = False
        try:
            async with client.stream("POST", url, json=payload) as r:
                if r.status_code >= 400:
                    raise HTTPException(status_code=502, detail=f"测速请求失败 (HTTP {r.status_code})。")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        done = True
                        break
                    if not raw:
                        continue
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        raise HTTPException(status_code=502, detail="测速响应不完整，请重试。")
                    if stats.observe(event):
                        first_t = time.perf_counter()
        except HTTPException:
            raise
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail="无法连接当前推理服务，请重试。") from e
        if stats.error or first_t is None or not stats.output or not (done or stats.finished):
            raise HTTPException(status_code=502, detail="模型没有完成有效输出，无法测速。")
        if stats.tokens < 4:
            raise HTTPException(status_code=502, detail="后端未提供足够的输出 token 计数，无法计算速度。")
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        tokens_per_second = stats.tps or stats.tokens / elapsed_s
        ttft_ms = round((first_t - t0) * 1000, 1)
        raw_eng_label = st.get("engine_label") or format_engine_display(st.get("engine_id"), st.get("backend_driver")) or engine_display_name(st["engine_id"])
        return {
            "ok": True,
            "gpu_name": gpu_name,
            "model": st["served_model_id"],
            "engine_id": st["engine_id"],
            "engine_label": scrub_customer_text(str(raw_eng_label)),
            "context_length": st.get("context_length") or 32768,
            "tps": round(tokens_per_second, 1),
            "tps_source": "engine" if stats.tps else "end_to_end",
            "gpu_indices": [card["index"] for card in cards if card.get("index") is not None],
            "ttft_ms": ttft_ms,
            "completion_tokens": stats.tokens,
            "elapsed_s": round(elapsed_s, 2),
            "measured_at": time.time(),
        }

    @app.post("/api/runtime/benchmark/suite")
    def api_runtime_benchmark_suite(req: BenchmarkSuiteRequest, request: Request):
        if _is_remote_request(request) and req.lmstudio_baseline_json:
            raise HTTPException(status_code=400, detail="基线文件路径仅可在主机端设置。")
        runner = BenchmarkSuiteRunner(store.config, data_dir=store.data_dir, supervisor=supervisor)
        try:
            res = runner.run_suite(
                req.model_id,
                engines=req.engines,
                gpu_ids=req.gpu_ids,
                context_length=req.context_length,
                max_tokens=req.max_tokens,
                warmup_runs=req.warmup_runs,
                prompts=req.prompts,
                lmstudio_baseline_json=req.lmstudio_baseline_json,
                include_lmstudio=req.include_lmstudio,
                debranded=req.debranded,
            )
            return _scrub_customer_payload(res)
        except ValueError as exc:
            raise HTTPException(status_code=404 if "未在模型库找到" in str(exc) else 400, detail=scrub_customer_text(str(exc))) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=scrub_customer_text(f"基准测试运行失败: {exc}")) from exc

    # ---------------- Triple Hub: ModelScope + GitHub + HuggingFace ----------------

    _AVATAR_ALLOWED_SUFFIXES = (
        "modelscope.cn",
        "alicdn.com",
        "aliyuncs.com",
        "githubusercontent.com",
        "github.com",
        "huggingface.co",
        "hf-mirror.com",
        "hf.co",
        "cosmicagi.cn",
        "cosmicapi.cn",
        "xn--api-o99fw79b.com",
    )

    @app.get("/api/hub/avatar")
    def api_hub_avatar(url: str = ""):
        clean = (url or "").strip()
        if not clean.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Invalid avatar URL")
        parsed = urllib.parse.urlparse(clean)
        host = (parsed.hostname or "").lower()
        if not any(host == suf or host.endswith("." + suf) for suf in _AVATAR_ALLOWED_SUFFIXES):
            raise HTTPException(status_code=403, detail="Avatar host not allowed")

        # Try corrected resources.modelscope.cn FIRST (ModelScope API sometimes emits typo 'resouces.')
        if "resouces.modelscope.cn" in clean:
            candidates = [clean.replace("resouces.modelscope.cn", "resources.modelscope.cn"), clean]
        else:
            candidates = [clean]

        cache_dir = store.data_dir / "cache" / "avatars"
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(candidates[0].encode("utf-8")).hexdigest()[:24]
        bin_p = cache_dir / f"{h}.bin"
        meta_p = cache_dir / f"{h}.ct"
        if bin_p.is_file() and (time.time() - bin_p.stat().st_mtime) < 7 * 86400:
            ct = meta_p.read_text(encoding="utf-8").strip() if meta_p.is_file() else "image/png"
            return Response(content=bin_p.read_bytes(), media_type=ct, headers={"Cache-Control": "public, max-age=86400"})

        def _sniff_image_ct(buf: bytes, declared: str) -> str | None:
            if buf.startswith(b"\x89PNG\r\n\x1a\n"):
                return "image/png"
            if buf.startswith(b"\xff\xd8\xff"):
                return "image/jpeg"
            if buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
                return "image/webp"
            if buf.startswith((b"GIF87a", b"GIF89a")):
                return "image/gif"
            head = buf[:256].lstrip()
            if head.startswith((b"<svg", b"<?xml")) and b"<svg" in buf[:1024]:
                return "image/svg+xml"
            if declared.startswith("image/"):
                return declared
            return None

        last_err = None
        for cand in candidates:
            try:
                req = urllib.request.Request(
                    cand,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CosmicVLLM/3.1.0",
                        "Accept": "image/avif,image/webp,image/png,image/jpeg,image/svg+xml,*/*",
                        "Referer": "https://modelscope.cn/",
                    },
                )
                with open_url_resilient(req, timeout=8) as resp:
                    declared_ct = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    data = resp.read(2 * 1024 * 1024 + 1)
                    if not data or len(data) > 2 * 1024 * 1024:
                        raise RuntimeError("Invalid image size")
                    ct = _sniff_image_ct(data, declared_ct)
                    if not ct:
                        raise RuntimeError(f"Non-image response: {declared_ct}")
                    bin_p.write_bytes(data)
                    meta_p.write_text(ct, encoding="utf-8")
                    return Response(content=data, media_type=ct, headers={"Cache-Control": "public, max-age=86400"})
            except Exception as e:
                last_err = e
        raise HTTPException(status_code=404, detail=f"Avatar fetch failed: {last_err}")

    @app.get("/api/hub/featured")
    def api_hub_featured():
        return {"items": get_featured_models(_hw())}

    @app.get("/api/hub/search")
    def api_hub_search(
        source: str = "modelscope",
        q: str = "",
        page: int = 1,
        page_size: int = 24,
        sort: str = "default",
        size_tier: str = "all",
        format_filter: str = "all",
        vendor: str = "all",
    ):
        if source not in {"modelscope", "github", "huggingface"}:
            raise HTTPException(status_code=400, detail="请选择可用的模型来源。")
        try:
            hw = _hw()
            if source == "modelscope":
                return search_modelscope(
                    q,
                    page=page,
                    page_size=page_size,
                    hw=hw,
                    sort=sort,
                    size_tier=size_tier,
                    format_filter=format_filter,
                    vendor=vendor,
                )
            if source == "github":
                return search_github(q or "GGUF", page=page, page_size=page_size)
            return search_huggingface(
                q,
                page=page,
                page_size=page_size,
                mirror=store.config.hf_mirror,
                hw=hw,
                sort=sort,
                size_tier=size_tier,
                format_filter=format_filter,
                vendor=vendor,
            )
        except Exception:
            # Upstream exceptions may contain mirror URLs, queries or tokens.
            raise HTTPException(status_code=502, detail="暂时无法查询模型库，请稍后重试。") from None

    @app.post("/api/hub/quick-download")
    def api_hub_quick_download(req: QuickDownloadRequest):
        src = (req.source or "modelscope").strip().lower()
        repo = req.repo_id.strip()
        if not repo:
            raise HTTPException(status_code=400, detail="repo_id is required")
        try:
            hw = _hw()
            try:
                if src == "modelscope":
                    listed = list_modelscope_files(repo, hw)
                elif src == "github":
                    listed = list_github_files(repo, hw)
                else:
                    listed = list_huggingface_files(repo, hw, mirror=store.config.hf_mirror)
            except Exception as primary_err:
                # Automatic cross-hub fallback (ModelScope <-> HF Mirror) so transient hub blocks never stall downloads
                if src == "modelscope":
                    listed = list_huggingface_files(repo, hw, mirror=store.config.hf_mirror)
                    src = "huggingface"
                elif src == "huggingface":
                    listed = list_modelscope_files(repo, hw)
                    src = "modelscope"
                else:
                    raise primary_err
            files = listed.get("files") or []
            if req.reference_bytes is not None:
                # Calculator reference rows identify single GGUF files. Do not
                # fall back to a different quant when the mirror changes.
                chosen = [f for f in files if req.reference_bytes > 0
                          and int(f.get("size_bytes") or 0) == req.reference_bytes
                          and str(f.get("name") or f.get("path") or "").lower().endswith(".gguf")]
                if len(chosen) != 1:
                    raise HTTPException(status_code=409, detail="未匹配到测算所用的权重文件，请在模型库核对量化和大小。")
            else:
                chosen = pick_recommended_file(files, hw, req.preferred_file)
            if not chosen:
                raise HTTPException(status_code=404, detail=f"未在 {repo} 找到可直接下载的 GGUF / SafeTensors 权重文件")
            # For safetensors / Apple MLX folder repos, include config & tokenizer companion files automatically!
            if chosen and all((f.get("format") == "safetensors" or str(f.get("name") or "").lower().endswith(".safetensors")) for f in chosen):
                companions = listed.get("companion_files") or []
                existing_names = {str(x.get("name") or x.get("path") or "") for x in chosen}
                chosen = [*chosen, *[c for c in companions if str(c.get("name") or c.get("path") or "") not in existing_names]]
            group_summary: dict[str, Any] | None = None
            if len(chosen) > 1:
                group_summary = downloads.start_group(
                    source=src,
                    repo_id=repo,
                    files=chosen,
                    dest_dir=store.config.download_dir,
                    avatar_url=str(req.avatar_url or listed.get("avatar_url") or ""),
                )
                gid = group_summary["group_id"]
                started_tasks = [t for t in downloads.list_tasks() if t.get("group_id") == gid]
            else:
                started_tasks = []
                for f in chosen:
                    started_tasks.append(
                        downloads.start(
                            source=src,
                            repo_id=repo,
                            filename=f.get("name") or f.get("path"),
                            url=f["download_url"],
                            dest_dir=store.config.download_dir,
                            total_bytes=int(f.get("size_bytes") or 0),
                            expected_sha256=str(f.get("sha256") or ""),
                            avatar_url=str(req.avatar_url or listed.get("avatar_url") or ""),
                            alternate_urls=list(f.get("alternate_urls") or []),
                        )
                    )
            return {
                "ok": True,
                "source": src,
                "repo_id": repo,
                "selected_files": chosen,
                "tasks": started_tasks,
                **({"group": group_summary} if group_summary else {}),
            }
        except HTTPException:
            raise
        except AuxiliaryWeightError as e:
            raise HTTPException(409, detail=str(e)) from None
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Quick download failed ({src}/{repo}): {e}")

    @app.get("/api/hub/files")
    def api_hub_files(source: str = "modelscope", repo_id: str = ""):
        if not repo_id.strip():
            raise HTTPException(status_code=400, detail="repo_id is required")
        try:
            hw = _hw()
            if source == "modelscope":
                return list_modelscope_files(repo_id, hw)
            if source == "github":
                return list_github_files(repo_id, hw)
            return list_huggingface_files(repo_id, hw, mirror=store.config.hf_mirror)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Hub files error ({source}/{repo_id}): {e}")

    # ---------------- Downloads ----------------

    @app.get("/api/downloads")
    def api_downloads():
        return {"tasks": downloads.list_tasks(), "groups": downloads.list_groups()}

    @app.get("/api/downloads/groups")
    def api_download_groups():
        return {"groups": downloads.list_groups()}

    @app.post("/api/downloads/groups")
    def api_start_download_group(req: DownloadGroupStartRequest):
        dest = req.dest_dir or store.config.download_dir
        try:
            return downloads.start_group(
                source=req.source,
                repo_id=req.repo_id,
                files=req.files,
                dest_dir=dest,
                avatar_url=req.avatar_url,
                group_id=req.group_id,
            )
        except AuxiliaryWeightError as e:
            raise HTTPException(409, detail=str(e)) from None
        except ValueError as e:
            raise HTTPException(400, detail=str(e)) from None

    @app.get("/api/downloads/groups/{group_id}")
    def api_get_download_group(group_id: str):
        grp = downloads.get_group(group_id)
        if not grp:
            raise HTTPException(status_code=404, detail="Download group not found")
        return grp

    @app.post("/api/downloads/groups/{group_id}/retry")
    def api_retry_download_group(group_id: str):
        try:
            grp = downloads.retry_group(group_id)
        except AuxiliaryWeightError as e:
            raise HTTPException(409, detail=str(e)) from None
        if not grp:
            raise HTTPException(status_code=404, detail="Download group not found")
        return grp

    @app.post("/api/downloads")
    def api_start_download(req: DownloadStartRequest):
        dest = req.dest_dir or store.config.download_dir
        try:
            return downloads.start(
                source=req.source,
                repo_id=req.repo_id,
                filename=req.filename,
                url=req.url,
                dest_dir=dest,
                total_bytes=req.total_bytes,
                expected_sha256=req.expected_sha256,
                avatar_url=req.avatar_url,
                alternate_urls=req.alternate_urls or None,
                group_id=req.group_id,
                allow_companion=req.allow_companion,
            )
        except AuxiliaryWeightError as e:
            raise HTTPException(409, detail=str(e)) from None

    @app.post("/api/downloads/{task_id}/cancel")
    def api_cancel_download(task_id: str):
        res = downloads.cancel(task_id)
        if not res:
            raise HTTPException(status_code=404, detail="Download task not found")
        return res

    @app.post("/api/downloads/{task_id}/retry")
    def api_retry_download(task_id: str):
        try:
            res = downloads.retry(task_id)
        except AuxiliaryWeightError as e:
            raise HTTPException(409, detail=str(e)) from None
        if not res:
            raise HTTPException(status_code=404, detail="Download task not found")
        return res

    @app.delete("/api/downloads/{task_id}")
    def api_delete_download(task_id: str):
        if not downloads.delete(task_id):
            raise HTTPException(status_code=404, detail="Download task not found")
        return {"deleted": True}

    @app.get("/api/gateway/logs")
    def api_gateway_logs():
        return {"entries": list(gateway_logs)}

    @app.get("/api/gateway/live")
    def api_gateway_live():
        now = time.time()
        with _tasks_lock:
            inflight = []
            for t in active_tasks.values():
                item = dict(t)
                item["elapsed_ms"] = round((now - float(t["started_at"])) * 1000.0, 1)
                inflight.append(item)
        inflight.sort(key=lambda x: x["started_at"], reverse=True)
        recent = list(gateway_logs)[:40]
        tps_vals = [float(x.get("tps") or 0.0) for x in recent if float(x.get("tps") or 0.0) > 0]
        err_count = sum(1 for x in recent if int(x.get("status") or 200) >= 400)
        hw = _hw()
        return {
            "active_tasks": inflight,
            "recent_logs": recent,
            "stats": {
                "active_count": len(inflight),
                "total_requests": len(gateway_logs),
                "avg_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
                "error_count": err_count,
            },
            "runtime": supervisor.status(),
            "hardware": {
                "gpus": hw.get("gpus") or [],
                "ram": hw.get("ram") or {},
                "total_vram_gib": hw.get("total_vram_gib") or 0.0,
            },
        }

    @app.get("/api/gateway/keys")
    def api_gateway_list_keys():
        primary = tunnel.ensure_api_key()
        extras = [k for k in (store.config.api_keys or []) if isinstance(k, dict) and k.get("key")]
        return {
            "primary_key": primary,
            "keys": extras,
        }

    @app.post("/api/gateway/keys")
    def api_gateway_create_key(req: ApiKeyCreateRequest):
        with store.locked():
            name = (req.name or "").strip()[:40] or f"API 密钥 #{len(store.config.api_keys or []) + 1}"
            entry = {
                "id": uuid.uuid4().hex[:10],
                "name": name,
                "key": "sk-cvllm-" + secrets.token_hex(12),
                "created_at": time.time(),
            }
            cur = [k for k in (store.config.api_keys or []) if isinstance(k, dict)]
            if len(cur) >= 32:
                raise HTTPException(status_code=409, detail="最多可保存 32 个设备密钥，请先移除一个未用密钥。")
            cur.insert(0, entry)
            store.update({"api_keys": cur})
            return {"ok": True, "key": entry, "keys": cur}

    @app.delete("/api/gateway/keys/{key_id}")
    def api_gateway_delete_key(key_id: str):
        with store.locked():
            before = [k for k in (store.config.api_keys or []) if isinstance(k, dict)]
            cur = [k for k in before if str(k.get("id")) != key_id]
            if len(cur) == len(before):
                raise HTTPException(status_code=404, detail="API key not found")
            store.update({"api_keys": cur})
            return {"ok": True, "keys": cur}

    # ---------------- Unified OpenAI & Anthropic Gateway ----------------

    @app.get("/props")
    def llama_props(request: Request):
        _require_api_key(request)
        st = supervisor.status()
        ctx = int(st.get("context_length") or store.config.context_length or 32768)
        return {
            "default_generation_settings": {"n_ctx": ctx},
            "model_alias": st.get("served_model_id") or "",
            "total_slots": int((st.get("options") or {}).get("parallel_slots") or 1),
        }

    @app.get("/v1/models")
    def v1_models(request: Request):
        _require_api_key(request)
        data = []
        seen_ids: set[str] = set()
        ready_list = supervisor.ready_slots()
        if not ready_list:
            # Compatibility fallback if supervisor.status() was directly mocked in unit tests
            st = supervisor.status()
            if st.get("status") == "ready" and st.get("served_model_id"):
                ready_list = [st]
        # A catalog ID can route to several active instances. Only advertise
        # no-thinking template support if every destination was validated.
        # Requested presets alone are unreliable after automatic fallback.
        direct_answer: dict[str, bool] = {}
        for item in ready_list:
            model_id = item.get("served_model_id")
            if not isinstance(model_id, str) or not model_id:
                continue
            direct_answer[model_id] = (
                direct_answer.get(model_id, True)
                and item.get("engine_id") == "standard"
                and (
                    item.get("backend_driver") == "native_cuda_core"
                    or item.get("backend_name") in ("llama.cpp", "Cosmic 原生推理核")
                )
                and bool(re.search(r"(?:^|[/-])qwen3[.]6-35b-a3b(?:[-_.]|$)", model_id, re.I))
            )
        for slot in ready_list:
            sid = slot.get("served_model_id")
            if not sid or sid in seen_ids:
                continue
            ctx = int(slot.get("context_length") or store.config.context_length or 32768)
            data.append({
                "id": sid,
                "object": "model",
                "created": int(slot.get("ready_at") or time.time()),
                "owned_by": f"cosmicvllm:{slot.get('engine_id') or 'cosmic'}",
                "cosmic_direct_answer": direct_answer.get(sid, False),
                "capability": "chat",
                "context_length": ctx,
                "max_model_len": ctx,
                "context_window": ctx,
                "slot_id": slot.get("slot_id"),
                "is_primary": bool(slot.get("is_primary")),
            })
            seen_ids.add(sid)
        for mm in media_studio.get_ready_model_entries():
            if mm["id"] not in seen_ids:
                data.append(mm)
                seen_ids.add(mm["id"])
        return {"object": "list", "data": data}

    async def _until_response(request: Request, task_id: str, started: float, query):
        from .upstream import while_connected
        def disconnected() -> None:
            _task_finish(task_id, 499, (time.perf_counter() - started) * 1000, error="client_disconnected")
        return await while_connected(request, query, disconnected)

    def _ready_route(request: Request, requested_model: str) -> dict[str, Any]:
        slot_id = request.headers.get("x-cosmic-slot", "").strip()
        workload = request.headers.get("x-cosmic-workload", "").strip().lower()
        try:
            selected = supervisor.select_ready_slot(requested_model, slot_id=slot_id, workload=workload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if selected is None and (slot_id or workload):
            raise HTTPException(status_code=503, detail="指定模型实例未就绪，请检查已挂载的模型。")
        return selected or supervisor.status()

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(request: Request):
        _require_api_key(request)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or len(raw_messages) == 0:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")
        requested_model = str(body.get("model") or "")
        st = _ready_route(request, requested_model)
        if st["status"] != "ready" or not st.get("backend_url"):
            raise HTTPException(status_code=503, detail=f"No model ready (status={st['status']}). Load a model in Cosmic Factory first.")

        body["model"] = st["served_model_id"]
        stream = bool(body.get("stream"))
        url = f"{st['backend_url']}/v1/chat/completions"
        eng_label = st.get("engine_label") or engine_display_name(st["engine_id"])
        source_label = _detect_call_source(request)
        task_id = uuid.uuid4().hex[:8]
        msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
        msg_count = len(msgs)
        tools_blob = ""
        if body.get("tools"):
            try:
                tools_blob = json.dumps(body["tools"], ensure_ascii=False)
            except Exception:
                tools_blob = ""
        est_prompt_tokens = _estimate_messages_prompt_tokens(msgs) + (
            estimate_text_tokens(tools_blob) if tools_blob else 0
        )
        _task_start(task_id, source_label, "/v1/chat/completions", st["served_model_id"], eng_label, stream, msg_count)
        t0 = time.perf_counter()

        if not stream:
            try:
                client = _get_local_http()
                r = await _until_response(request, task_id, t0, client.post(url, json=body))
            except httpx.HTTPError as e:
                dt_ms = round((time.perf_counter() - t0) * 1000, 1)
                _task_finish(task_id, 502, dt_ms, error=str(e))
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"推理核心连接中断或未响应: {e}", "type": "backend_error"}},
                )
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                resp_json = r.json()
            except Exception:
                resp_json = {
                    "error": {
                        "message": f"推理核心返回非 JSON 响应 (HTTP {r.status_code}): {(r.text or '')[:300]}",
                        "type": "backend_error",
                    }
                }
            if isinstance(resp_json, dict) and isinstance(resp_json.get("model"), str):
                rm = resp_json["model"]
                if "\\" in rm or "/" in rm or rm.lower().endswith(".gguf"):
                    resp_json["model"] = st["served_model_id"]
            usage = resp_json.get("usage") or {} if isinstance(resp_json, dict) else {}
            tim = resp_json.get("timings") or {} if isinstance(resp_json, dict) else {}
            status = r.status_code
            if 200 <= status < 300 and isinstance(resp_json, dict) and "error" not in resp_json and _empty_chat_completion(resp_json):
                status = 502
                resp_json = {"error": {"message": "推理核心未返回有效回复，请检查模型和推理引擎。", "type": "empty_completion"}}
            err_msg = ""
            if status >= 400 and isinstance(resp_json, dict):
                err_obj = resp_json.get("error")
                err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj or f"HTTP {r.status_code}")
            p_tok = int(usage.get("prompt_tokens") or tim.get("prompt_n") or est_prompt_tokens or 0)
            c_tok = int(usage.get("completion_tokens") or tim.get("predicted_n") or 0)
            _task_finish(
                task_id,
                status,
                dt_ms,
                tokens=c_tok,
                prompt_tokens=p_tok,
                tps=float(tim.get("predicted_per_second") or 0.0),
                error=err_msg,
            )
            return JSONResponse(status_code=status if status >= 400 or isinstance(resp_json, dict) and "error" not in resp_json else 502, content=resp_json)

        # Streaming: open upstream BEFORE returning StreamingResponse so HTTP 400/500 errors propagate cleanly!
        client = _get_local_http()
        try:
            req_out = client.build_request("POST", url, json=body)
            upstream_resp = await _until_response(request, task_id, t0, client.send(req_out, stream=True))
        except httpx.HTTPError as e:
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            _task_finish(task_id, 502, dt_ms, error=str(e))
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"推理核心连接中断或未响应: {e}", "type": "backend_error"}},
            )

        if upstream_resp.status_code >= 400:
            raw_err = await upstream_resp.aread()
            await upstream_resp.aclose()
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                err_json = json.loads(raw_err.decode("utf-8", errors="replace"))
            except Exception:
                err_json = {"error": {"message": raw_err.decode("utf-8", errors="replace")[:400], "type": "backend_error"}}
            err_msg = ""
            if isinstance(err_json, dict):
                eo = err_json.get("error")
                err_msg = eo.get("message", str(eo)) if isinstance(eo, dict) else str(eo or f"HTTP {upstream_resp.status_code}")
            _task_finish(task_id, upstream_resp.status_code, dt_ms, error=err_msg)
            return JSONResponse(status_code=upstream_resp.status_code, content=err_json)

        async def event_stream():
            from .stream_usage import CompletionStream

            def stream_error(message: str) -> bytes:
                payload = json.dumps({"error": {"message": message, "type": "stream_error"}}, ensure_ascii=False)
                return f"data: {payload}\n\n".encode("utf-8")

            first_t = None
            status_code = upstream_resp.status_code
            metrics = CompletionStream(est_prompt_tokens)
            err_text = ""
            sent_prefill_hint = False
            is_cosmic_bot_caller = "Cosmic Bot" in source_label
            aiter = upstream_resp.aiter_bytes().__aiter__()
            # CRITICAL: Use non-cancelling asyncio.wait() instead of asyncio.wait_for()!
            # asyncio.wait_for() cancels __anext__() on timeout, permanently closing the httpx stream
            # during long >12s prompt prefills and causing "Stream ended before completion".
            next_task: asyncio.Task[bytes] | None = asyncio.ensure_future(aiter.__anext__())
            try:
                # Immediately flush a valid initial OpenAI SSE role frame so reverse tunnel & HTTP proxies
                # establish streaming headers right away instead of buffering silently during long prefill.
                init_chunk = json.dumps(
                    {
                        "id": f"chatcmpl-{task_id}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": st["served_model_id"],
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    },
                    ensure_ascii=False,
                )
                yield f"data: {init_chunk}\n\n".encode("utf-8")

                while next_task is not None:
                    done, _ = await asyncio.wait({next_task}, timeout=7.5)
                    if not done:
                        elapsed_s = time.perf_counter() - t0
                        # For Cosmic Bot long-context prefills (>14s, e.g. 30K–64K system+tools prompts),
                        # emit a single live thinking status chunk before Cosmic Bot's 20s first-reply watchdog
                        # so users see real prefill progress instead of a false "hasn't heard back yet" warning!
                        if is_cosmic_bot_caller and first_t is None and not sent_prefill_hint and elapsed_s >= 14.0:
                            sent_prefill_hint = True
                            k_est = max(1, int(round(est_prompt_tokens / 1000.0)))
                            hint_chunk = json.dumps(
                                {
                                    "id": f"chatcmpl-{task_id}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": st["served_model_id"],
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "reasoning_content": f"正在本机算力节点预填充上下文（约 {k_est}K tokens），马上开始回复...\n"
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                            yield f"data: {hint_chunk}\n\n".encode("utf-8")
                        else:
                            # Emit standard SSE comment keepalive without cancelling upstream prefill!
                            yield b": keepalive\n\n"
                        continue
                    try:
                        chunk = next_task.result()
                    except StopAsyncIteration:
                        chunk = b""
                        next_task = None
                    wire = metrics.feed(chunk, eof=next_task is None)
                    if metrics.first and first_t is None:
                        first_t = time.perf_counter()
                        _task_tick(task_id, first_token=True)
                    if metrics.error:
                        status_code, err_text = 502, "推理流返回错误"
                    elif metrics.failure:
                        status_code, err_text = 502, metrics.failure
                        # The HTTP headers are committed. Report failure in-band before [DONE].
                        failure = stream_error(err_text)
                        if metrics.done:
                            wire = failure + wire
                        else:
                            if wire and not wire.endswith((b"\n\n", b"\r\n\r\n")):
                                wire += b"\n\n"
                            wire += failure + b"data: [DONE]\n\n"
                    if next_task is not None and not (metrics.done or metrics.failure):
                        next_task = asyncio.ensure_future(aiter.__anext__())
                    if wire:
                        yield wire
                    if metrics.done or metrics.failure:
                        break
            except asyncio.CancelledError:
                status_code = 499
                err_text = "客户端主动取消生成"
                raise
            except Exception:
                status_code = 502
                err_text = "推理流中断，请检查引擎状态后重试。"
                if not metrics.error:
                    yield stream_error(err_text) + b"data: [DONE]\n\n"
            finally:
                await close_stream(upstream_resp, next_task)
                dt_ms = round((time.perf_counter() - t0) * 1000, 1)
                ttft_ms = round((first_t - t0) * 1000, 1) if first_t else None
                _task_finish(
                    task_id,
                    status_code,
                    dt_ms,
                    ttft_ms=ttft_ms,
                    tokens=metrics.tokens,
                    prompt_tokens=metrics.prompt_tokens,
                    tps=metrics.tps,
                    error=err_text,
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/messages")
    async def v1_anthropic_messages(request: Request):
        _require_api_key(request)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or len(raw_messages) == 0:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")
        requested_model = str(body.get("model") or "")
        st = _ready_route(request, requested_model)
        if st["status"] != "ready" or not st.get("backend_url"):
            raise HTTPException(status_code=503, detail="No model ready in Cosmic Factory.")
        eng_label = st.get("engine_label") or engine_display_name(st["engine_id"])
        source_label = _detect_call_source(request)
        task_id = uuid.uuid4().hex[:8]
        want_stream = bool(body.get("stream"))
        msg_count = len(body.get("messages") or []) if isinstance(body.get("messages"), list) else 0
        est_prompt_tokens = estimate_text_tokens(body.get("system") or "") + estimate_text_tokens(body.get("messages") or [])
        _task_start(task_id, source_label, "/v1/messages", st["served_model_id"], eng_label, want_stream, msg_count)
        t0 = time.perf_counter()

        if st.get("supports_anthropic_native"):
            body["model"] = st["served_model_id"]
            url = f"{st['backend_url']}/v1/messages"
            client = _get_local_http()
            if want_stream:
                try:
                    req_out = client.build_request("POST", url, json=body)
                    upstream_resp = await _until_response(request, task_id, t0, client.send(req_out, stream=True))
                except httpx.HTTPError as e:
                    _task_finish(task_id, 502, (time.perf_counter() - t0) * 1000, error=str(e))
                    return JSONResponse(status_code=502, content={"error": {"type": "backend_error", "message": str(e)}})
                if upstream_resp.status_code >= 400:
                    raw_err = await upstream_resp.aread()
                    await upstream_resp.aclose()
                    _task_finish(task_id, upstream_resp.status_code, (time.perf_counter() - t0) * 1000, error=raw_err.decode("utf-8", "replace")[:200])
                    return Response(content=raw_err, status_code=upstream_resp.status_code, media_type="application/json")

                async def passthrough():
                    first_t = None
                    toks = 0
                    prompt_toks = est_prompt_tokens
                    st_code = upstream_resp.status_code
                    err_t = ""
                    try:
                        async for chunk in upstream_resp.aiter_bytes():
                            if chunk:
                                if first_t is None:
                                    first_t = time.perf_counter()
                                    _task_tick(task_id, first_token=True)
                                n_ev = chunk.count(b"content_block_delta")
                                if n_ev:
                                    toks += n_ev
                                    _task_tick(task_id, tokens_delta=n_ev)
                                yield chunk
                    except asyncio.CancelledError:
                        st_code = 499
                        err_t = "客户端主动取消生成"
                        raise
                    except Exception as e:
                        st_code = 502
                        err_t = str(e)
                    finally:
                        await close_stream(upstream_resp)
                        _task_finish(
                            task_id,
                            st_code,
                            (time.perf_counter() - t0) * 1000,
                            ttft_ms=((first_t - t0) * 1000 if first_t else None),
                            tokens=toks,
                            prompt_tokens=prompt_toks,
                            error=err_t,
                        )

                return StreamingResponse(passthrough(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            try:
                r = await _until_response(request, task_id, t0, client.post(url, json=body))
            except httpx.HTTPError as e:
                _task_finish(task_id, 502, (time.perf_counter() - t0) * 1000, error=str(e))
                return JSONResponse(status_code=502, content={"error": {"type": "backend_error", "message": str(e)}})
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                resp_json = r.json()
            except Exception:
                resp_json = {"error": {"type": "backend_error", "message": (r.text or "")[:300]}}
            u_obj = (resp_json.get("usage") or {}) if isinstance(resp_json, dict) else {}
            in_toks = int(u_obj.get("input_tokens") or est_prompt_tokens)
            out_toks = int(u_obj.get("output_tokens") or 0)
            _task_finish(task_id, r.status_code, dt_ms, tokens=out_toks, prompt_tokens=in_toks, error="" if r.status_code < 400 else str(resp_json)[:200])
            return JSONResponse(status_code=r.status_code, content=resp_json)

        oai_msgs: list[dict[str, Any]] = []
        if body.get("system"):
            sys_txt = body["system"] if isinstance(body["system"], str) else " ".join(
                b.get("text", "") for b in body["system"] if isinstance(b, dict)
            )
            oai_msgs.append({"role": "system", "content": sys_txt})
        for m in body.get("messages") or []:
            role = m.get("role", "user")
            c = m.get("content")
            if isinstance(c, list):
                text_parts: list[str] = []
                tool_calls_out: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "text":
                        text_parts.append(str(b.get("text") or ""))
                    elif btype == "tool_use":
                        tool_calls_out.append({
                            "id": str(b.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name") or ""),
                                "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                            },
                        })
                    elif btype == "tool_result":
                        rc = b.get("content")
                        if isinstance(rc, list):
                            rc_txt = "\n".join(str(x.get("text") or "") for x in rc if isinstance(x, dict))
                        else:
                            rc_txt = str(rc or "")
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": str(b.get("tool_use_id") or ""),
                            "content": rc_txt,
                        })
                if tool_calls_out:
                    oai_msgs.append({
                        "role": "assistant",
                        "content": "\n".join(text_parts) if text_parts else None,
                        "tool_calls": tool_calls_out,
                    })
                elif tool_results:
                    if text_parts:
                        oai_msgs.append({"role": role, "content": "\n".join(text_parts)})
                    oai_msgs.extend(tool_results)
                else:
                    oai_msgs.append({"role": role, "content": "\n".join(text_parts)})
            else:
                oai_msgs.append({"role": role, "content": str(c or "")})

        oai_payload: dict[str, Any] = {
            "model": st["served_model_id"],
            "messages": oai_msgs,
            "max_tokens": int(body.get("max_tokens") or 1024),
            "temperature": float(body.get("temperature", 0.7)),
            "stream": False,
        }
        if isinstance(body.get("tools"), list) and body["tools"]:
            oai_tools = []
            for t in body["tools"]:
                if isinstance(t, dict) and t.get("name"):
                    oai_tools.append({
                        "type": "function",
                        "function": {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or ""),
                            "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                        },
                    })
            if oai_tools:
                oai_payload["tools"] = oai_tools
                tc = body.get("tool_choice")
                if isinstance(tc, dict):
                    tc_type = tc.get("type")
                    if tc_type == "auto":
                        oai_payload["tool_choice"] = "auto"
                    elif tc_type == "any":
                        oai_payload["tool_choice"] = "required"
                    elif tc_type == "tool" and tc.get("name"):
                        oai_payload["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}

        client = _get_local_http()
        try:
            r = await _until_response(request, task_id, t0, client.post(f"{st['backend_url']}/v1/chat/completions", json=oai_payload))
        except httpx.HTTPError as e:
            _task_finish(task_id, 502, (time.perf_counter() - t0) * 1000, error=str(e))
            raise HTTPException(status_code=502, detail=f"推理核心连接中断: {e}")
        try:
            oai = r.json()
        except Exception:
            _task_finish(task_id, 502, (time.perf_counter() - t0) * 1000, error=(r.text or "")[:200])
            raise HTTPException(status_code=502, detail=f"推理核心返回非 JSON 响应 (HTTP {r.status_code}): {(r.text or '')[:240]}")
        if r.status_code >= 400:
            detail_err = (oai.get("error") or {}).get("message") if isinstance(oai, dict) else str(oai)
            _task_finish(task_id, r.status_code, (time.perf_counter() - t0) * 1000, error=str(detail_err))
            raise HTTPException(status_code=r.status_code, detail=detail_err)
        choice0 = (oai.get("choices") or [{}])[0]
        msg0 = choice0.get("message") or {}
        text = msg0.get("content") or ""
        raw_tcs = msg0.get("tool_calls") if isinstance(msg0.get("tool_calls"), list) else []
        anth_content: list[dict[str, Any]] = []
        if text:
            anth_content.append({"type": "text", "text": text})
        for tc in raw_tcs:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            parsed_input: Any = {}
            if isinstance(raw_args, dict):
                parsed_input = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed_input = json.loads(raw_args)
                except Exception:
                    parsed_input = {"raw": raw_args}
            anth_content.append({
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or ""),
                "input": parsed_input,
            })
        if not anth_content:
            anth_content.append({"type": "text", "text": ""})
        stop_reason = "tool_use" if raw_tcs else ("max_tokens" if choice0.get("finish_reason") == "length" else "end_turn")
        usage = oai.get("usage") or {}
        in_toks = int(usage.get("prompt_tokens") or est_prompt_tokens)
        out_toks = int(usage.get("completion_tokens") or estimate_text_tokens(text))
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        _task_finish(
            task_id,
            200,
            dt_ms,
            tokens=out_toks,
            prompt_tokens=in_toks,
        )
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        if want_stream:
            async def synth_anth_sse():
                yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'model': st['served_model_id'], 'content': [], 'stop_reason': None, 'usage': {'input_tokens': in_toks, 'output_tokens': 0}}}, ensure_ascii=False)}\n\n"
                for idx, blk in enumerate(anth_content):
                    if blk["type"] == "text":
                        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'text', 'text': ''}}, ensure_ascii=False)}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'text_delta', 'text': blk['text']}}, ensure_ascii=False)}\n\n"
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n"
                    elif blk["type"] == "tool_use":
                        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'tool_use', 'id': blk['id'], 'name': blk['name'], 'input': {}}}, ensure_ascii=False)}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(blk['input'], ensure_ascii=False)}}, ensure_ascii=False)}\n\n"
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n"
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason}, 'usage': {'output_tokens': out_toks}})}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
            return StreamingResponse(synth_anth_sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": st["served_model_id"],
            "content": anth_content,
            "stop_reason": stop_reason,
            "usage": {
                "input_tokens": in_toks,
                "output_tokens": out_toks,
            },
        }

    # ---------------- Multimodal Studio (Speech · Video · Digital Human) ----------------

    async def _parse_multipart_or_json(request: Request) -> tuple[dict[str, Any], dict[str, tuple[str, bytes]]]:
        """Parse either application/json or multipart/form-data without requiring python-multipart."""
        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in ctype:
            from email.parser import BytesParser
            from email.policy import default as email_default

            raw_body = await request.body()
            header_block = f"Content-Type: {request.headers.get('content-type')}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
            msg = BytesParser(policy=email_default).parsebytes(header_block + raw_body)
            fields: dict[str, Any] = {}
            files: dict[str, tuple[str, bytes]] = {}
            if msg.is_multipart():
                for part in msg.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    if not name:
                        continue
                    fname = part.get_filename()
                    payload = part.get_payload(decode=True) or b""
                    if fname:
                        files[str(name)] = (str(fname), payload)
                    else:
                        fields[str(name)] = payload.decode("utf-8", errors="replace")
            return fields, files
        try:
            body = await request.json()
            return (body if isinstance(body, dict) else {}), {}
        except Exception:
            return {}, {}

    @app.get("/api/media/status")
    def api_media_status(edition: str | None = None):
        ed = resolve_edition(edition)
        return media_studio.status(edition=ed, hw=_hw())

    @app.post("/api/media/engines/{engine_id}/install")
    def api_media_install_engine(engine_id: str, edition: str | None = None):
        ed = resolve_edition(edition)
        try:
            res = media_studio.install_engine(engine_id, edition=ed)
            return {**res, "status": media_studio.status(edition=ed, hw=_hw())}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/media/models/{model_id}/download")
    def api_media_download_model(model_id: str, edition: str | None = None):
        ed = resolve_edition(edition)
        try:
            res = media_studio.download_model(model_id, edition=ed)
            return {**res, "status": media_studio.status(edition=ed, hw=_hw())}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/media/models/{model_id}")
    def api_media_delete_model(model_id: str, edition: str | None = None):
        ed = resolve_edition(edition)
        ok = media_studio.delete_downloaded_model(model_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Downloaded multimodal model not found")
        return {"ok": True, "status": media_studio.status(edition=ed, hw=_hw())}

    @app.get("/api/media/voices")
    def api_media_voices():
        return {"voices": media_studio.list_voices()}

    @app.post("/api/media/voices")
    async def api_media_add_voice(request: Request):
        fields, files = await _parse_multipart_or_json(request)
        name = str(fields.get("name") or "自定义音色")
        ref_text = str(fields.get("ref_text") or "")
        lang = str(fields.get("lang") or "zh")
        if "file" in files:
            fname, raw = files["file"]
        else:
            b64 = str(fields.get("audio_base64") or fields.get("data_url") or "")
            if not b64:
                raise HTTPException(status_code=400, detail="请上传参考音频文件 (3–15 秒清晰人声)")
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64)
            fname = str(fields.get("filename") or "ref.wav")
        try:
            item = media_studio.add_voice(name=name, audio_bytes=raw, filename=fname, ref_text=ref_text, lang=lang)
            return {"ok": True, "voice": item, "voices": media_studio.list_voices()}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/media/voices/{voice_id}")
    def api_media_delete_voice(voice_id: str):
        ok = media_studio.delete_voice(voice_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Voice profile not found")
        return {"ok": True, "voices": media_studio.list_voices()}

    @app.get("/api/media/avatars")
    def api_media_avatars():
        return {"avatars": media_studio.list_avatars()}

    @app.post("/api/media/avatars")
    async def api_media_add_avatar(request: Request):
        fields, files = await _parse_multipart_or_json(request)
        name = str(fields.get("name") or "数字人主播")
        default_voice = str(fields.get("default_voice") or "zh-female-warm")
        if "file" in files:
            fname, raw = files["file"]
        else:
            b64 = str(fields.get("media_base64") or fields.get("data_url") or "")
            if not b64:
                raise HTTPException(status_code=400, detail="请上传数字人正面照片或循环底片视频")
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64)
            fname = str(fields.get("filename") or "avatar.png")
        try:
            item = media_studio.add_avatar(name=name, media_bytes=raw, filename=fname, default_voice=default_voice)
            return {"ok": True, "avatar": item, "avatars": media_studio.list_avatars()}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/media/avatars/{avatar_id}/preview")
    def api_media_avatar_preview(avatar_id: str):
        p = media_studio.get_avatar_path(avatar_id)
        if not p:
            raise HTTPException(status_code=404, detail="Avatar not found")
        ext = p.suffix.lower()
        mime = "video/mp4" if ext in (".mp4", ".mov") else ("image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png"))
        return FileResponse(str(p), media_type=mime)

    @app.delete("/api/media/avatars/{avatar_id}")
    def api_media_delete_avatar(avatar_id: str):
        ok = media_studio.delete_avatar(avatar_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Avatar not found")
        return {"ok": True, "avatars": media_studio.list_avatars()}

    @app.get("/api/media/tasks")
    def api_media_tasks(kind: str | None = None):
        return {"tasks": media_studio.list_tasks(kind=kind)}

    @app.post("/api/media/tasks/{task_id}/cancel")
    def api_media_cancel_task(task_id: str):
        t = media_studio.cancel_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"ok": True, "task": t}

    @app.delete("/api/media/tasks/{task_id}")
    def api_media_delete_task(task_id: str):
        ok = media_studio.delete_task(task_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"ok": True}

    # --- OpenAI-Compatible Audio APIs (/v1/audio/speech, /v1/audio/transcriptions, /v1/audio/voices) ---

    @app.get("/v1/audio/voices")
    def v1_audio_voices(request: Request):
        _require_api_key(request)
        return {"object": "list", "data": media_studio.list_voices()}

    @app.post("/v1/audio/speech")
    async def v1_audio_speech(request: Request):
        _require_api_key(request)
        fields, _files = await _parse_multipart_or_json(request)
        text = str(fields.get("input") or fields.get("text") or "").strip()
        model = str(fields.get("model") or "cosmic-speech-kokoro")
        voice = str(fields.get("voice") or "zh-female-warm")
        fmt = str(fields.get("response_format") or "wav")
        speed = float(fields.get("speed") or 1.0)
        ref_b64 = str(fields.get("ref_audio_base64") or "")
        ref_text = str(fields.get("ref_text") or "")
        instruct = str(fields.get("instruct") or "")
        if not text:
            raise HTTPException(status_code=400, detail="Missing 'input' text for speech synthesis.")

        tid = uuid.uuid4().hex[:8]
        _task_start(tid, _detect_call_source(request), "/v1/audio/speech", model, "Cosmic 语音引擎", False, 1)
        t0 = time.perf_counter()
        try:
            audio_bytes, media_type, meta = await asyncio.to_thread(
                media_studio.synthesize_speech,
                text=text,
                model=model,
                voice=voice,
                response_format=fmt,
                speed=speed,
                ref_audio_base64=ref_b64,
                ref_text=ref_text,
                instruct=instruct,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            _task_finish(tid, 200, dt_ms, tokens=max(1, len(text)))
            return Response(
                content=audio_bytes,
                media_type=media_type,
                headers={
                    "X-Cosmic-Media-Engine": str(meta.get("engine") or "cosmic-speech"),
                    "X-Cosmic-Audio-Duration": str(meta.get("duration_s") or 0),
                    "Content-Disposition": f'inline; filename="cosmic-speech.{meta.get("format", "wav")}"',
                },
            )
        except Exception as e:
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            _task_finish(tid, 400, dt_ms, error=str(e))
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/v1/audio/transcriptions")
    async def v1_audio_transcriptions(request: Request):
        _require_api_key(request)
        fields, files = await _parse_multipart_or_json(request)
        model = str(fields.get("model") or "cosmic-asr-whisper-turbo")
        language = str(fields.get("language") or "")
        prompt = str(fields.get("prompt") or "")
        resp_fmt = str(fields.get("response_format") or "json")
        if "file" in files:
            fname, raw = files["file"]
        else:
            b64 = str(fields.get("audio_base64") or fields.get("data_url") or "")
            if not b64:
                raise HTTPException(status_code=400, detail="Missing audio 'file' or 'audio_base64'.")
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64)
            fname = str(fields.get("filename") or "audio.wav")

        tid = uuid.uuid4().hex[:8]
        _task_start(tid, _detect_call_source(request), "/v1/audio/transcriptions", model, "Cosmic 语音识别", False, 1)
        t0 = time.perf_counter()
        try:
            res = await asyncio.to_thread(
                media_studio.transcribe_audio,
                audio_bytes=raw,
                filename=fname,
                model=model,
                language=language,
                prompt=prompt,
                response_format=resp_fmt,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            _task_finish(tid, 200, dt_ms, tokens=max(1, len(str(res.get("text") or ""))))
            if resp_fmt == "text":
                return Response(content=str(res.get("text") or ""), media_type="text/plain; charset=utf-8")
            if resp_fmt == "srt":
                return Response(content=str(res.get("srt") or ""), media_type="text/plain; charset=utf-8")
            return res
        except Exception as e:
            dt_ms = round((time.perf_counter() - t0) * 1000, 1)
            _task_finish(tid, 400, dt_ms, error=str(e))
            raise HTTPException(status_code=400, detail=str(e))

    # --- OpenAI & CosmicAPI-Compatible Async Video APIs (/v1/videos, /v1/videos/generations, /v1/videos/{id}/content) ---

    async def _handle_video_submit(request: Request):
        _require_api_key(request)
        fields, files = await _parse_multipart_or_json(request)
        prompt = str(fields.get("prompt") or "").strip()
        model = str(fields.get("model") or "cosmic-video-wan21-1.3b")
        neg = str(fields.get("negative_prompt") or "")
        size = str(fields.get("size") or "832x480")
        seconds = int(float(fields.get("seconds") or 3))
        fps = int(float(fields.get("fps") or 16))
        steps = int(float(fields.get("steps") or 24))
        guidance = float(fields.get("guidance_scale") or 5.0)
        seed = int(fields["seed"]) if fields.get("seed") not in (None, "") else None
        auto_eject = str(fields.get("auto_eject_llm", "true")).lower() not in ("false", "0", "no")
        img_b64 = str(fields.get("image_base64") or fields.get("input_reference") or "")
        if not img_b64 and "input_reference" in files:
            img_b64 = base64.b64encode(files["input_reference"][1]).decode("ascii")
        if not img_b64 and "image" in files:
            img_b64 = base64.b64encode(files["image"][1]).decode("ascii")

        tid = uuid.uuid4().hex[:8]
        _task_start(tid, _detect_call_source(request), "/v1/videos", model, "Cosmic 视频引擎", False, 1)
        t0 = time.perf_counter()
        try:
            job = media_studio.submit_video_job(
                prompt=prompt,
                model=model,
                negative_prompt=neg,
                image_base64=img_b64,
                size=size,
                seconds=seconds,
                fps=fps,
                steps=steps,
                guidance_scale=guidance,
                seed=seed,
                auto_eject_llm=auto_eject,
            )
            _task_finish(tid, 200, round((time.perf_counter() - t0) * 1000, 1))
            return job
        except ValueError as e:
            _task_finish(tid, 400, round((time.perf_counter() - t0) * 1000, 1), error=str(e))
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/v1/videos")
    async def v1_videos_create(request: Request):
        return await _handle_video_submit(request)

    @app.post("/v1/videos/generations")
    async def v1_videos_generations(request: Request):
        return await _handle_video_submit(request)

    @app.post("/v1/video/generations")
    async def v1_video_generations_alias(request: Request):
        return await _handle_video_submit(request)

    @app.get("/v1/videos")
    def v1_videos_list(request: Request):
        _require_api_key(request)
        return {"object": "list", "data": media_studio.list_tasks(kind="video")}

    @app.get("/v1/videos/{task_id}")
    def v1_videos_get(task_id: str, request: Request):
        _require_api_key(request)
        t = media_studio.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Video task not found")
        return t

    @app.get("/v1/video/generations/{task_id}")
    def v1_video_generations_get(task_id: str, request: Request):
        _require_api_key(request)
        t = media_studio.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Video task not found")
        return t

    @app.get("/v1/videos/{task_id}/content")
    def v1_videos_content(task_id: str, request: Request):
        _require_api_key(request)
        out = media_studio.get_task_output_path(task_id)
        if not out:
            raise HTTPException(status_code=404, detail="Video content not ready or not found")
        return FileResponse(str(out), media_type="video/mp4", filename=f"{task_id}.mp4")

    # --- OpenAI-Compatible Image Generation APIs (/v1/images/generations, /v1/images/edits, /v1/images/{id}/content) ---

    async def _handle_image_submit(request: Request, force_async: bool = False):
        _require_api_key(request)
        fields, files = await _parse_multipart_or_json(request)
        prompt = str(fields.get("prompt") or "").strip()
        model = str(fields.get("model") or "cosmic-image-flux2-klein-4b")
        neg = str(fields.get("negative_prompt") or "")
        size = str(fields.get("size") or "1024x1024")
        steps = int(float(fields.get("steps") or 8))
        guidance = float(fields.get("guidance_scale") or 3.5)
        seed = int(fields["seed"]) if fields.get("seed") not in (None, "") else None
        resp_fmt = str(fields.get("response_format") or "url")
        async_mode = force_async or str(fields.get("async_mode") or "false").lower() in ("true", "1", "yes")
        auto_eject = str(fields.get("auto_eject_llm", "true")).lower() not in ("false", "0", "no")
        img_b64 = str(fields.get("image_base64") or "")
        if not img_b64 and "image" in files:
            img_b64 = base64.b64encode(files["image"][1]).decode("ascii")

        tid = uuid.uuid4().hex[:8]
        _task_start(tid, _detect_call_source(request), "/v1/images/generations", model, "Cosmic 图像引擎", False, 1)
        t0 = time.perf_counter()
        try:
            if async_mode:
                job = media_studio.submit_image_job(
                    prompt=prompt,
                    model=model,
                    negative_prompt=neg,
                    image_base64=img_b64,
                    size=size,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                    auto_eject_llm=auto_eject,
                )
                _task_finish(tid, 200, round((time.perf_counter() - t0) * 1000, 1))
                return job
            res = await asyncio.to_thread(
                media_studio.generate_image_sync,
                prompt=prompt,
                model=model,
                negative_prompt=neg,
                image_base64=img_b64,
                size=size,
                steps=steps,
                guidance_scale=guidance,
                seed=seed,
                response_format=resp_fmt,
                auto_eject_llm=auto_eject,
            )
            _task_finish(tid, 200, round((time.perf_counter() - t0) * 1000, 1))
            return res
        except Exception as e:
            _task_finish(tid, 400, round((time.perf_counter() - t0) * 1000, 1), error=str(e))
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/v1/images/generations")
    async def v1_images_generations(request: Request):
        return await _handle_image_submit(request, force_async=False)

    @app.post("/v1/images/edits")
    async def v1_images_edits(request: Request):
        return await _handle_image_submit(request, force_async=False)

    @app.post("/v1/images/jobs")
    async def v1_images_jobs(request: Request):
        return await _handle_image_submit(request, force_async=True)

    @app.get("/v1/images")
    def v1_images_list(request: Request):
        _require_api_key(request)
        return {"object": "list", "data": media_studio.list_tasks(kind="image")}

    @app.get("/v1/images/{task_id}")
    def v1_images_get(task_id: str, request: Request):
        _require_api_key(request)
        t = media_studio.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Image task not found")
        return t

    @app.get("/v1/images/{task_id}/content")
    def v1_images_content(task_id: str, request: Request):
        _require_api_key(request)
        out = media_studio.get_task_output_path(task_id)
        if not out:
            raise HTTPException(status_code=404, detail="Image content not ready or not found")
        return FileResponse(str(out), media_type="image/png", filename=f"{task_id}.png")

    # --- Cosmic Koubo Digital Human APIs (/v1/digital-human/*) ---

    @app.get("/v1/digital-human/avatars")
    def v1_dh_avatars(request: Request):
        _require_api_key(request)
        return {"object": "list", "data": media_studio.list_avatars()}

    @app.post("/v1/digital-human/generations")
    async def v1_dh_generate(request: Request):
        _require_api_key(request)
        fields, files = await _parse_multipart_or_json(request)
        model = str(fields.get("model") or "cosmic-avatar-musetalk")
        avatar_id = str(fields.get("avatar_id") or "")
        avatar_img_b64 = str(fields.get("avatar_image_base64") or "")
        avatar_vid_b64 = str(fields.get("avatar_video_base64") or "")
        audio_b64 = str(fields.get("audio_base64") or "")
        if "avatar_image" in files and not avatar_img_b64:
            avatar_img_b64 = base64.b64encode(files["avatar_image"][1]).decode("ascii")
        if "avatar_video" in files and not avatar_vid_b64:
            avatar_vid_b64 = base64.b64encode(files["avatar_video"][1]).decode("ascii")
        if "audio" in files and not audio_b64:
            audio_b64 = base64.b64encode(files["audio"][1]).decode("ascii")

        tid = uuid.uuid4().hex[:8]
        _task_start(tid, _detect_call_source(request), "/v1/digital-human/generations", model, "Cosmic 口播数字人", False, 1)
        t0 = time.perf_counter()
        try:
            job = media_studio.submit_digital_human_job(
                model=model,
                avatar_id=avatar_id,
                avatar_image_base64=avatar_img_b64,
                avatar_video_base64=avatar_vid_b64,
                text=str(fields.get("text") or fields.get("script") or ""),
                voice=str(fields.get("voice") or "zh-female-warm"),
                tts_model=str(fields.get("tts_model") or "cosmic-speech-kokoro"),
                audio_base64=audio_b64,
                aspect_ratio=str(fields.get("aspect_ratio") or "9:16"),
                resolution=str(fields.get("resolution") or "720p"),
                fps=int(float(fields.get("fps") or 25)),
                auto_eject_llm=str(fields.get("auto_eject_llm", "true")).lower() not in ("false", "0", "no"),
            )
            _task_finish(tid, 200, round((time.perf_counter() - t0) * 1000, 1))
            return job
        except ValueError as e:
            _task_finish(tid, 400, round((time.perf_counter() - t0) * 1000, 1), error=str(e))
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/v1/digital-human")
    def v1_dh_list(request: Request):
        _require_api_key(request)
        return {"object": "list", "data": media_studio.list_tasks(kind="digital_human")}

    @app.get("/v1/digital-human/{task_id}")
    def v1_dh_get(task_id: str, request: Request):
        _require_api_key(request)
        t = media_studio.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="Digital human task not found")
        return t

    @app.get("/v1/digital-human/{task_id}/content")
    def v1_dh_content(task_id: str, request: Request):
        _require_api_key(request)
        out = media_studio.get_task_output_path(task_id)
        if not out:
            raise HTTPException(status_code=404, detail="Digital human video not ready or not found")
        return FileResponse(str(out), media_type="video/mp4", filename=f"{task_id}.mp4")

    # ---------------- Serve Built Desktop / Web UI (Tunnel Prefix Aware!) ----------------

    project_root = Path(__file__).resolve().parent.parent
    ui_candidates = [
        Path(os.environ["COSMICVLLM_UI_DIR"]) if os.environ.get("COSMICVLLM_UI_DIR") else None,
        project_root / "desktop" / "dist" / "renderer",
        project_root / "renderer",
        project_root.parent / "renderer",
    ]
    ui_dir = next((c for c in ui_candidates if c and c.is_dir() and (c / "index.html").is_file()), None)
    if ui_dir is not None:
        assets_dir = ui_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
        art_dir = ui_dir / "art"
        if art_dir.is_dir():
            app.mount("/art", StaticFiles(directory=str(art_dir)), name="art")

        @app.api_route("/favicon.svg", methods=["GET", "HEAD"])
        def serve_favicon():
            fav = ui_dir / "favicon.svg"
            if fav.is_file():
                return FileResponse(str(fav), media_type="image/svg+xml")
            raise HTTPException(status_code=404)

        @app.api_route("/favicon.png", methods=["GET", "HEAD"])
        def serve_favicon_png():
            fav = ui_dir / "favicon.png"
            if fav.is_file():
                return FileResponse(str(fav), media_type="image/png")
            raise HTTPException(status_code=404)

        @app.api_route("/cosmic-mark.svg", methods=["GET", "HEAD"])
        def serve_mark():
            mk = ui_dir / "cosmic-mark.svg"
            if mk.is_file():
                return FileResponse(str(mk), media_type="image/svg+xml")
            raise HTTPException(status_code=404)

        @app.api_route("/", methods=["GET", "HEAD"])
        def serve_index(request: Request):
            idx = ui_dir / "index.html"
            if not idx.is_file():
                return {"product": "CosmicVLLM", "version": __version__, "status": "api_only"}
            prefix = (request.headers.get("x-cosmic-tunnel-prefix") or "").rstrip("/")
            if not prefix:
                return FileResponse(str(idx))
            html = idx.read_text(encoding="utf-8")
            inject = f'<base href="{prefix}/" /><script>window.__COSMIC_BASE_PATH__={prefix!r};</script>'
            html = html.replace("<head>", f"<head>\n    {inject}", 1)
            html = (
                html.replace('src="/assets/', 'src="assets/')
                .replace('href="/assets/', 'href="assets/')
                .replace('href="/favicon.svg', 'href="favicon.svg')
                .replace('href="/favicon.png', 'href="favicon.png')
            )
            return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    # ---------------- Reverse Proxy for Embedded LLaMA-Factory WebUI ----------------

    def _finetune_upstream_base() -> str:
        st = finetune.status()
        return f"http://127.0.0.1:{int(st.get('port') or 7860)}"

    async def _proxy_finetune_ui(request: Request, subpath: str = ""):
        import json as _json

        ft_st = finetune.status()
        prefix = (request.headers.get("x-cosmic-tunnel-prefix") or "").rstrip("/")
        mount_prefix = f"{prefix}/finetune-ui"
        if not ft_st.get("running"):
            return HTMLResponse(
                f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
                <body style="margin:0;min-height:100dvh;display:grid;place-items:center;background:#0b1120;color:#e2e8f0;font:14px system-ui">
                <div style="text-align:center;padding:28px;border-radius:16px;border:1px solid rgba(56,189,248,.25);background:rgba(15,23,42,.85)">
                <h3 style="margin:0 0 8px;color:#38bdf8">Cosmic 模型微调工坊尚未启动</h3>
                <p style="margin:0;color:#94a3b8">请点击上方「启动微调工坊」按钮后自动加载界面。</p>
                </div></body></html>""",
                status_code=200,
                headers={"Cache-Control": "no-store"},
            )

        port = int(ft_st.get("port") or 7860)
        up_base = f"http://127.0.0.1:{port}"
        ext_scheme = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip() or request.url.scheme or "http"
        ext_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip() or (request.headers.get("host") or "").strip()
        if prefix:
            dash_url = str(tunnel.status().get("dashboard_url") or "")
            if dash_url.startswith(("http://", "https://")):
                parsed = urllib.parse.urlparse(dash_url)
                if parsed.scheme and parsed.netloc:
                    ext_scheme = parsed.scheme
                    ext_host = parsed.netloc
            elif not ext_host:
                acc_site = (store.config.cosmic_account or {}).get("site")
                fallback_origin = store.config.relay_origins(acc_site)[0]
                ext_host = urllib.parse.urlparse(fallback_origin).netloc or "cosmicagi.online"
        elif not ext_host:
            ext_host = f"127.0.0.1:{store.config.gateway_port}"
        external_root = f"{ext_scheme}://{ext_host}{mount_prefix}"

        qs = request.url.query
        clean_sub = subpath.lstrip("/")
        target_url = f"{up_base}/{clean_sub}" + (f"?{qs}" if qs else "")
        strip_req_hdrs = {
            "host",
            "content-length",
            "accept-encoding",
            "connection",
            "cookie",
            "x-cosmic-tunnel-prefix",
            "x-forwarded-proto",
            "x-forwarded-host",
            "x-forwarded-for",
            "x-real-ip",
            "forwarded",
        }
        fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in strip_req_hdrs}
        fwd_headers["accept-encoding"] = "identity"
        if any(k.lower() == "origin" for k in fwd_headers):
            fwd_headers = {k: (up_base if k.lower() == "origin" else v) for k, v in fwd_headers.items()}
        if any(k.lower() == "referer" for k in fwd_headers):
            fwd_headers = {k: (f"{up_base}/{clean_sub}" if k.lower() == "referer" else v) for k, v in fwd_headers.items()}
        body = await request.body()

        drop_hdrs = {
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
            "x-frame-options",
            "content-security-policy",
        }
        client = _get_local_http()
        try:
            req_out = client.build_request(request.method, target_url, headers=fwd_headers, content=body)
            resp = await client.send(req_out, stream=True)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Cosmic 模型微调工坊代理连接失败: {e}")

        ct = (resp.headers.get("content-type") or "").lower()
        out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in drop_hdrs}
        for k in list(out_headers):
            if k.lower() == "location":
                loc = re.sub(rf"^https?://(?:127\.0\.0\.1|localhost):{port}", "", out_headers[k])
                if loc.startswith("/") and not loc.startswith(mount_prefix):
                    out_headers[k] = mount_prefix + loc

        if "text/event-stream" in ct:
            async def _stream_gen():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                finally:
                    await resp.aclose()

            return StreamingResponse(_stream_gen(), status_code=resp.status_code, headers=out_headers, media_type="text/event-stream")

        try:
            raw = await resp.aread()
        finally:
            await resp.aclose()

        if clean_sub == "manifest.json" and resp.status_code == 404:
            return JSONResponse(
                {"name": "Cosmic 模型微调工坊", "short_name": "Cosmic 微调工坊", "display": "standalone"},
                status_code=200,
                headers={"Cache-Control": "no-store"},
            )

        if "text/html" in ct:
            text = raw.decode("utf-8", errors="replace")
            text = re.sub(rf"https?://(?:127\.0\.0\.1|localhost):{port}", external_root, text)
            mount_tail = re.escape(mount_prefix.lstrip("/"))
            for attr in ("src=", "href="):
                for quote in ('"', "'"):
                    target = f"{attr}{quote}{mount_prefix}/"
                    text = re.sub(
                        rf"{attr}{quote}/(?!{mount_tail}/)",
                        lambda _m, t=target: t,
                        text,
                    )
            if "<head>" in text and "<base " not in text:
                text = text.replace("<head>", f'<head>\n    <base href="{mount_prefix}/" />', 1)
            text = text.replace('"root":""', f'"root":"{external_root}"').replace('"root": ""', f'"root": "{external_root}"')
            return HTMLResponse(text, status_code=resp.status_code, headers=out_headers)

        if "application/json" in ct and (clean_sub == "config" or clean_sub.endswith("/config")):
            try:
                cfg_obj = _json.loads(raw.decode("utf-8", errors="replace"))
                if isinstance(cfg_obj, dict):
                    cfg_obj["root"] = external_root
                    if cfg_obj.get("root_url"):
                        cfg_obj["root_url"] = external_root
                    return JSONResponse(cfg_obj, status_code=resp.status_code, headers=out_headers)
            except Exception:
                pass

        return Response(content=raw, status_code=resp.status_code, headers=out_headers, media_type=ct.split(";")[0] or None)

    @app.api_route("/finetune-ui", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
    async def finetune_ui_root(request: Request):
        return await _proxy_finetune_ui(request, "")

    @app.api_route("/finetune-ui/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
    async def finetune_ui_subpath(subpath: str, request: Request):
        return await _proxy_finetune_ui(request, subpath)

    # Background auto-restore of the last loaded model on boot (when enabled in desktop preferences)
    def _maybe_auto_restore_last_model() -> None:
        if os.environ.get("COSMICVLLM_SKIP_AUTO_RESTORE") == "1":
            return
        if data_dir is not None and os.environ.get("COSMICVLLM_ALLOW_AUTO_RESTORE") != "1":
            return
        cfg = store.config
        last = cfg.last_loaded_model or {}
        if not (cfg.auto_restore_last_model and last.get("was_loaded") and _is_account_logged_in()):
            return
        model_id = str(last.get("model_id") or "")
        model_path = str(last.get("path") or "")
        if not model_id or (model_path and not os.path.exists(model_path)):
            return

        def _restore_worker() -> None:
            import logging
            from .parallel import restore_gpu_ids

            time.sleep(3.0)
            try:
                if supervisor.status().get("status") in ("loading", "ready"):
                    return
                snapshot = _hw(force=True)
                try:
                    gpu_ids = restore_gpu_ids(snapshot, last)
                    hw = _selected_hw(snapshot, gpu_ids)
                except (ValueError, HTTPException) as exc:
                    reason = exc.detail if isinstance(exc, HTTPException) else str(exc)
                    logging.getLogger(__name__).warning("已跳过模型自动恢复。%s 请重新选择显卡并加载模型。", reason)
                    return
                items, _ = _scan_models(hw)
                target = _match_library_model(items, model_id)
                if not target:
                    return
                target = dict(target)
                gpus = hw.get("gpus") or []
                ram = hw.get("ram") or {}
                target["host_cards"] = launch_cards(hw)
                target["explicit_gpu_ids"] = bool(gpu_ids)
                target["host_vram_gib"] = hw.get("total_vram_gib") or 0.0
                target["host_free_vram_gib"] = round(sum(float(g.get("vram_free_mib") or 0.0) for g in gpus) / 1024.0, 2)
                target["host_free_ram_gib"] = float(ram.get("available_gib") or 0.0)
                target["host_total_ram_gib"] = float(ram.get("total_gib") or 0.0)
                target["host_gpu_name"] = str(gpus[0].get("name") or "") if gpus else ""
                target["host_has_volta_gpu"] = bool(hw.get("has_volta_gpu"))
                target["host_cpu_threads"] = int(hw.get("cpu_threads") or os.cpu_count() or 8)
                supervisor.load(
                    model=target,
                    mode=str(last.get("mode") or "balanced"),
                    engine_override=(str(last.get("engine") or "") or None),
                    context_length=last.get("context_length"),
                    kv_cache=str(last.get("kv_cache") or "auto"),
                    speculative=last.get("speculative"),
                    gpu_ids=gpu_ids,
                    engine_config=last.get("engine_config") if isinstance(last.get("engine_config"), dict) else None,
                )
            except Exception:
                pass

        threading.Thread(target=_restore_worker, name="cosmic-auto-restore", daemon=True).start()

    _maybe_auto_restore_last_model()

    return app
