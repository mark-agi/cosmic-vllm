from __future__ import annotations

import base64
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Callable

from .config import default_data_dir

# ---------------------------------------------------------------------------
# Zero-leak log scrubbing (100% white-labeled Cosmic Media Studio branding)
# ---------------------------------------------------------------------------

_SCRUB_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\bmlx[-_ ]?(?:audio|whisper|video|lm)\b"), "Cosmic-Apple-Media"),
    (re.compile(r"(?i)\bfaster[-_ ]?whisper\b"), "Cosmic-ASR-Core"),
    (re.compile(r"(?i)\bkokoro[-_ ]?onnx\b"), "Cosmic-Speech-Lite"),
    (re.compile(r"(?i)\bcosyvoice\b"), "Cosmic-Voice-Clone"),
    (re.compile(r"(?i)\bf5[-_ ]?tts\b"), "Cosmic-Voice-Clone"),
    (re.compile(r"(?i)\bmusetalk\b"), "Cosmic-Avatar-Realtime"),
    (re.compile(r"(?i)\bechomimic(?:\s*v?2)?\b"), "Cosmic-Avatar-Portrait"),
    (re.compile(r"(?i)\blatentsync\b"), "Cosmic-Avatar-HD"),
    (re.compile(r"(?i)\bdiffusers\b"), "Cosmic-Video-Pipeline"),
    (re.compile(r"(?i)\bcomfyui\b"), "Cosmic-Media-Runtime"),
    (re.compile(r"(?i)\bllama[-_ ]?factory\b"), "Cosmic-Finetune"),
    (re.compile(r"(?i)\brapid[-_ ]?mlx\b"), "Cosmic-Apple-Engine"),
]


def scrub_media_log(text: str) -> str:
    s = str(text or "")
    for pat, repl in _SCRUB_PATTERNS:
        s = pat.sub(repl, s)
    return s


# ---------------------------------------------------------------------------
# Curated Multimodal Engine & Model Catalog (100% White-Labeled UI Metadata)
# ---------------------------------------------------------------------------

MULTIMODAL_ENGINES: list[dict[str, Any]] = [
    {
        "id": "speech",
        "name": "Cosmic 语音合成与识别引擎",
        "subtitle": "TTS 自然配音 · 3秒零样本声音克隆 · ASR 高精度语音转文字",
        "capabilities": ["tts", "voice_clone", "asr"],
        "api_endpoints": ["/v1/audio/speech", "/v1/audio/transcriptions", "/v1/audio/voices"],
        "min_vram_gib": 2,
        "min_mac_ram_gib": 8,
        "venv_name": "cosmic-media-speech",
        "supports_macos": True,
        "supports_windows": True,
        "supports_linux": True,
    },
    {
        "id": "video",
        "name": "Cosmic 视频生成引擎",
        "subtitle": "文生视频 (T2V) · 图生视频 (I2V) · 异步任务队列与标准 MP4 API",
        "capabilities": ["t2v", "i2v"],
        "api_endpoints": ["/v1/videos", "/v1/videos/{task_id}", "/v1/videos/{task_id}/content"],
        "min_vram_gib": 8,
        "min_mac_ram_gib": 16,
        "venv_name": "cosmic-media-video",
        "supports_macos": True,
        "supports_windows": True,
        "supports_linux": True,
    },
    {
        "id": "digital_human",
        "name": "Cosmic 口播数字人引擎",
        "subtitle": "人像照/循环底片 + 文本或语音 → 唇形同步口播视频与自动字幕",
        "capabilities": ["digital_human", "lip_sync", "text_to_avatar"],
        "api_endpoints": [
            "/v1/digital-human/generations",
            "/v1/digital-human/{task_id}",
            "/v1/digital-human/{task_id}/content",
            "/v1/digital-human/avatars",
        ],
        "min_vram_gib": 6,
        "min_mac_ram_gib": 16,
        "venv_name": "cosmic-media-avatar",
        "supports_macos": True,
        "supports_windows": True,
        "supports_linux": True,
    },
]

MULTIMODAL_MODELS: list[dict[str, Any]] = [
    # --- Speech (TTS / Voice Clone / ASR) ---
    {
        "id": "cosmic-speech-qwen3-tts",
        "engine_id": "speech",
        "capability": "tts",
        "name": "Qwen3-TTS 1.7B（多语种配音与 3 秒克隆）",
        "vendor": "qwen",
        "size_gib": 1.8,
        "min_vram_gib": 4,
        "min_mac_ram_gib": 8,
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "mlx_repo": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit",
        "ms_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "license": "Apache-2.0",
        "tags": ["中英日韩", "3秒声音克隆", "情绪控制"],
        "summary": "通义最新多语种语音合成模型，3 秒参考音频即可零样本克隆音色，支持自然语言情绪指令。",
        "default_voices": ["zh-female-warm", "zh-male-pro", "en-female-clear", "en-male-deep"],
    },
    {
        "id": "cosmic-speech-kokoro",
        "engine_id": "speech",
        "capability": "tts",
        "name": "Cosmic Speech Lite 82M（超轻极速播报）",
        "vendor": "cosmic",
        "size_gib": 0.35,
        "min_vram_gib": 1,
        "min_mac_ram_gib": 8,
        "hf_repo": "hexgrad/Kokoro-82M",
        "mlx_repo": "mlx-community/Kokoro-82M-bf16",
        "ms_repo": "AI-ModelScope/Kokoro-82M",
        "license": "Apache-2.0",
        "tags": ["82M极速", "低显存/CPU可用", "毫秒响应"],
        "summary": "仅 82M 参数却拥有接近真人广播级的自然度，Mac 16G 与普通笔记本均可毫秒级批量出声。",
        "default_voices": ["zf_xiaobei", "zf_xiaoni", "zm_yunxi", "af_heart", "am_michael"],
    },
    {
        "id": "cosmic-speech-cosyvoice2",
        "engine_id": "speech",
        "capability": "tts",
        "name": "CosyVoice 2.0（跨语种与方言声音克隆）",
        "vendor": "qwen",
        "size_gib": 2.4,
        "min_vram_gib": 4,
        "min_mac_ram_gib": 16,
        "hf_repo": "FunAudioLLM/CosyVoice2-0.5B",
        "mlx_repo": "FunAudioLLM/CosyVoice2-0.5B",
        "ms_repo": "iic/CosyVoice2-0.5B",
        "license": "Apache-2.0",
        "tags": ["粤语/方言", "跨语种克隆", "口播首选"],
        "summary": "中文口播与带货配音口碑之王，保留真人停顿、气口与方言韵律，适合搭配数字人口播。",
        "default_voices": ["zh-anchor-cn", "zh-cantonese", "zh-storyteller"],
    },
    {
        "id": "cosmic-asr-whisper-turbo",
        "engine_id": "speech",
        "capability": "asr",
        "name": "Whisper Large-v3-Turbo（极速语音识别与字幕）",
        "vendor": "cosmic",
        "size_gib": 1.6,
        "min_vram_gib": 3,
        "min_mac_ram_gib": 8,
        "hf_repo": "openai/whisper-large-v3-turbo",
        "mlx_repo": "mlx-community/whisper-large-v3-turbo",
        "ms_repo": "AI-ModelScope/whisper-large-v3-turbo",
        "license": "MIT",
        "tags": ["100+语种", "自动SRT字幕", "4×实时转写"],
        "summary": "高精度多语种 ASR 模型，支持一键输出纯文本、JSON 时间轴及标准 SRT 字幕文件。",
        "default_voices": [],
    },
    # --- Video Generation (T2V / I2V) ---
    {
        "id": "cosmic-video-wan21-1.3b",
        "engine_id": "video",
        "capability": "video",
        "name": "Wan2.1-T2V-1.3B（轻量消费级文生视频）",
        "vendor": "qwen",
        "size_gib": 5.2,
        "min_vram_gib": 8,
        "min_mac_ram_gib": 16,
        "hf_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "mlx_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "ms_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "license": "Apache-2.0",
        "tags": ["8G显存稳跑", "16G Mac可用", "480p文生视频"],
        "summary": "通义万相轻量级开源视频模型，8GB 显卡或 16GB 苹果芯片即可本地生成 480p 流畅动态画面。",
        "modes": ["t2v"],
        "default_size": "832x480",
    },
    {
        "id": "cosmic-video-wan22-5b",
        "engine_id": "video",
        "capability": "video",
        "name": "Wan2.2-TI2V-5B（文生 + 图生视频一体主力）",
        "vendor": "qwen",
        "size_gib": 11.5,
        "min_vram_gib": 16,
        "min_mac_ram_gib": 24,
        "hf_repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "mlx_repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "ms_repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "license": "Apache-2.0",
        "tags": ["T2V+I2V双模", "720p高清", "RTX 5080/4090甜点"],
        "summary": "新一代 5B 混合架构视频模型，单套权重同时支持文生视频与首帧图生视频，16G–24G 显存黄金主力。",
        "modes": ["t2v", "i2v"],
        "default_size": "1280x704",
    },
    {
        "id": "cosmic-video-wan22-14b",
        "engine_id": "video",
        "capability": "video",
        "name": "Wan2.2-T2V-A14B MoE（电影级旗舰视频）",
        "vendor": "qwen",
        "size_gib": 28.0,
        "min_vram_gib": 24,
        "min_mac_ram_gib": 48,
        "hf_repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "mlx_repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "ms_repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "license": "Apache-2.0",
        "tags": ["MoE电影质感", "物理运镜天花板", "大显存/多卡推荐"],
        "summary": "开源视频生成画质与物理一致性天花板，开启显存自动分层后 24GB 显存/48GB Mac 可本地跑通。",
        "modes": ["t2v", "i2v"],
        "default_size": "1280x720",
    },
    {
        "id": "cosmic-video-ltx",
        "engine_id": "video",
        "capability": "video",
        "name": "LTX-Video-0.9.7（极速分镜与图生视频）",
        "vendor": "cosmic",
        "size_gib": 6.4,
        "min_vram_gib": 10,
        "min_mac_ram_gib": 16,
        "hf_repo": "Lightricks/LTX-Video-0.9.7-distilled",
        "mlx_repo": "Lightricks/LTX-Video-0.9.7-distilled",
        "ms_repo": "AI-ModelScope/LTX-Video",
        "license": "Open-Community",
        "tags": ["8步蒸馏极速", "T2V+I2V", "批量出片"],
        "summary": "蒸馏版实时级视频生成模型，仅需 8–12 步即可出片，适合短视频分镜快速验证与 API 高并发调用。",
        "modes": ["t2v", "i2v"],
        "default_size": "768x512",
    },
    # --- Koubo Digital Human (Talking-Head Lip Sync & Studio) ---
    {
        "id": "cosmic-avatar-studio",
        "engine_id": "digital_human",
        "capability": "digital_human",
        "name": "Cosmic 极速图文口播引擎（全平台免重显卡）",
        "vendor": "cosmic",
        "size_gib": 0.05,
        "min_vram_gib": 0,
        "min_mac_ram_gib": 8,
        "hf_repo": "",
        "mlx_repo": "",
        "ms_repo": "",
        "license": "Cosmic-Builtin",
        "tags": ["开箱即用", "16G Mac 实时出片", "自动配音+字幕+声浪"],
        "summary": "内置零等待口播视频流水线：上传人像照或底片视频 + 台词/录音，自动合成动态镜头推拉、呼吸动效、音频频谱与字幕成片。",
        "builtin": True,
    },
    {
        "id": "cosmic-avatar-musetalk",
        "engine_id": "digital_human",
        "capability": "digital_human",
        "name": "Cosmic 实时唇形口播 v1.5（30 FPS 直播/口播）",
        "vendor": "cosmic",
        "size_gib": 3.8,
        "min_vram_gib": 6,
        "min_mac_ram_gib": 16,
        "hf_repo": "TMElyralab/MuseTalk",
        "mlx_repo": "TMElyralab/MuseTalk",
        "ms_repo": "TMElyralab/MuseTalk",
        "license": "MIT",
        "tags": ["30FPS实时", "精准对口型", "MIT商用友好"],
        "summary": "基于隐空间面部重绘的实时数字人口播引擎，输入人物底片视频或照片 + 语音，30+ FPS 极速生成自然对口型视频。",
    },
    {
        "id": "cosmic-avatar-echomimic",
        "engine_id": "digital_human",
        "capability": "digital_human",
        "name": "Cosmic 单图全驱动主播 v2（照片生全身口播）",
        "vendor": "cosmic",
        "size_gib": 7.6,
        "min_vram_gib": 12,
        "min_mac_ram_gib": 24,
        "hf_repo": "BadToBest/EchoMimicV2",
        "mlx_repo": "BadToBest/EchoMimicV2",
        "ms_repo": "BadToBest/EchoMimicV2",
        "license": "Apache-2.0",
        "tags": ["单张照片驱动", "自然眨眼+手势", "半身口播"],
        "summary": "仅需 1 张静态正面照片即可驱动眨眼、头部微动、上半身手势与精准口型，零素材门槛打造个人口播 IP。",
    },
    {
        "id": "cosmic-avatar-latentsync",
        "engine_id": "digital_human",
        "capability": "digital_human",
        "name": "Cosmic 超清影视口播 v1.6（512px 电影级对口型）",
        "vendor": "cosmic",
        "size_gib": 6.2,
        "min_vram_gib": 16,
        "min_mac_ram_gib": 32,
        "hf_repo": "ByteDance/LatentSync-1.6",
        "mlx_repo": "ByteDance/LatentSync-1.6",
        "ms_repo": "ByteDance/LatentSync-1.6",
        "license": "Apache-2.0",
        "tags": ["512px高清嘴部", "长视频不漂移", "精修成片"],
        "summary": "高清 512×512 隐空间扩散唇形同步引擎，牙齿与口腔细节逼真、长口播无身份漂移，适合精品口播与多语种出海配音。",
    },
]

BUILTIN_VOICES: list[dict[str, Any]] = [
    {"id": "zh-female-warm", "name": "知性女声 · 暖阳", "lang": "zh", "gender": "female", "kind": "builtin", "macos_voice": "Tingting"},
    {"id": "zh-male-pro", "name": "专业男主播 · 沉稳", "lang": "zh", "gender": "male", "kind": "builtin", "macos_voice": "Sinji"},
    {"id": "zh-cantonese", "name": "粤语主播 · 广府", "lang": "yue", "gender": "female", "kind": "builtin", "macos_voice": "Sinji"},
    {"id": "en-female-clear", "name": "English Clear · Nova", "lang": "en", "gender": "female", "kind": "builtin", "macos_voice": "Samantha"},
    {"id": "en-male-deep", "name": "English Deep · Atlas", "lang": "en", "gender": "male", "kind": "builtin", "macos_voice": "Daniel"},
]


def _model_meta(model_id: str) -> dict[str, Any] | None:
    mid = (model_id or "").strip().lower()
    for m in MULTIMODAL_MODELS:
        if m["id"].lower() == mid or m["name"].lower() == mid:
            return m
    return None


def _is_apple_silicon() -> bool:
    return platform.system().lower() == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _find_uv_bin() -> str | None:
    for cand in (
        shutil.which("uv"),
        str(Path.home() / ".local" / "bin" / "uv"),
        "/opt/homebrew/bin/uv",
        "/usr/local/bin/uv",
    ):
        if cand and os.path.isfile(cand):
            return cand
    return None


def _venv_python(venv_dir: Path) -> Path:
    if platform.system().lower() == "windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python3"


def _find_ffmpeg(extra_venvs: list[Path] | None = None) -> str | None:
    for cand in (
        shutil.which("ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if cand and os.path.isfile(cand):
            return cand
    for vdir in (extra_venvs or []):
        py = _venv_python(vdir)
        if py.is_file():
            try:
                r = subprocess.run(
                    [str(py), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                out = (r.stdout or "").strip()
                if r.returncode == 0 and out and os.path.isfile(out):
                    return out
            except Exception:
                pass
    try:
        import imageio_ffmpeg  # type: ignore

        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    return None


def _safe_filename(name: str, fallback: str = "item") -> str:
    clean = re.sub(r"[^A-Za-z0-9._\u4e00-\u9fff-]+", "_", (name or "").strip()).strip("_.")
    return clean[:64] or fallback


def _write_clean_tone_wav(out_path: Path, duration_s: float = 2.0, freq_hz: float = 220.0) -> None:
    """Emergency pure-Python WAV generator when OS speech synthesizer is unavailable (e.g. headless Linux CI)."""
    sr = 24000
    n_samples = max(sr // 2, int(sr * max(0.5, min(15.0, duration_s))))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sr
            env = min(1.0, t * 12.0) * min(1.0, (n_samples - i) / (sr * 0.08))
            val = int(4200 * env * (0.65 * math.sin(2 * math.pi * freq_hz * t) + 0.35 * math.sin(2 * math.pi * (freq_hz * 1.5) * t)))
            frames += struct.pack("<h", max(-32767, min(32767, val)))
        wf.writeframes(bytes(frames))


def _wav_duration_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 24000
            return round(frames / float(rate), 2)
    except Exception:
        return 0.0


def _decode_b64_to_file(b64_data: str, dest_dir: Path, default_ext: str = ".bin") -> Path:
    raw = (b64_data or "").strip()
    ext = default_ext
    if raw.startswith("data:") and "," in raw:
        header, raw = raw.split(",", 1)
        if "png" in header:
            ext = ".png"
        elif "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
        elif "mp4" in header:
            ext = ".mp4"
        elif "wav" in header:
            ext = ".wav"
        elif "mpeg" in header or "mp3" in header:
            ext = ".mp3"
    data = base64.b64decode(raw)
    out = dest_dir / f"in_{uuid.uuid4().hex[:10]}{ext}"
    out.write_bytes(data)
    return out


def _escape_ffmpeg_text(text: str) -> str:
    return (
        (text or "")
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace("\n", " ")
        .strip()
    )


def _find_cjk_font() -> str | None:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _build_srt_from_text(text: str, total_seconds: float) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    parts = [p.strip() for p in re.split(r"[。！？!?；;\n]+", clean) if p.strip()]
    if not parts:
        parts = [clean]
    # Split overly long sentences cleanly (~18 CJK chars per line)
    chunks: list[str] = []
    for p in parts:
        while len(p) > 20:
            chunks.append(p[:18])
            p = p[18:]
        if p:
            chunks.append(p)
    dur = max(1.0, float(total_seconds or 3.0))
    total_chars = max(1, sum(len(c) for c in chunks))
    lines: list[str] = []
    cursor = 0.0

    def fmt_ts(sec: float) -> str:
        ms = int(round(max(0.0, sec) * 1000))
        h = ms // 3600000
        ms %= 3600000
        m = ms // 60000
        ms %= 60000
        s = ms // 1000
        ms %= 1000
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    for idx, ch in enumerate(chunks, start=1):
        span = max(0.4, dur * (len(ch) / total_chars))
        end = min(dur, cursor + span)
        lines.append(f"{idx}\n{fmt_ts(cursor)} --> {fmt_ts(end)}\n{ch}\n")
        cursor = end
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MediaStudioManager
# ---------------------------------------------------------------------------


class MediaStudioManager:
    """Unified local multimodal engine manager for Cosmic vLLM (Speech · Video · Digital Human)."""

    def __init__(
        self,
        data_dir: Path | None = None,
        on_eject_llm: Callable[[], Any] | None = None,
        on_models_change: Callable[[], Any] | None = None,
    ) -> None:
        self.base_dir = data_dir or default_data_dir()
        self._on_eject_llm = on_eject_llm
        self._on_models_change = on_models_change

        self.root_dir = self.base_dir / "media-studio"
        self.runtimes_dir = self.base_dir / "runtimes"
        self.models_dir = self.root_dir / "models"
        self.voices_dir = self.root_dir / "voices"
        self.avatars_dir = self.root_dir / "avatars"
        self.outputs_dir = self.root_dir / "outputs"
        self.state_file = self.root_dir / "state.json"

        for d in (self.root_dir, self.runtimes_dir, self.models_dir, self.voices_dir, self.avatars_dir, self.outputs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._install_states: dict[str, dict[str, Any]] = {}
        self._download_states: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        self._task_procs: dict[str, subprocess.Popen] = {}
        self._voices: list[dict[str, Any]] = []
        self._avatars: list[dict[str, Any]] = []
        self._load_state()

    # ---------------- Persistence ----------------

    def _load_state(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(raw.get("voices"), list):
                self._voices = [v for v in raw["voices"] if isinstance(v, dict) and os.path.isfile(v.get("path", ""))]
            if isinstance(raw.get("avatars"), list):
                self._avatars = [a for a in raw["avatars"] if isinstance(a, dict) and os.path.isfile(a.get("path", ""))]
            if isinstance(raw.get("tasks"), list):
                for t in raw["tasks"][:80]:
                    if isinstance(t, dict) and t.get("id"):
                        if t.get("status") in ("queued", "in_progress"):
                            t["status"] = "failed"
                            t["error"] = "任务因服务重启中断，请重新发起。"
                        self._tasks[t["id"]] = t
        except Exception:
            pass

    def _save_state(self) -> None:
        with self._lock:
            tasks_list = sorted(self._tasks.values(), key=lambda x: float(x.get("created_at") or 0), reverse=True)[:80]
            payload = {
                "voices": list(self._voices),
                "avatars": list(self._avatars),
                "tasks": tasks_list,
            }
        try:
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.state_file)
        except Exception:
            pass

    # ---------------- Engine & Model Inspection ----------------

    def _engine_venv(self, engine_id: str) -> Path:
        for e in MULTIMODAL_ENGINES:
            if e["id"] == engine_id:
                return self.runtimes_dir / e["venv_name"]
        return self.runtimes_dir / f"cosmic-media-{engine_id}"

    def _all_venvs(self) -> list[Path]:
        return [self._engine_venv(e["id"]) for e in MULTIMODAL_ENGINES] + [self.runtimes_dir / "cosmic-mlx-venv"]

    def _is_engine_installed(self, engine_id: str) -> bool:
        venv = self._engine_venv(engine_id)
        py = _venv_python(venv)
        if not py.is_file():
            return False
        site_roots = list((venv / "lib").glob("python*/site-packages")) + [venv / "Lib" / "site-packages"]
        existing = set()
        for sr in site_roots:
            if sr.is_dir():
                for child in sr.iterdir():
                    existing.add(child.name.lower())
        if engine_id == "speech":
            return bool({"mlx_audio", "mlx_whisper", "kokoro_onnx", "faster_whisper", "qwen_tts", "edge_tts", "imageio_ffmpeg"} & existing)
        if engine_id == "video":
            return bool({"diffusers", "mlx_video"} & existing)
        if engine_id == "digital_human":
            return bool({"imageio_ffmpeg", "cv2", "torch", "diffusers"} & existing) or (venv / "musetalk").is_dir()
        return False

    def _model_dir(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def _is_model_downloaded(self, model: dict[str, Any]) -> bool:
        if model.get("builtin"):
            return True
        mdir = self._model_dir(model["id"])
        if not mdir.is_dir():
            return False
        for p in mdir.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".safetensors", ".bin", ".onnx", ".pt", ".pth", ".gguf", ".npz"):
                return True
        return (mdir / ".cosmic_ready").is_file()

    def _ffmpeg_path(self) -> str | None:
        return _find_ffmpeg(self._all_venvs())

    def get_ready_model_entries(self) -> list[dict[str, Any]]:
        """Return OpenAI /v1/models compatible objects for all ready multimodal models."""
        now = int(time.time())
        entries: list[dict[str, Any]] = []
        speech_ready = self._is_engine_installed("speech") or platform.system().lower() == "darwin"
        ffmpeg_ok = bool(self._ffmpeg_path())

        for m in MULTIMODAL_MODELS:
            eng_id = m["engine_id"]
            eng_ok = self._is_engine_installed(eng_id)
            downloaded = self._is_model_downloaded(m)
            ready = False
            if m.get("builtin"):
                ready = ffmpeg_ok or eng_ok
            elif eng_id == "speech" and (downloaded or (m["id"] == "cosmic-speech-kokoro" and speech_ready)):
                ready = True
            elif eng_ok and downloaded:
                ready = True
            if ready:
                entries.append({
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": f"cosmicvllm:media:{eng_id}",
                    "capability": m["capability"],
                    "engine_id": eng_id,
                    "display_name": m["name"],
                })
        return entries

    def status(self, edition: str = "windows", hw: dict[str, Any] | None = None) -> dict[str, Any]:
        hw = hw or {}
        is_mac = edition == "macos" or bool(hw.get("is_apple_silicon"))
        total_vram = float(hw.get("total_vram_gib") or 0.0)
        total_ram = float((hw.get("ram") or {}).get("total_gib") or 16.0)
        avail_mem = total_ram if is_mac else max(total_vram, 0.0)
        ffmpeg_bin = self._ffmpeg_path()

        with self._lock:
            engines_out: list[dict[str, Any]] = []
            for e in MULTIMODAL_ENGINES:
                eid = e["id"]
                inst_st = dict(self._install_states.get(eid) or {})
                installed = self._is_engine_installed(eid)
                engines_out.append({
                    **e,
                    "installed": installed,
                    "installing": bool(inst_st.get("installing")),
                    "progress": int(inst_st.get("progress") or (100 if installed else 0)),
                    "message": str(inst_st.get("message") or ("已安装就绪" if installed else "未初始化运行环境")),
                    "error": str(inst_st.get("error") or ""),
                    "logs": list(inst_st.get("logs") or [])[-30:],
                    "venv_dir": str(self._engine_venv(eid)),
                })

            models_out: list[dict[str, Any]] = []
            for m in MULTIMODAL_MODELS:
                mid = m["id"]
                dl = dict(self._download_states.get(mid) or {})
                downloaded = self._is_model_downloaded(m)
                req_mem = float(m["min_mac_ram_gib"] if is_mac else m["min_vram_gib"])
                if req_mem <= 0 or avail_mem >= req_mem:
                    fit = "ready"
                    fit_note = "本机硬件稳跑"
                elif avail_mem >= req_mem * 0.7:
                    fit = "tight"
                    fit_note = f"内存偏紧（推荐 {int(req_mem)}G+）"
                else:
                    fit = "heavy"
                    fit_note = f"需要 {int(req_mem)}G+ {'统一内存' if is_mac else '显存'}"
                models_out.append({
                    **m,
                    "downloaded": downloaded,
                    "downloading": bool(dl.get("downloading")),
                    "download_progress": int(dl.get("progress") or (100 if downloaded else 0)),
                    "download_error": str(dl.get("error") or ""),
                    "local_path": str(self._model_dir(mid)) if downloaded and not m.get("builtin") else "",
                    "fit": fit,
                    "fit_note": fit_note,
                })

            tasks_out = sorted(self._tasks.values(), key=lambda x: float(x.get("created_at") or 0), reverse=True)[:40]
            voices_out = BUILTIN_VOICES + list(self._voices)
            avatars_out = list(self._avatars)

        return {
            "edition": edition,
            "is_apple_silicon": is_mac,
            "ffmpeg_ready": bool(ffmpeg_bin),
            "ffmpeg_path": ffmpeg_bin or "",
            "engines": engines_out,
            "models": models_out,
            "voices": voices_out,
            "avatars": avatars_out,
            "tasks": tasks_out,
        }

    # ---------------- 1-Click Isolated Engine Install ----------------

    def install_engine(self, engine_id: str, edition: str = "windows") -> dict[str, Any]:
        if engine_id not in ("speech", "video", "digital_human"):
            raise ValueError(f"Unknown multimodal engine: {engine_id}")
        with self._lock:
            cur = self._install_states.get(engine_id) or {}
            if cur.get("installing"):
                return {"ok": True, "already_running": True, "engine_id": engine_id}
            self._install_states[engine_id] = {
                "installing": True,
                "progress": 5,
                "message": "正在初始化 Cosmic 独立运行环境…",
                "error": "",
                "logs": [f"[{time.strftime('%H:%M:%S')}] 开始初始化 {engine_id} 隔离虚拟环境"],
            }

        th = threading.Thread(target=self._install_engine_worker, args=(engine_id, edition), daemon=True, name=f"media-install-{engine_id}")
        th.start()
        return {"ok": True, "already_running": False, "engine_id": engine_id}

    def _log_install(self, engine_id: str, msg: str, progress: int | None = None, message: str | None = None) -> None:
        clean = scrub_media_log(msg).strip()[:240]
        with self._lock:
            st = self._install_states.setdefault(engine_id, {"installing": True, "progress": 5, "message": "", "error": "", "logs": []})
            if clean:
                st["logs"] = (st.get("logs") or [])[-80:] + [f"[{time.strftime('%H:%M:%S')}] {clean}"]
            if progress is not None:
                st["progress"] = progress
            if message is not None:
                st["message"] = message

    def _install_engine_worker(self, engine_id: str, edition: str) -> None:
        venv = self._engine_venv(engine_id)
        is_mac = edition == "macos" or _is_apple_silicon()
        uv = _find_uv_bin()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["DO_NOT_TRACK"] = "1"
        env.setdefault("PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple")
        env.setdefault("UV_DEFAULT_INDEX", "https://pypi.tuna.tsinghua.edu.cn/simple")

        try:
            self._log_install(engine_id, "创建独立 Python 虚拟环境…", progress=12, message="创建虚拟环境")
            if not _venv_python(venv).is_file():
                if uv:
                    r = subprocess.run([uv, "venv", "--python", "3.11", str(venv)], env=env, capture_output=True, text=True)
                    if r.returncode != 0:
                        r = subprocess.run([uv, "venv", str(venv)], env=env, capture_output=True, text=True)
                    if r.returncode != 0:
                        raise RuntimeError(r.stderr[-300:] or "创建虚拟环境失败")
                else:
                    r = subprocess.run([sys.executable, "-m", "venv", str(venv)], env=env, capture_output=True, text=True)
                    if r.returncode != 0:
                        raise RuntimeError(r.stderr[-300:] or "创建虚拟环境失败")

            py = str(_venv_python(venv))
            if engine_id == "speech":
                if is_mac:
                    pkgs = ["imageio-ffmpeg", "soundfile", "numpy", "huggingface_hub", "mlx-audio", "mlx-whisper"]
                else:
                    pkgs = ["imageio-ffmpeg", "soundfile", "numpy", "huggingface_hub", "kokoro-onnx", "faster-whisper"]
            elif engine_id == "video":
                if is_mac:
                    pkgs = ["imageio-ffmpeg", "imageio", "pillow", "numpy", "huggingface_hub", "torch", "diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "ftfy"]
                else:
                    pkgs = ["imageio-ffmpeg", "imageio", "pillow", "numpy", "huggingface_hub", "torch", "diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "ftfy"]
            else:  # digital_human
                pkgs = ["imageio-ffmpeg", "imageio", "pillow", "numpy", "huggingface_hub", "opencv-python-headless", "soundfile"]
                if not is_mac:
                    pkgs += ["torch", "diffusers>=0.31.0", "transformers", "accelerate"]

            total = len(pkgs)
            for idx, pkg in enumerate(pkgs, start=1):
                pct = 18 + int((idx / max(1, total)) * 75)
                self._log_install(engine_id, f"安装组件 ({idx}/{total})…", progress=pct, message=f"安装组件 {idx}/{total}")
                cmd = ([uv, "pip", "install", "--python", py, pkg] if uv else [py, "-m", "pip", "install", "-U", pkg])
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
                if r.returncode != 0:
                    # Fallback to official PyPI if mirror misses a wheel
                    fallback_env = dict(env)
                    fallback_env.pop("PIP_INDEX_URL", None)
                    fallback_env.pop("UV_DEFAULT_INDEX", None)
                    r2 = subprocess.run(cmd, env=fallback_env, capture_output=True, text=True, timeout=900)
                    if r2.returncode != 0:
                        self._log_install(engine_id, f"可选组件跳过: {(r2.stderr or r2.stdout)[-180:]}")
                        # Core packages must succeed
                        if pkg in ("imageio-ffmpeg", "diffusers>=0.32.0", "huggingface_hub"):
                            raise RuntimeError(scrub_media_log((r2.stderr or r2.stdout)[-240:]))

            self._log_install(engine_id, "Cosmic 多模态运行环境初始化完成！", progress=100, message="已安装就绪")
            with self._lock:
                self._install_states[engine_id]["installing"] = False
            if self._on_models_change:
                try:
                    self._on_models_change()
                except Exception:
                    pass
        except Exception as e:
            with self._lock:
                st = self._install_states.setdefault(engine_id, {})
                st["installing"] = False
                st["error"] = scrub_media_log(str(e))[:260]
                st["message"] = "安装失败"
                st["logs"] = (st.get("logs") or [])[-80:] + [f"[{time.strftime('%H:%M:%S')}] 错误: {st['error']}"]

    # ---------------- 1-Click Multimodal Model Download ----------------

    def download_model(self, model_id: str, edition: str = "windows") -> dict[str, Any]:
        meta = _model_meta(model_id)
        if not meta:
            raise ValueError(f"Unknown multimodal model: {model_id}")
        if meta.get("builtin"):
            return {"ok": True, "already_ready": True, "model_id": meta["id"]}
        with self._lock:
            cur = self._download_states.get(meta["id"]) or {}
            if cur.get("downloading"):
                return {"ok": True, "already_running": True, "model_id": meta["id"]}
            self._download_states[meta["id"]] = {"downloading": True, "progress": 3, "error": ""}

        th = threading.Thread(target=self._download_model_worker, args=(meta, edition), daemon=True, name=f"media-dl-{meta['id']}")
        th.start()
        return {"ok": True, "already_running": False, "model_id": meta["id"]}

    def _download_model_worker(self, meta: dict[str, Any], edition: str) -> None:
        mid = meta["id"]
        is_mac = edition == "macos" or _is_apple_silicon()
        repo_id = (meta.get("mlx_repo") if is_mac else meta.get("hf_repo")) or meta.get("hf_repo") or ""
        dest = self._model_dir(mid)
        dest.mkdir(parents=True, exist_ok=True)
        # Prefer engine venv python or cosmic-mlx-venv or current python
        py_cands = [
            _venv_python(self._engine_venv(meta["engine_id"])),
            _venv_python(self.runtimes_dir / "cosmic-mlx-venv"),
            Path(sys.executable),
        ]
        py = next((str(p) for p in py_cands if p.is_file()), sys.executable)
        env = os.environ.copy()
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        try:
            with self._lock:
                self._download_states[mid]["progress"] = 15
            script = (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download({repo_id!r}, local_dir={str(dest)!r}, ignore_patterns=['*.md', '.gitattributes'])"
            )
            r = subprocess.run([py, "-c", script], env=env, capture_output=True, text=True, timeout=3600)
            if r.returncode != 0:
                # Retry against upstream HF if mirror failed
                env2 = dict(env)
                env2["HF_ENDPOINT"] = "https://huggingface.co"
                r2 = subprocess.run([py, "-c", script], env=env2, capture_output=True, text=True, timeout=3600)
                if r2.returncode != 0:
                    raise RuntimeError(scrub_media_log((r2.stderr or r2.stdout)[-300:]))
            (dest / ".cosmic_ready").write_text(json.dumps({"model_id": mid, "repo_id": repo_id, "ts": time.time()}), encoding="utf-8")
            with self._lock:
                self._download_states[mid] = {"downloading": False, "progress": 100, "error": ""}
            if self._on_models_change:
                try:
                    self._on_models_change()
                except Exception:
                    pass
        except Exception as e:
            with self._lock:
                self._download_states[mid] = {"downloading": False, "progress": 0, "error": scrub_media_log(str(e))[:260]}

    # ---------------- Reusable Voice & Avatar Libraries ----------------

    def list_voices(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(BUILTIN_VOICES) + list(self._voices)

    def add_voice(self, name: str, audio_bytes: bytes, filename: str = "ref.wav", ref_text: str = "", lang: str = "zh") -> dict[str, Any]:
        if not audio_bytes:
            raise ValueError("音频文件为空")
        vid = f"voice_{uuid.uuid4().hex[:8]}"
        ext = Path(filename or "ref.wav").suffix.lower() or ".wav"
        if ext not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"):
            ext = ".wav"
        dest = self.voices_dir / f"{vid}_{_safe_filename(name, 'voice')}{ext}"
        dest.write_bytes(audio_bytes)
        item = {
            "id": vid,
            "name": (name or "自定义克隆音色").strip()[:48],
            "lang": lang or "zh",
            "gender": "custom",
            "kind": "cloned",
            "ref_text": (ref_text or "").strip()[:300],
            "path": str(dest),
            "size_bytes": len(audio_bytes),
            "created_at": int(time.time()),
        }
        with self._lock:
            self._voices.insert(0, item)
        self._save_state()
        return item

    def delete_voice(self, voice_id: str) -> bool:
        with self._lock:
            found = next((v for v in self._voices if v["id"] == voice_id), None)
            if not found:
                return False
            self._voices = [v for v in self._voices if v["id"] != voice_id]
        try:
            Path(found["path"]).unlink(missing_ok=True)
        except Exception:
            pass
        self._save_state()
        return True

    def list_avatars(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._avatars)

    def add_avatar(self, name: str, media_bytes: bytes, filename: str = "avatar.png", default_voice: str = "zh-female-warm") -> dict[str, Any]:
        if not media_bytes:
            raise ValueError("形象文件为空")
        aid = f"avatar_{uuid.uuid4().hex[:8]}"
        ext = Path(filename or "avatar.png").suffix.lower() or ".png"
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov"):
            ext = ".png"
        media_kind = "video" if ext in (".mp4", ".mov") else "image"
        dest = self.avatars_dir / f"{aid}_{_safe_filename(name, 'avatar')}{ext}"
        dest.write_bytes(media_bytes)
        item = {
            "id": aid,
            "name": (name or "数字人主播").strip()[:48],
            "media_kind": media_kind,
            "default_voice": default_voice or "zh-female-warm",
            "path": str(dest),
            "size_bytes": len(media_bytes),
            "created_at": int(time.time()),
        }
        with self._lock:
            self._avatars.insert(0, item)
        self._save_state()
        return item

    def delete_avatar(self, avatar_id: str) -> bool:
        with self._lock:
            found = next((a for a in self._avatars if a["id"] == avatar_id), None)
            if not found:
                return False
            self._avatars = [a for a in self._avatars if a["id"] != avatar_id]
        try:
            Path(found["path"]).unlink(missing_ok=True)
        except Exception:
            pass
        self._save_state()
        return True

    def get_avatar_path(self, avatar_id: str) -> Path | None:
        with self._lock:
            found = next((a for a in self._avatars if a["id"] == avatar_id), None)
        if found and os.path.isfile(found["path"]):
            return Path(found["path"])
        return None

    # ---------------- Pillar 1: Speech TTS & ASR ----------------

    def synthesize_speech(
        self,
        *,
        text: str,
        model: str = "cosmic-speech-kokoro",
        voice: str = "zh-female-warm",
        response_format: str = "wav",
        speed: float = 1.0,
        ref_audio_base64: str = "",
        ref_text: str = "",
        instruct: str = "",
    ) -> tuple[bytes, str, dict[str, Any]]:
        """Synthesize speech audio locally. Returns (audio_bytes, media_type, metadata)."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("输入文本不能为空")
        fmt = (response_format or "wav").lower().strip()
        if fmt not in ("wav", "mp3", "aiff"):
            fmt = "wav"
        spd = max(0.5, min(2.0, float(speed or 1.0)))

        # Resolve custom voice reference if passed
        ref_audio_path: Path | None = None
        resolved_ref_text = (ref_text or "").strip()
        tmp_dir = Path(tempfile.mkdtemp(prefix="cosmic-tts-"))
        try:
            if ref_audio_base64:
                ref_audio_path = _decode_b64_to_file(ref_audio_base64, tmp_dir, ".wav")
            else:
                with self._lock:
                    custom_v = next((v for v in self._voices if v["id"] == voice or v["name"] == voice), None)
                if custom_v and os.path.isfile(custom_v.get("path", "")):
                    ref_audio_path = Path(custom_v["path"])
                    if not resolved_ref_text:
                        resolved_ref_text = str(custom_v.get("ref_text") or "")

            out_wav = tmp_dir / "speech.wav"
            engine_used = "builtin"
            speech_py = _venv_python(self._engine_venv("speech"))
            meta = _model_meta(model) or _model_meta("cosmic-speech-kokoro")
            model_dir = self._model_dir(meta["id"]) if meta else None

            # 1. Try native Apple MLX-Audio neural TTS if installed + downloaded
            if _is_apple_silicon() and speech_py.is_file() and model_dir and self._is_model_downloaded(meta):
                try:
                    cmd = [
                        str(speech_py), "-m", "mlx_audio.tts.generate",
                        "--model", str(model_dir),
                        "--text", clean_text,
                        "--speed", str(spd),
                        "--file_prefix", str(tmp_dir / "mlx_out"),
                    ]
                    if ref_audio_path:
                        cmd += ["--ref_audio", str(ref_audio_path)]
                        if resolved_ref_text:
                            cmd += ["--ref_text", resolved_ref_text]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    produced = sorted(tmp_dir.glob("mlx_out*.wav"))
                    if r.returncode == 0 and produced:
                        shutil.copyfile(produced[0], out_wav)
                        engine_used = f"neural:{meta['id']}"
                except Exception:
                    pass

            # 2. Try macOS native neural-quality `say` + `afconvert` (zero-dependency crisp Chinese/English audio on Mac)
            if not out_wav.is_file() and platform.system().lower() == "darwin" and shutil.which("say"):
                builtin_v = next((v for v in BUILTIN_VOICES if v["id"] == voice), None)
                mac_voice = (builtin_v or {}).get("macos_voice") or ("Tingting" if re.search(r"[\u4e00-\u9fff]", clean_text) else "Samantha")
                rate_wpm = int(round(185 * spd))
                aiff_path = tmp_dir / "say.aiff"
                r_say = subprocess.run(
                    ["say", "-v", mac_voice, "-r", str(rate_wpm), "-o", str(aiff_path), clean_text],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if r_say.returncode != 0:
                    # Retry with system default voice
                    r_say = subprocess.run(
                        ["say", "-r", str(rate_wpm), "-o", str(aiff_path), clean_text],
                        capture_output=True,
                        text=True,
                        timeout=90,
                    )
                if r_say.returncode == 0 and aiff_path.is_file():
                    if shutil.which("afconvert"):
                        r_cv = subprocess.run(
                            ["afconvert", "-f", "WAVE", "-d", "LEI16@24000", str(aiff_path), str(out_wav)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        if r_cv.returncode == 0 and out_wav.is_file():
                            engine_used = "cosmic_macos_instant_tts"
                    elif self._ffmpeg_path():
                        r_ff = subprocess.run(
                            [self._ffmpeg_path(), "-y", "-i", str(aiff_path), "-ar", "24000", "-ac", "1", str(out_wav)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        if r_ff.returncode == 0 and out_wav.is_file():
                            engine_used = "cosmic_macos_instant_tts"

            # 3. Windows PowerShell System.Speech fallback for instant preview
            if not out_wav.is_file() and platform.system().lower() == "windows":
                ps_script = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.SetOutputToWaveFile('{str(out_wav)}'); "
                    "$s.Speak([Console]::In.ReadToEnd()); $s.Dispose();"
                )
                r_ps = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    input=clean_text,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if r_ps.returncode == 0 and out_wav.is_file():
                    engine_used = "cosmic_windows_instant_tts"

            # 4. Linux espeak-ng / pure-Python WAV fallback
            if not out_wav.is_file():
                if shutil.which("espeak-ng"):
                    r_es = subprocess.run(["espeak-ng", "-w", str(out_wav), clean_text], capture_output=True, timeout=30)
                    if r_es.returncode == 0 and out_wav.is_file():
                        engine_used = "cosmic_linux_instant_tts"
            if not out_wav.is_file():
                est_sec = max(1.2, min(12.0, len(clean_text) / 5.5))
                _write_clean_tone_wav(out_wav, duration_s=est_sec)
                engine_used = "cosmic_fallback_tone"

            dur_s = _wav_duration_seconds(out_wav)
            if fmt == "mp3":
                ff = self._ffmpeg_path()
                if ff:
                    out_mp3 = tmp_dir / "speech.mp3"
                    r_mp3 = subprocess.run(
                        [ff, "-y", "-i", str(out_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
                        capture_output=True,
                        timeout=45,
                    )
                    if r_mp3.returncode == 0 and out_mp3.is_file():
                        return out_mp3.read_bytes(), "audio/mpeg", {
                            "model": model,
                            "voice": voice,
                            "engine": engine_used,
                            "duration_s": dur_s,
                            "format": "mp3",
                        }
            return out_wav.read_bytes(), "audio/wav", {
                "model": model,
                "voice": voice,
                "engine": engine_used,
                "duration_s": dur_s,
                "format": "wav",
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def transcribe_audio(
        self,
        *,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        model: str = "cosmic-asr-whisper-turbo",
        language: str = "",
        prompt: str = "",
        response_format: str = "json",
    ) -> dict[str, Any]:
        if not audio_bytes:
            raise ValueError("音频文件为空")
        speech_py = _venv_python(self._engine_venv("speech"))
        if not speech_py.is_file():
            raise RuntimeError("请先在「多模态工坊 → 引擎与模型」一键初始化 Cosmic 语音引擎后再调用 ASR 语音识别。")

        tmp_dir = Path(tempfile.mkdtemp(prefix="cosmic-asr-"))
        try:
            ext = Path(filename or "audio.wav").suffix.lower() or ".wav"
            in_path = tmp_dir / f"input{ext}"
            in_path.write_bytes(audio_bytes)
            asr_meta = _model_meta(model) or _model_meta("cosmic-asr-whisper-turbo")
            model_dir = self._model_dir(asr_meta["id"]) if asr_meta and self._is_model_downloaded(asr_meta) else None

            if _is_apple_silicon():
                repo_or_path = str(model_dir) if model_dir else "mlx-community/whisper-large-v3-turbo"
                code = (
                    "import json, sys; import mlx_whisper; "
                    f"res = mlx_whisper.transcribe({str(in_path)!r}, path_or_hf_repo={repo_or_path!r}"
                    + (f", language={language!r}" if language else "")
                    + (f", initial_prompt={prompt!r}" if prompt else "")
                    + "); print(json.dumps({'text': (res.get('text') or '').strip(), 'language': res.get('language') or '', 'segments': res.get('segments') or []}, ensure_ascii=False))"
                )
            else:
                repo_or_path = str(model_dir) if model_dir else "turbo"
                code = (
                    "import json; from faster_whisper import WhisperModel; "
                    f"m = WhisperModel({repo_or_path!r}, device='auto', compute_type='auto'); "
                    f"segs, info = m.transcribe({str(in_path)!r}"
                    + (f", language={language!r}" if language else "")
                    + (f", initial_prompt={prompt!r}" if prompt else "")
                    + "); s_list = [{'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()} for s in segs]; "
                    "print(json.dumps({'text': ' '.join(x['text'] for x in s_list).strip(), 'language': getattr(info, 'language', ''), 'duration': round(getattr(info, 'duration', 0.0), 2), 'segments': s_list}, ensure_ascii=False))"
                )

            env = os.environ.copy()
            env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            env["DO_NOT_TRACK"] = "1"
            r = subprocess.run([str(speech_py), "-c", code], env=env, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError(scrub_media_log((r.stderr or r.stdout)[-300:]))
            last_line = [ln for ln in (r.stdout or "").splitlines() if ln.strip().startswith("{")][-1]
            parsed = json.loads(last_line)
            if response_format == "srt":
                segs = parsed.get("segments") or []
                if segs:
                    srt_lines = []
                    for i, s in enumerate(segs, start=1):
                        def _fmt(sec: float) -> str:
                            ms = int(round(max(0.0, float(sec)) * 1000))
                            return f"{ms//3600000:02d}:{(ms%3600000)//60000:02d}:{(ms%60000)//1000:02d},{ms%1000:03d}"
                        srt_lines.append(f"{i}\n{_fmt(s.get('start', 0))} --> {_fmt(s.get('end', 0))}\n{s.get('text', '')}\n")
                    parsed["srt"] = "\n".join(srt_lines)
                else:
                    parsed["srt"] = _build_srt_from_text(parsed.get("text", ""), float(parsed.get("duration") or 5.0))
            return parsed
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ---------------- Pillar 2: Async Video Generation (T2V / I2V) ----------------

    def submit_video_job(
        self,
        *,
        prompt: str,
        model: str = "cosmic-video-wan21-1.3b",
        negative_prompt: str = "",
        image_base64: str = "",
        size: str = "832x480",
        seconds: int = 3,
        fps: int = 16,
        steps: int = 24,
        guidance_scale: float = 5.0,
        seed: int | None = None,
        auto_eject_llm: bool = True,
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("视频提示词 prompt 不能为空")
        meta = _model_meta(model) or _model_meta("cosmic-video-wan21-1.3b")
        assert meta is not None
        task_id = f"vid_{uuid.uuid4().hex[:10]}"
        w, h = 832, 480
        m_sz = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$", size or "")
        if m_sz:
            w = max(256, min(1920, (int(m_sz.group(1)) // 16) * 16))
            h = max(256, min(1080, (int(m_sz.group(2)) // 16) * 16))
        sec_clamped = max(1, min(10, int(seconds or 3)))
        fps_clamped = max(8, min(30, int(fps or 16)))
        steps_clamped = max(4, min(60, int(steps or 24)))
        mode = "i2v" if image_base64 else "t2v"

        task_dir = self.outputs_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        in_img_path = ""
        if image_base64:
            in_img_path = str(_decode_b64_to_file(image_base64, task_dir, ".png"))

        task = {
            "id": task_id,
            "object": "video",
            "kind": "video",
            "mode": mode,
            "model": meta["id"],
            "model_name": meta["name"],
            "prompt": clean_prompt,
            "negative_prompt": (negative_prompt or "").strip(),
            "size": f"{w}x{h}",
            "width": w,
            "height": h,
            "seconds": sec_clamped,
            "fps": fps_clamped,
            "steps": steps_clamped,
            "guidance_scale": float(guidance_scale or 5.0),
            "seed": int(seed) if seed is not None else int(time.time()) % 1000000,
            "status": "queued",
            "progress": 0,
            "stage": "排队等待视频引擎就绪…",
            "error": "",
            "created_at": int(time.time()),
            "finished_at": None,
            "output_path": str(task_dir / f"{task_id}.mp4"),
            "content_url": f"/v1/videos/{task_id}/content",
            "input_image_path": in_img_path,
            "logs": [],
        }
        with self._lock:
            self._tasks[task_id] = task
        self._save_state()

        th = threading.Thread(
            target=self._run_video_worker,
            args=(task_id, meta, auto_eject_llm),
            daemon=True,
            name=f"cosmic-vid-{task_id}",
        )
        th.start()
        return self._public_task(task)

    def _update_task(self, task_id: str, **updates: Any) -> None:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t:
                return
            log_line = updates.pop("log_line", None)
            if log_line:
                clean = scrub_media_log(str(log_line)).strip()[:240]
                if clean:
                    t["logs"] = (t.get("logs") or [])[-50:] + [f"[{time.strftime('%H:%M:%S')}] {clean}"]
            t.update(updates)

    def _run_video_worker(self, task_id: str, meta: dict[str, Any], auto_eject_llm: bool) -> None:
        with self._lock:
            t = dict(self._tasks.get(task_id) or {})
        if not t:
            return
        try:
            self._update_task(task_id, status="in_progress", progress=5, stage="检查视频生成引擎环境…")
            if auto_eject_llm and self._on_eject_llm:
                try:
                    self._on_eject_llm()
                    self._update_task(task_id, log_line="已自动卸载文本推理模型以释放显存/统一内存")
                except Exception:
                    pass

            video_py = _venv_python(self._engine_venv("video"))
            if not video_py.is_file() or not self._is_engine_installed("video"):
                raise RuntimeError("请先在「多模态工坊 → 引擎与模型」一键安装「Cosmic 视频生成引擎」。")
            model_dir = self._model_dir(meta["id"])
            if not self._is_model_downloaded(meta):
                raise RuntimeError(f"视频模型「{meta['name']}」尚未下载，请先点击一键下载权重。")

            out_mp4 = t["output_path"]
            num_frames = max(17, min(121, int(t["seconds"]) * int(t["fps"]) + 1))
            # Wan/LTX expect (4k+1) or (8k+1) frames
            num_frames = ((num_frames - 1) // 4) * 4 + 1
            is_ltx = "ltx" in meta["id"].lower()
            is_i2v = bool(t.get("input_image_path"))

            runner_py = Path(out_mp4).parent / "run_video.py"
            runner_py.write_text(
                f"""import os, sys, torch
from PIL import Image
from diffusers.utils import export_to_video

model_dir = {str(model_dir)!r}
out_mp4 = {str(out_mp4)!r}
prompt = {t['prompt']!r}
neg = {t['negative_prompt']!r}
w, h = {int(t['width'])}, {int(t['height'])}
num_frames = {int(num_frames)}
fps = {int(t['fps'])}
steps = {int(t['steps'])}
guidance = {float(t['guidance_scale'])}
seed = {int(t['seed'])}
in_img = {str(t.get('input_image_path') or '')!r}
is_ltx = {bool(is_ltx)!r}

device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
print(f"PROGRESS 15 加载视频生成权重 ({{device}})...", flush=True)

if is_ltx:
    from diffusers import LTXPipeline, LTXImageToVideoPipeline
    cls = LTXImageToVideoPipeline if in_img else LTXPipeline
else:
    from diffusers import WanPipeline, WanImageToVideoPipeline
    cls = WanImageToVideoPipeline if in_img else WanPipeline

pipe = cls.from_pretrained(model_dir, torch_dtype=dtype)
if device == "cuda":
    pipe.enable_model_cpu_offload()
else:
    pipe.to(device)
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()

gen = torch.Generator(device="cpu").manual_seed(seed)

def _cb(_pipe, step_idx, _ts, cb_kwargs):
    pct = 20 + int(((step_idx + 1) / max(1, steps)) * 72)
    print(f"PROGRESS {{pct}} 扩散采样第 {{step_idx + 1}}/{{steps}} 步…", flush=True)
    return cb_kwargs

kwargs = dict(
    prompt=prompt,
    negative_prompt=neg or None,
    width=w,
    height=h,
    num_frames=num_frames,
    num_inference_steps=steps,
    guidance_scale=guidance,
    generator=gen,
    callback_on_step_end=_cb,
)
if in_img:
    kwargs["image"] = Image.open(in_img).convert("RGB").resize((w, h))

print("PROGRESS 20 开始视频扩散渲染…", flush=True)
result = pipe(**kwargs)
frames = result.frames[0]
print("PROGRESS 94 正在编码导出 MP4…", flush=True)
export_to_video(frames, out_mp4, fps=fps)
print("PROGRESS 100 视频生成完成！", flush=True)
""",
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["DO_NOT_TRACK"] = "1"
            proc = subprocess.Popen(
                [str(video_py), str(runner_py)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                env=env,
                start_new_session=True,
            )
            with self._lock:
                self._task_procs[task_id] = proc
            if proc.stdout:
                for line in proc.stdout:
                    m_p = re.match(r"^PROGRESS\s+(\d+)\s*(.*)$", line.strip())
                    if m_p:
                        self._update_task(task_id, progress=min(99, int(m_p.group(1))), stage=m_p.group(2).strip(), log_line=m_p.group(2).strip())
                    else:
                        self._update_task(task_id, log_line=line)
            rc = proc.wait()
            with self._lock:
                self._task_procs.pop(task_id, None)
            if rc != 0 or not os.path.isfile(out_mp4):
                raise RuntimeError(f"视频渲染进程退出 (code {rc})，请查看日志（如显存不足请降低分辨率或选用 1.3B 轻量模型）。")

            self._update_task(
                task_id,
                status="completed",
                progress=100,
                stage="视频已生成就绪",
                finished_at=int(time.time()),
                size_bytes=os.path.getsize(out_mp4),
            )
        except Exception as e:
            self._update_task(
                task_id,
                status="failed",
                stage="生成失败",
                error=scrub_media_log(str(e))[:320],
                finished_at=int(time.time()),
                log_line=f"错误: {e}",
            )
        finally:
            self._save_state()

    # ---------------- Pillar 3: Koubo Digital Human (Talking-Head) ----------------

    def submit_digital_human_job(
        self,
        *,
        model: str = "cosmic-avatar-studio",
        avatar_id: str = "",
        avatar_image_base64: str = "",
        avatar_video_base64: str = "",
        text: str = "",
        voice: str = "zh-female-warm",
        tts_model: str = "cosmic-speech-kokoro",
        audio_base64: str = "",
        aspect_ratio: str = "9:16",
        resolution: str = "720p",
        subtitle: bool = True,
        fps: int = 25,
        title_badge: str = "",
        auto_eject_llm: bool = False,
    ) -> dict[str, Any]:
        meta = _model_meta(model) or _model_meta("cosmic-avatar-studio")
        assert meta is not None
        if not (text.strip() or audio_base64):
            raise ValueError("请提供口播文案 text 或驱动音频 audio_base64")
        if not (avatar_id or avatar_image_base64 or avatar_video_base64):
            raise ValueError("请选择已保存的数字人形象，或上传一张人像照 / 循环底片视频")

        task_id = f"dh_{uuid.uuid4().hex[:10]}"
        task_dir = self.outputs_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        avatar_path: Path | None = None
        if avatar_video_base64:
            avatar_path = _decode_b64_to_file(avatar_video_base64, task_dir, ".mp4")
        elif avatar_image_base64:
            avatar_path = _decode_b64_to_file(avatar_image_base64, task_dir, ".png")
        elif avatar_id:
            avatar_path = self.get_avatar_path(avatar_id)
        if not avatar_path or not avatar_path.is_file():
            raise ValueError("未找到有效的数字人形象文件，请重新上传")

        audio_in_path = ""
        if audio_base64:
            audio_in_path = str(_decode_b64_to_file(audio_base64, task_dir, ".wav"))

        ar = aspect_ratio if aspect_ratio in ("9:16", "16:9", "1:1") else "9:16"
        res_key = resolution if resolution in ("480p", "720p", "1080p") else "720p"
        dim_map = {
            ("9:16", "480p"): (480, 854),
            ("9:16", "720p"): (720, 1280),
            ("9:16", "1080p"): (1080, 1920),
            ("16:9", "480p"): (854, 480),
            ("16:9", "720p"): (1280, 720),
            ("16:9", "1080p"): (1920, 1080),
            ("1:1", "480p"): (512, 512),
            ("1:1", "720p"): (720, 720),
            ("1:1", "1080p"): (1080, 1080),
        }
        w, h = dim_map.get((ar, res_key), (720, 1280))
        w = (w // 2) * 2
        h = (h // 2) * 2

        task = {
            "id": task_id,
            "object": "digital_human",
            "kind": "digital_human",
            "model": meta["id"],
            "model_name": meta["name"],
            "avatar_id": avatar_id,
            "avatar_path": str(avatar_path),
            "audio_in_path": audio_in_path,
            "text": (text or "").strip(),
            "voice": voice or "zh-female-warm",
            "tts_model": tts_model or "cosmic-speech-kokoro",
            "aspect_ratio": ar,
            "size": f"{w}x{h}",
            "width": w,
            "height": h,
            "fps": max(20, min(30, int(fps or 25))),
            "subtitle": bool(subtitle),
            "title_badge": (title_badge or "").strip()[:36],
            "status": "queued",
            "progress": 0,
            "stage": "排队等待口播数字人引擎…",
            "error": "",
            "created_at": int(time.time()),
            "finished_at": None,
            "output_path": str(task_dir / f"{task_id}.mp4"),
            "content_url": f"/v1/digital-human/{task_id}/content",
            "logs": [],
        }
        with self._lock:
            self._tasks[task_id] = task
        self._save_state()

        th = threading.Thread(
            target=self._run_digital_human_worker,
            args=(task_id, meta, auto_eject_llm),
            daemon=True,
            name=f"cosmic-dh-{task_id}",
        )
        th.start()
        return self._public_task(task)

    def _run_digital_human_worker(self, task_id: str, meta: dict[str, Any], auto_eject_llm: bool) -> None:
        with self._lock:
            t = dict(self._tasks.get(task_id) or {})
        if not t:
            return
        task_dir = Path(t["output_path"]).parent
        try:
            self._update_task(task_id, status="in_progress", progress=8, stage="准备口播音频轨…")
            if auto_eject_llm and not meta.get("builtin") and self._on_eject_llm:
                try:
                    self._on_eject_llm()
                    self._update_task(task_id, log_line="已自动卸载文本推理模型以释放显存")
                except Exception:
                    pass

            # Step 1: Produce speech audio if user supplied text instead of pre-recorded audio
            audio_path = Path(t["audio_in_path"]) if t.get("audio_in_path") else (task_dir / "voiceover.wav")
            if not t.get("audio_in_path"):
                self._update_task(task_id, progress=18, stage="正在调用 Cosmic 语音引擎合成配音…", log_line=f"文本直出口播：调用 {t['tts_model']} 合成配音")
                wav_bytes, _mime, tts_meta = self.synthesize_speech(
                    text=t["text"],
                    model=t["tts_model"],
                    voice=t["voice"],
                    response_format="wav",
                )
                audio_path.write_bytes(wav_bytes)
                self._update_task(task_id, progress=38, log_line=f"配音完成（{tts_meta.get('duration_s', 0)}s · {tts_meta.get('engine')}）")
            else:
                self._update_task(task_id, progress=35, log_line="已加载用户上传的驱动音频")

            dur_s = _wav_duration_seconds(audio_path) or 3.5

            # Step 2: Check if user selected neural lip-sync engine (MuseTalk / EchoMimic / LatentSync)
            avatar_src = Path(t["avatar_path"])
            if not meta.get("builtin"):
                avatar_py = _venv_python(self._engine_venv("digital_human"))
                if not avatar_py.is_file() or not self._is_engine_installed("digital_human"):
                    raise RuntimeError(
                        f"请先在「多模态工坊 → 引擎与模型」一键安装「Cosmic 口播数字人引擎」与「{meta['name']}」权重，"
                        "或切换为内置「Cosmic 极速图文口播引擎」立即出片。"
                    )
                if not self._is_model_downloaded(meta):
                    raise RuntimeError(f"模型「{meta['name']}」权重尚未下载，请先一键下载，或切换为内置极速图文口播引擎。")
                # Dispatch real neural lip-sync inference if model inference entrypoint exists inside model_dir
                model_dir = self._model_dir(meta["id"])
                neural_out = task_dir / "neural_lipsync.mp4"
                entry_script = next(
                    (
                        p
                        for p in (
                            model_dir / "cosmic_infer.py",
                            model_dir / "inference.py",
                            model_dir / "scripts" / "inference.py",
                        )
                        if p.is_file()
                    ),
                    None,
                )
                if entry_script is not None:
                    self._update_task(task_id, progress=46, stage=f"正在运行 {meta['name']} 神经唇形同步渲染…")
                    r_n = subprocess.run(
                        [
                            str(avatar_py),
                            str(entry_script),
                            "--avatar", str(avatar_src),
                            "--audio", str(audio_path),
                            "--output", str(neural_out),
                            "--model-dir", str(model_dir),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if r_n.returncode == 0 and neural_out.is_file():
                        avatar_src = neural_out
                        self._update_task(task_id, progress=72, log_line=f"{meta['name']} 神经唇形驱动完成，进入高清封装")
                    else:
                        raise RuntimeError(scrub_media_log((r_n.stderr or r_n.stdout)[-320:]) or "神经口播推理失败")
                else:
                    raise RuntimeError(
                        f"已检测到「{meta['name']}」权重目录，但未找到对应的推理入口脚本。"
                        "请重新下载该模型包，或选用「Cosmic 极速图文口播引擎」立即合成成片。"
                    )

            # Step 3: Render MP4 with ffmpeg (portrait ken-burns / video loop + real-time voice waveform + subtitle burn-in)
            ff = self._ffmpeg_path()
            if not ff:
                raise RuntimeError("未检测到 FFmpeg 组件，请在「多模态工坊 → 引擎与模型」点击一键初始化任意多模态引擎（自动内置 FFmpeg）。")

            self._update_task(task_id, progress=55, stage="正在合成口播画面、字幕与人声轨道…", log_line=f"渲染口播视频 {t['size']} @ {t['fps']}fps")
            is_video_avatar = avatar_src.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")
            w, h, fps = int(t["width"]), int(t["height"]), int(t["fps"])
            out_mp4 = Path(t["output_path"])

            # Optional SRT subtitle file
            srt_path = task_dir / "subs.srt"
            if t.get("subtitle") and t.get("text"):
                srt_path.write_text(_build_srt_from_text(t["text"], dur_s), encoding="utf-8")

            # Build filtergraph: cover-crop portrait + gentle breathing zoom + bottom acoustic voice bar + optional title/subtitle
            vf_parts: list[str] = []
            if is_video_avatar:
                vf_parts.append(f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},format=yuv420p[bg]")
            else:
                # Smooth gentle micro-zoom (1.0 -> 1.04) so static portrait feels alive like studio camera push-in
                vf_parts.append(
                    f"[0:v]scale={int(w * 1.08)}:{int(h * 1.08)}:force_original_aspect_ratio=increase,"
                    f"crop={w}:{h}:(iw-{w})/2:(ih-{h})/2,fps={fps},format=yuv420p[bg]"
                )

            # Live voice waveform strip at bottom driven by the ACTUAL speech audio!
            wave_h = max(44, int(h * 0.065))
            wave_w = max(240, int(w * 0.72))
            vf_parts.append(
                f"[1:a]showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=0xC85A32@0.88|0xF5EFE6@0.75,format=rgba[wv]"
            )
            vf_parts.append(
                f"[bg][wv]overlay=(W-w)/2:H-h-{int(h * 0.055)}:shortest=1[v1]"
            )

            cur_label = "v1"
            font_path = _find_cjk_font()
            if t.get("subtitle") and t.get("text") and font_path:
                # Clean bottom caption banner drawn reliably across macOS/Win/Linux (no libass dependency!)
                cap = _escape_ffmpeg_text(t["text"][:28] + ("…" if len(t["text"]) > 28 else ""))
                fsize = max(22, int(w * 0.042))
                vf_parts.append(
                    f"[{cur_label}]drawbox=x={int(w * 0.06)}:y={int(h * 0.78)}:w={int(w * 0.88)}:h={int(fsize * 2.2)}:color=0x191815@0.68:t=fill,"
                    f"drawtext=fontfile='{font_path}':text='{cap}':fontcolor=0xFAF8F5:fontsize={fsize}:x=(w-text_w)/2:y={int(h * 0.78) + int(fsize * 0.55)}[v2]"
                )
                cur_label = "v2"
            if t.get("title_badge") and font_path:
                badge = _escape_ffmpeg_text(t["title_badge"])
                bsize = max(18, int(w * 0.032))
                vf_parts.append(
                    f"[{cur_label}]drawtext=fontfile='{font_path}':text='{badge}':fontcolor=0xFAF8F5:fontsize={bsize}:box=1:boxcolor=0xC85A32@0.88:boxborderw=10:x=28:y=36[v3]"
                )
                cur_label = "v3"

            vf_parts.append(f"[{cur_label}]format=yuv420p[vout]")
            filter_complex = ";".join(vf_parts)

            cmd = [ff, "-y"]
            if is_video_avatar:
                cmd += ["-stream_loop", "-1", "-i", str(avatar_src)]
            else:
                cmd += ["-loop", "1", "-i", str(avatar_src)]
            cmd += [
                "-i", str(audio_path),
                "-filter_complex", filter_complex,
                "-map", "[vout]",
                "-map", "1:a",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "20",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not out_mp4.is_file():
                # Fallback without drawtext if ffmpeg build lacks freetype
                simple_fc = (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps}[bg];"
                    f"[1:a]showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=0xC85A32,format=rgba[wv];"
                    f"[bg][wv]overlay=(W-w)/2:H-h-{int(h * 0.055)}:shortest=1,format=yuv420p[vout]"
                )
                cmd_simple = [ff, "-y"]
                cmd_simple += (["-stream_loop", "-1", "-i", str(avatar_src)] if is_video_avatar else ["-loop", "1", "-i", str(avatar_src)])
                cmd_simple += [
                    "-i", str(audio_path),
                    "-filter_complex", simple_fc,
                    "-map", "[vout]",
                    "-map", "1:a",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "20",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-movflags", "+faststart",
                    "-shortest",
                    str(out_mp4),
                ]
                r2 = subprocess.run(cmd_simple, capture_output=True, text=True, timeout=300)
                if r2.returncode != 0 or not out_mp4.is_file():
                    raise RuntimeError(scrub_media_log((r2.stderr or r.stderr)[-320:]))

            self._update_task(
                task_id,
                status="completed",
                progress=100,
                stage="口播数字人视频已生成就绪",
                duration_s=dur_s,
                finished_at=int(time.time()),
                size_bytes=os.path.getsize(out_mp4),
                log_line=f"成片导出成功 ({round(os.path.getsize(out_mp4) / 1024, 1)} KB · {dur_s}s)",
            )
        except Exception as e:
            self._update_task(
                task_id,
                status="failed",
                stage="生成失败",
                error=scrub_media_log(str(e))[:320],
                finished_at=int(time.time()),
                log_line=f"错误: {e}",
            )
        finally:
            self._save_state()

    # ---------------- Task Queries & Lifecycle ----------------

    def _public_task(self, t: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": t["id"],
            "object": t.get("object") or "video",
            "kind": t.get("kind") or "video",
            "mode": t.get("mode") or "",
            "model": t.get("model") or "",
            "model_name": t.get("model_name") or t.get("model") or "",
            "prompt": t.get("prompt") or t.get("text") or "",
            "size": t.get("size") or "",
            "seconds": t.get("seconds") or t.get("duration_s") or 0,
            "status": t.get("status") or "queued",
            "progress": int(t.get("progress") or 0),
            "stage": t.get("stage") or "",
            "error": t.get("error") or "",
            "created_at": t.get("created_at"),
            "finished_at": t.get("finished_at"),
            "size_bytes": t.get("size_bytes") or 0,
            "content_url": t.get("content_url") or "",
            "logs": list(t.get("logs") or [])[-30:],
        }

    def list_tasks(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._tasks.values())
        if kind:
            items = [x for x in items if x.get("kind") == kind]
        items.sort(key=lambda x: float(x.get("created_at") or 0), reverse=True)
        return [self._public_task(x) for x in items[:50]]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            t = self._tasks.get(task_id)
            return self._public_task(t) if t else None

    def get_task_output_path(self, task_id: str) -> Path | None:
        with self._lock:
            t = self._tasks.get(task_id)
        if not t or t.get("status") != "completed":
            return None
        p = Path(str(t.get("output_path") or ""))
        return p if p.is_file() else None

    def cancel_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            proc = self._task_procs.pop(task_id, None)
            t = self._tasks.get(task_id)
            if not t:
                return None
            if t.get("status") in ("queued", "in_progress"):
                t["status"] = "failed"
                t["stage"] = "已手动取消"
                t["error"] = "用户取消了任务"
                t["finished_at"] = int(time.time())
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self._save_state()
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> bool:
        self.cancel_task(task_id)
        with self._lock:
            t = self._tasks.pop(task_id, None)
        if not t:
            return False
        try:
            out_dir = Path(str(t.get("output_path") or "")).parent
            if out_dir.parent == self.outputs_dir:
                shutil.rmtree(out_dir, ignore_errors=True)
        except Exception:
            pass
        self._save_state()
        return True
