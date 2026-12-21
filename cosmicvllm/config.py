from __future__ import annotations

import glob
import json
import os
import platform
import re
import secrets
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

IS_WINDOWS = platform.system().lower() == "windows"
IS_LINUX = platform.system().lower() == "linux"
IS_MACOS = platform.system().lower() == "darwin"
IS_APPLE_SILICON = IS_MACOS and platform.machine().lower() in ("arm64", "aarch64")
_READONLY_SYSTEM_PREFIXES = ("/opt/", "/usr/", "/applications/")


def _is_dir_writable(path: Path) -> bool:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return probe.exists() and os.access(probe, os.W_OK)


def default_data_dir() -> Path:
    override = os.environ.get("COSMICVLLM_DATA_DIR")
    if override:
        return Path(override)
    project_root = Path(__file__).resolve().parent.parent
    root_low = str(project_root).replace("\\", "/").lower() + "/"
    # Strip Windows drive prefix (e.g. "f:/opt/..." -> "/opt/...") for cross-platform read-only system dir detection
    root_no_drive = re.sub(r"^[a-z]:", "", root_low)
    if not any(root_no_drive.startswith(p) for p in _READONLY_SYSTEM_PREFIXES):
        var_dir = project_root / "var"
        if _is_dir_writable(var_dir):
            return var_dir
    return Path.home() / ".cosmicvllm"


def _lmstudio_model_roots() -> list[str]:
    roots = [
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
    ]
    if IS_WINDOWS:
        roots.append(Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".lmstudio" / "models")
    out: list[str] = []
    for p in roots:
        s = str(p)
        if os.path.isdir(s) and s not in out:
            out.append(s)
    return out


def _best_windows_data_drive(min_free_gb: float = 20.0) -> Path | None:
    if not IS_WINDOWS:
        return None
    best: tuple[float, Path] | None = None
    for letter in "DEFGHIJK":
        root = Path(f"{letter}:\\")
        if root.exists():
            try:
                fg = shutil.disk_usage(str(root)).free / (1024 ** 3)
                if fg >= min_free_gb and (best is None or fg > best[0]):
                    best = (fg, root)
            except OSError:
                continue
    return best[1] if best is not None else None


def default_runtimes_dir() -> Path:
    default_dir = default_data_dir() / "runtimes"
    if IS_WINDOWS:
        # Reuse existing runtime root on another drive if already created
        for letter in "DEFGHIJK":
            alt = Path(f"{letter}:\\cosmicvllm-runtimes")
            if alt.is_dir():
                return alt
        try:
            free_gb = shutil.disk_usage(str(default_data_dir())).free / (1024 ** 3)
            if free_gb < 15.0:
                drv = _best_windows_data_drive(15.0)
                if drv is not None:
                    p = drv / "cosmicvllm-runtimes"
                    p.mkdir(parents=True, exist_ok=True)
                    return p
        except OSError:
            pass
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


def default_model_dirs() -> list[str]:
    candidates: list[str] = []
    if IS_WINDOWS:
        candidates.extend([
            r"F:\models",
            r"F:\vllm\models",
        ])
        for letter in "DEFGHIJK":
            p = f"{letter}:\\CosmicVLLM\\models"
            if os.path.isdir(p):
                candidates.append(p)
    candidates.extend([
        str(Path.home() / ".cosmicvllm" / "models"),
        *_lmstudio_model_roots(),
        str(Path.home() / "models"),
    ])
    if IS_LINUX:
        candidates.extend(["/data/models", "/mnt/models"])
    if IS_MACOS:
        hf_hub = str(Path.home() / ".cache" / "huggingface" / "hub")
        if os.path.isdir(hf_hub):
            candidates.append(hf_hub)

    dl_dir = _default_download_dir()
    if dl_dir not in candidates:
        candidates.insert(0, dl_dir)

    found: list[str] = []
    for c in candidates:
        if os.path.isdir(c) and c not in found:
            found.append(c)
    if not found:
        os.makedirs(dl_dir, exist_ok=True)
        found.append(dl_dir)
    return found


def _semver_tuple(name: str) -> tuple[int, ...]:
    m = re.search(r"(\d+(?:\.\d+)+)\s*$", name)
    if not m:
        return (0,)
    return tuple(int(p) for p in m.group(1).split("."))


def discover_lmstudio_llama_server() -> list[str]:
    base_roots = [
        Path.home() / ".lmstudio" / "extensions" / "backends",
        Path.home() / ".cache" / "lm-studio" / "extensions" / "backends",
    ]
    if IS_WINDOWS:
        base_roots.append(Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".lmstudio" / "extensions" / "backends")

    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
    ranked: list[tuple[int, tuple[int, ...], str]] = []
    seen: set[str] = set()
    for root in base_roots:
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir() or "llama.cpp" not in entry.name.lower():
                continue
            cand = entry / exe_name
            if not cand.is_file():
                continue
            low = entry.name.lower()
            if "cuda" in low:
                tier = 4
            elif "vulkan" in low:
                tier = 3
            elif "rocm" in low or "hip" in low:
                tier = 2
            else:
                tier = 1
            cstr = str(cand)
            if cstr not in seen:
                seen.add(cstr)
                ranked.append((tier, _semver_tuple(entry.name), cstr))

    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked]


def _has_package_in_venv(python_bin: str, pkg: str) -> bool:
    if not python_bin or not os.path.isfile(python_bin):
        return False
    py_dir = Path(python_bin).resolve().parent
    venv_root = py_dir.parent
    patterns = [
        str(py_dir / "Lib" / "site-packages" / pkg),
        str(venv_root / "Lib" / "site-packages" / pkg),
        str(venv_root / "lib" / "python*" / "site-packages" / pkg),
        str(venv_root / "lib64" / "python*" / "site-packages" / pkg),
        str(py_dir.parent / "lib" / "python*" / "site-packages" / pkg),
    ]
    for pat in patterns:
        for hit in glob.glob(pat):
            if os.path.isdir(hit):
                return True
    return False


def has_multi_turboquant(python_bin: str | None) -> bool:
    return bool(python_bin and _has_package_in_venv(python_bin, "multi_turboquant"))


def detect_binary(env_key: str, explicit_paths: list[str], cmd_names: list[str]) -> str | None:
    env_val = os.environ.get(env_key)
    if env_val and os.path.isfile(env_val):
        return env_val
    for p in explicit_paths:
        if os.path.isfile(p):
            return p
    for name in cmd_names:
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def _default_download_dir() -> str:
    if IS_WINDOWS:
        if os.path.isdir(r"F:\models"):
            return r"F:\models"
        for letter in "DEFGHIJK":
            existing = Path(f"{letter}:\\CosmicVLLM\\models")
            if existing.is_dir():
                return str(existing)
        try:
            free_gb = shutil.disk_usage(str(default_data_dir())).free / (1024 ** 3)
            if free_gb < 20.0:
                drv = _best_windows_data_drive(25.0)
                if drv is not None:
                    target = drv / "CosmicVLLM" / "models"
                    target.mkdir(parents=True, exist_ok=True)
                    return str(target)
        except OSError:
            pass
    target = default_data_dir() / "models"
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def _default_strata_data_dir() -> str:
    if IS_WINDOWS and os.path.isdir(r"F:\strata-data"):
        return r"F:\strata-data"
    if IS_WINDOWS:
        try:
            free_gb = shutil.disk_usage(str(default_data_dir())).free / (1024 ** 3)
            if free_gb < 15.0:
                drv = _best_windows_data_drive(15.0)
                if drv is not None:
                    return str(drv / "CosmicVLLM" / "engine-data")
        except OSError:
            pass
    return str(default_data_dir() / "engine-data")


CN_RELAY_ORIGINS: tuple[str, ...] = (
    "https://xn--api-o99fw79b.com",
    "https://cosmicagi.cn",
    "https://cosmicagi.online",
)
GLOBAL_RELAY_ORIGINS: tuple[str, ...] = (
    "https://cosmicagi.online",
    "https://cosmicagi.cn",
    "https://xn--api-o99fw79b.com",
)
BUILTIN_RELAY_ORIGINS: frozenset[str] = frozenset(CN_RELAY_ORIGINS) | frozenset(GLOBAL_RELAY_ORIGINS)
BUILTIN_RELAY_WS_URLS: frozenset[str] = frozenset(
    f"{o.replace('https://', 'wss://', 1)}/vllm-tunnel/_ws" for o in BUILTIN_RELAY_ORIGINS
)


def resolve_relay_origins(site: str | None = None, configured_origin: str = "") -> list[str]:
    """Return ordered relay HTTP origins with CN/Global routing and automatic failover.

    - Custom non-builtin origins (e.g., self-hosted or test servers) are respected exclusively.
    - For site == "cn", prioritizes https://xn--api-o99fw79b.com -> https://cosmicagi.cn -> https://cosmicagi.online.
    - For site == "global" (default), preserves https://cosmicagi.online -> https://cosmicagi.cn -> https://xn--api-o99fw79b.com.
    """
    clean = (configured_origin or "").strip().rstrip("/")
    if clean and clean not in BUILTIN_RELAY_ORIGINS:
        return [clean]
    s_key = "cn" if (site or "").strip().lower() == "cn" else "global"
    return list(CN_RELAY_ORIGINS if s_key == "cn" else GLOBAL_RELAY_ORIGINS)


def _origin_to_ws(origin: str) -> str:
    clean = (origin or "").strip().rstrip("/")
    if clean.startswith("https://"):
        return "wss://" + clean[len("https://"):] + "/vllm-tunnel/_ws"
    if clean.startswith("http://"):
        return "ws://" + clean[len("http://"):] + "/vllm-tunnel/_ws"
    return f"wss://{clean}/vllm-tunnel/_ws"


def _ws_to_origin(ws_url: str) -> str:
    clean = (ws_url or "").strip()
    if clean.startswith("wss://"):
        rest = clean[len("wss://"):]
        scheme = "https://"
    elif clean.startswith("ws://"):
        rest = clean[len("ws://"):]
        scheme = "http://"
    else:
        return "https://cosmicagi.online"
    host = rest.split("/", 1)[0]
    return f"{scheme}{host}"


def resolve_tunnel_ws_candidates(
    site: str | None = None,
    configured_ws: str = "",
    configured_origin: str = "",
) -> list[tuple[str, str]]:
    """Return ordered (ws_url, public_origin) pairs for reverse tunnel connections with automatic failover."""
    clean_ws = (configured_ws or "").strip()
    clean_origin = (configured_origin or "").strip().rstrip("/")
    if clean_ws and clean_ws not in BUILTIN_RELAY_WS_URLS:
        pub = clean_origin if (clean_origin and clean_origin not in BUILTIN_RELAY_ORIGINS) else _ws_to_origin(clean_ws)
        return [(clean_ws, pub)]
    origins = resolve_relay_origins(site, clean_origin)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for origin in origins:
        ws = _origin_to_ws(origin)
        if ws not in seen:
            seen.add(ws)
            out.append((ws, origin))
    return out


@dataclass
class CosmicConfig:
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 1234
    api_key: str = ""
    api_keys: list[dict[str, Any]] = field(default_factory=list)
    default_mode: str = "balanced"
    preferred_hub: str = "modelscope"
    hf_mirror: str = "https://hf-mirror.com"
    download_dir: str = field(default_factory=_default_download_dir)
    model_dirs: list[str] = field(default_factory=default_model_dirs)
    # Internal engine binary overrides (never exposed externally)
    freetoken_bin: str = ""
    strata_bin: str = ""
    strata_data_dir: str = field(default_factory=_default_strata_data_dir)
    vllm_python: str = ""
    llamacpp_bin: str = ""
    kt_bin: str = ""
    cosmic_mlx_bin: str = ""
    volta_vf_bin: str = ""
    cosmic_hyper_bin: str = ""
    # Runtime & add-on settings
    turboquant_enabled: bool = True
    turboquant_preset: str = "iso4"
    speculative_enabled: bool = True
    speculative_method: str = "auto"
    gpu_unlock_linux_enabled: bool = False
    volta_revive_enabled: bool = True
    v100_enforce_eager: bool = True
    preferred_cuda_path: str = ""
    preferred_cuda_version: str = ""
    tailscale_expose: bool = True
    context_length: int = 32768
    gpu_memory_utilization: float = 0.88
    # Built-in zero-login reverse tunnel & cloud compute account binding
    device_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tunnel_enabled: bool = False
    tunnel_id: str = field(default_factory=lambda: secrets.token_hex(5))
    tunnel_secret: str = field(default_factory=lambda: secrets.token_hex(16))
    tunnel_relay_ws: str = "wss://cosmicagi.online/vllm-tunnel/_ws"
    tunnel_public_origin: str = "https://cosmicagi.online"
    auto_bind_cloud: bool = False  # retired legacy setting, never enables account control
    channel_owner: str = ""
    channel_label: str = "Cosmic Factory"
    channel_epoch: int = 0
    dashboard_pin: str = field(default_factory=lambda: f"{secrets.randbelow(900000) + 100000}")
    dashboard_pin_version: int = 1
    dashboard_password_hash: str = ""
    cosmic_account: dict[str, Any] = field(default_factory=dict)
    # Desktop lifecycle & background residency preferences
    close_to_tray: bool = True
    auto_start: bool = False
    auto_restore_last_model: bool = True
    last_loaded_model: dict[str, Any] = field(default_factory=dict)

    def effective_site(self) -> str:
        acc = self.cosmic_account or {}
        s = str(acc.get("site") or "").strip().lower()
        return s if s in ("cn", "global") else ""

    def relay_origins(self, site: str | None = None) -> list[str]:
        s = (site or self.effective_site() or "global").strip().lower()
        return resolve_relay_origins(s, self.tunnel_public_origin)

    def tunnel_ws_candidates(self, site: str | None = None) -> list[tuple[str, str]]:
        s = (site or self.effective_site() or "global").strip().lower()
        return resolve_tunnel_ws_candidates(s, self.tunnel_relay_ws, self.tunnel_public_origin)

    def resolved_binaries(self) -> dict[str, str | None]:
        managed_roots: list[Path] = [default_runtimes_dir(), default_data_dir() / "runtimes"]
        if IS_WINDOWS:
            for letter in "DEFGHIJK":
                alt = Path(f"{letter}:\\cosmicvllm-runtimes")
                if alt.is_dir() and alt not in managed_roots:
                    managed_roots.append(alt)
        managed_vllm_py = str(Path.home() / ".config" / "CosmicVLLM" / "py-venv" / "bin" / "python3")
        vllm_candidates = [
            "/opt/cosmicvllm/runtime/vllm/bin/python3",
            *[str(r / "vllm" / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python3")) for r in managed_roots],
        ]
        if _has_package_in_venv(managed_vllm_py, "vllm"):
            vllm_candidates.append(managed_vllm_py)
        std_exe = "llama-server.exe" if IS_WINDOWS else "llama-server"
        project_root = Path(__file__).resolve().parent.parent

        ft_candidates = [
            # Atomic activation link for Linux. Explicit overrides still win and
            # a missing link falls through to the previous flat installation.
            *[str(r / "turbo/current/bin/ft") for r in managed_roots if IS_LINUX],
            *[str(r / "turbo" / ("Scripts" if IS_WINDOWS else "bin") / ("ft.exe" if IS_WINDOWS else "ft")) for r in managed_roots],
            *([str(r / "turbo" / "Scripts" / "ft.cmd") for r in managed_roots] if IS_WINDOWS else []),
            "/opt/cosmicvllm/runtime/turbo/bin/ft",
        ]
        st_candidates = [
            *[str(r / "compress" / "control" / "strata.py") for r in managed_roots],
            *[str(r / "compress" / "bin" / ("strata.cmd" if IS_WINDOWS else "strata")) for r in managed_roots],
            "/opt/cosmicvllm/runtime/compress/bin/strata",
        ]
        llama_candidates = [
            str(project_root / "runtime" / "standard" / std_exe),
            str(project_root.parent / "runtime" / "standard" / std_exe),
            str(project_root.parent / "metal-core" / std_exe),
            str(project_root / "desktop" / ".py-runtime-cache" / "mac-metal" / std_exe),
            *[str(r / "standard" / std_exe) for r in managed_roots],
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            "/opt/cosmicvllm/runtime/standard/llama-server",
            *discover_lmstudio_llama_server(),
        ]
        mlx_candidates = [
            *[str(r / "cosmic-mlx-venv" / "bin" / "rapid-mlx") for r in managed_roots],
            *[str(r / "cosmic-mlx-venv" / "bin" / "vllm-mlx") for r in managed_roots],
            *[str(r / "cosmic-mlx-venv" / "bin" / "mlx_lm.server") for r in managed_roots],
            str(Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "rapid-mlx"),
            str(Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "vllm-mlx"),
            str(Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "mlx_lm.server"),
            "/opt/homebrew/bin/rapid-mlx",
        ]
        mlx_py_candidates = [
            *[str(r / "cosmic-mlx-venv" / "bin" / "python3") for r in managed_roots],
            str(Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "python3"),
        ]
        kt_candidates = [
            *[str(r / "universe" / "bin" / "ktransformers") for r in managed_roots],
            "/opt/cosmicvllm/runtime/universe/bin/ktransformers",
            "/usr/local/bin/ktransformers",
        ]
        volta_candidates = [
            str(Path.home() / ".local" / "bin" / "vf"),
            *[str(r / "volta" / "bin" / "vf") for r in managed_roots],
            "/opt/cosmicvllm/runtime/volta/bin/vf",
            "/usr/local/bin/vf",
        ]
        hyper_candidates = [
            *[str(r / "hyper" / "apps" / "ninfer-serve") for r in managed_roots],
            *[str(r / "hyper" / "bin" / "ninfer-serve") for r in managed_roots],
            "/opt/cosmicvllm/runtime/hyper/apps/ninfer-serve",
            "/opt/cosmicvllm/runtime/hyper/bin/ninfer-serve",
            "/usr/local/bin/ninfer-serve",
        ]
        if IS_WINDOWS:
            ft_candidates.append(r"F:\ft-venv-cu130\Scripts\ft.exe")
            local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            st_candidates.extend([
                str(Path(local_app) / "Programs" / "Strata" / "control" / "strata.py"),
                str(Path(local_app) / "Programs" / "Strata" / "control" / "bin" / "strata.cmd"),
            ])
            llama_candidates.append(r"F:\llama-cuda\llama-server.exe")
            if _has_package_in_venv(r"F:\ft-venv-cu130\Scripts\python.exe", "vllm"):
                vllm_candidates.append(r"F:\ft-venv-cu130\Scripts\python.exe")

        return {
            "freetoken": self.freetoken_bin or detect_binary(
                "COSMIC_TURBO_BIN",
                ft_candidates,
                [],
            ),
            "strata": self.strata_bin or detect_binary(
                "COSMIC_COMPRESS_BIN",
                st_candidates,
                [],
            ),
            "vllm_python": self.vllm_python or detect_binary(
                "COSMIC_VLLM_PYTHON",
                vllm_candidates,
                [],
            ),
            "llamacpp": self.llamacpp_bin or detect_binary(
                "COSMIC_LLAMACPP_BIN",
                llama_candidates,
                ["llama-server", "llama-server.exe"],
            ),
            "cosmic_mlx": self.cosmic_mlx_bin or detect_binary(
                "COSMIC_MLX_BIN",
                mlx_candidates,
                ["rapid-mlx", "vllm-mlx"] if IS_MACOS else [],
            ),
            "cosmic_mlx_python": detect_binary(
                "COSMIC_MLX_PYTHON",
                mlx_py_candidates,
                [],
            ) if IS_MACOS else None,
            "kt": self.kt_bin or detect_binary(
                "COSMIC_UNIVERSE_BIN",
                kt_candidates,
                ["ktransformers"],
            ),
            "volta_vf": self.volta_vf_bin or detect_binary(
                "COSMIC_VOLTA_BIN",
                volta_candidates,
                ["vf"] if (not IS_WINDOWS and not IS_MACOS) else [],
            ),
            "cosmic_hyper": self.cosmic_hyper_bin or detect_binary(
                "COSMIC_HYPER_BIN",
                hyper_candidates,
                ["ninfer-serve"] if (not IS_WINDOWS and not IS_MACOS) else [],
            ),
            "tailscale": detect_binary(
                "COSMIC_TAILSCALE_BIN",
                [
                    r"C:\Program Files\Tailscale\tailscale.exe",
                    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
                    "/opt/homebrew/bin/tailscale",
                    "/usr/bin/tailscale",
                    "/usr/local/bin/tailscale",
                ],
                ["tailscale", "tailscale.exe"],
            ),
        }


class ConfigStore:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "config.json"
        self._lock = threading.RLock()
        self.config = self._load()

    def _load(self) -> CosmicConfig:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
                valid = {k: v for k, v in raw.items() if k in CosmicConfig.__dataclass_fields__}
                cfg = CosmicConfig(**valid)
                # Upgrade only a saved international login. Do not force a
                # disk write just for the alias or guess a missing region.
                account = cfg.cosmic_account
                if (isinstance(account, dict) and account.get("site") == "global"
                        and account.get("origin") == "https://cosmicapi.cn"):
                    cfg.cosmic_account = {**account, "origin": "https://cosmicapi.online"}
                dirty = False
                if not cfg.device_id:
                    cfg.device_id = uuid.uuid4().hex[:16]
                    dirty = True
                if not cfg.tunnel_id:
                    cfg.tunnel_id = secrets.token_hex(5)
                    dirty = True
                if not cfg.tunnel_secret:
                    cfg.tunnel_secret = secrets.token_hex(16)
                    dirty = True
                if not cfg.dashboard_pin or not cfg.dashboard_pin.isdigit() or not (4 <= len(cfg.dashboard_pin) <= 6):
                    cfg.dashboard_pin = f"{secrets.randbelow(900000) + 100000}"
                    dirty = True
                # Auto-discover existing LM Studio model folders for upgraded installs
                for extra_dir in _lmstudio_model_roots():
                    if extra_dir not in cfg.model_dirs:
                        cfg.model_dirs.append(extra_dir)
                        dirty = True
                if dirty:
                    self.save(cfg)
                return cfg
            except Exception:
                pass
        cfg = CosmicConfig()
        self.save(cfg)
        return cfg

    def save(self, cfg: CosmicConfig | None = None) -> CosmicConfig:
        with self._lock:
            pending = cfg if cfg is not None else self.config
            fd, name = tempfile.mkstemp(dir=self.data_dir, prefix=".config-")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(asdict(pending), f, indent=2, ensure_ascii=False)
                os.replace(name, self.path)
            finally:
                Path(name).unlink(missing_ok=True)
            self.config = pending
            return pending

    def locked(self):
        """Serialize read-modify-write operations across the local configuration."""
        return self._lock

    def update(self, patch: dict[str, Any]) -> CosmicConfig:
        with self._lock:
            data = asdict(self.config)
            for k, v in patch.items():
                if k in CosmicConfig.__dataclass_fields__:
                    data[k] = v
            return self.save(CosmicConfig(**data))
