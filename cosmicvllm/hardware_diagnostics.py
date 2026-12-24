"""Bounded local hardware diagnostic runner and redacted telemetry snapshot persistence."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import inspect
import json
import os
from pathlib import Path
import platform
import re
import threading
import time
from typing import Any
import uuid

from .board_health import read_health
from .config import default_data_dir, default_runtimes_dir
from .diagnostic_probes import cpu_check, memory_check, disk_check

STEPS = {
    "all": ("dcgm", "gpu_burn", "memory", "cpu", "psu", "health", "disk", "board"),
    "gpu": ("dcgm", "gpu_burn"),
    "psu": ("psu",),
    "gpu_burn": ("gpu_burn",),
    "dcgm": ("dcgm",),
    "cpu": ("cpu",),
    "memory": ("memory",),
    "disk": ("health", "disk"),
    "board": ("board",),
}
ACTIVE = {"running", "stopping"}
_DIAGNOSTICS_LATEST_NAME = "latest.json"


@dataclass
class DiagnosticTelemetrySnapshot:
    job_id: str
    scope: str
    state: str
    started_at: int
    finished_at: int
    elapsed_ms: int
    platform: str
    gpu_burn_duration_s: int = 30
    gpu_burn_isolated: bool = False
    prior_model_id: str | None = None
    prior_slot_config: dict[str, Any] | None = None
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    gpus: list[dict[str, Any]] = field(default_factory=list)
    psu: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    cpu: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _redact_telemetry_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure persisted telemetry never retains user home paths, tokens, or credentials."""
    clean = copy.deepcopy(data)
    cfg = clean.get("prior_slot_config")
    if isinstance(cfg, dict):
        for secret_k in ("api_key", "access_token", "token", "path", "model_path"):
            cfg.pop(secret_k, None)
    return clean


def _telemetry_path(data_dir: Path | None) -> Path:
    base = Path(data_dir) if data_dir is not None else default_data_dir()
    return base / "diagnostics" / _DIAGNOSTICS_LATEST_NAME


def persist_latest_telemetry(snapshot: dict[str, Any], data_dir: Path | None = None) -> Path | None:
    """Atomically persist redacted diagnostic telemetry to <data_dir>/diagnostics/latest.json."""
    try:
        target = _telemetry_path(data_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(target.parent, 0o700)
            except OSError:
                pass
        payload = json.dumps(_redact_telemetry_dict(snapshot), ensure_ascii=False, indent=2)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, target)
        return target
    except OSError:
        return None


def load_latest_telemetry(data_dir: Path | None = None) -> dict[str, Any] | None:
    """Load the latest persisted diagnostic telemetry snapshot if present and valid."""
    try:
        target = _telemetry_path(data_dir)
        if not target.is_file():
            return None
        doc = json.loads(target.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def _darwin_local_directory(real: Path) -> bool:
    """Verify real is on a local APFS/HFS/exFAT/MSDOS mount on macOS without subprocesses."""
    try:
        import ctypes
        import ctypes.util

        libc_path = ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib"
        libc = ctypes.CDLL(libc_path)

        class _StatFS(ctypes.Structure):
            _fields_ = [
                ("f_bsize", ctypes.c_uint32),
                ("f_iosize", ctypes.c_int32),
                ("f_blocks", ctypes.c_uint64),
                ("f_bfree", ctypes.c_uint64),
                ("f_bavail", ctypes.c_uint64),
                ("f_files", ctypes.c_uint64),
                ("f_ffree", ctypes.c_uint64),
                ("f_fsid", ctypes.c_int32 * 2),
                ("f_owner", ctypes.c_uint32),
                ("f_type", ctypes.c_uint32),
                ("f_flags", ctypes.c_uint32),
                ("f_fssubtype", ctypes.c_uint32),
                ("f_fstypename", ctypes.c_char * 16),
                ("f_mntonname", ctypes.c_char * 1024),
                ("f_mntfromname", ctypes.c_char * 1024),
                ("f_flags_ext", ctypes.c_uint32),
                ("f_reserved", ctypes.c_uint32 * 7),
            ]

        st = _StatFS()
        if libc.statfs(os.fsencode(str(real)), ctypes.byref(st)) != 0:
            return False
        mnt_local = 0x00001000
        fstype = st.f_fstypename.decode("ascii", "ignore").lower()
        return bool(st.f_flags & mnt_local) and fstype in {"apfs", "hfs", "exfat", "msdos"}
    except Exception:
        return False


def _local_directory(path: Path) -> bool:
    """Skip UNC, mapped shares, non-disk mounts and unknown filesystem types."""
    try:
        if not path.is_absolute() or str(path).startswith(("//", "\\\\")):
            return False
        if os.name == "nt":
            import ctypes
            drive_type = ctypes.windll.kernel32.GetDriveTypeW
            drive_type.argtypes = [ctypes.c_wchar_p]
            if drive_type(path.anchor) not in (2, 3):
                return False
            real = path.resolve(strict=True)
            return not real.anchor.startswith("\\\\") and drive_type(real.anchor) in (2, 3)
        real = path.resolve(strict=True)
        best, kind = -1, ""
        try:
            with open("/proc/self/mountinfo", encoding="utf8", errors="replace") as mounts:
                for row in mounts:
                    left, _, right = row.partition(" - ")
                    mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), left.split()[4]))
                    if len(mount.parts) >= best and real.is_relative_to(mount):
                        best, kind = len(mount.parts), right.split()[0]
            return kind in {"ext2", "ext3", "ext4", "btrfs", "xfs", "zfs", "f2fs", "exfat", "vfat", "ntfs", "ntfs3", "bcachefs"}
        except FileNotFoundError:
            if platform.system() == "Darwin":
                return _darwin_local_directory(real)
            return False
    except (IndexError, OSError, RuntimeError, ValueError):
        return False


def _skipped(summary: str, detail: str = "") -> dict:
    return {"status": "skipped", "summary": summary, "detail": detail, "metrics": []}


def _storage(cancel: threading.Event, directory: Path) -> dict:
    if not _local_directory(directory):
        return _skipped("未确认本地磁盘", "请选择已连接的本地目录。网络盘、内存盘和无法识别的文件系统会跳过写入。")
    return disk_check(cancel, directory)


def _extract_metric_map(result: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in result.get("metrics") or []:
        if isinstance(item, dict) and item.get("label"):
            out[str(item["label"])] = str(item.get("value") or "")
    return out


class HardwareDiagnostics:
    """One active job per local host process. Persists redacted latest telemetry."""

    def __init__(self, data_dir: Path | None = None):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._owner = None
        self._data_dir = Path(data_dir) if data_dir is not None else None
        self._job: dict[str, Any] = {"state": "idle"}

    def snapshot(self, owner) -> dict:
        with self._lock:
            if owner != self._owner:
                return {"state": "idle"}
            return copy.deepcopy(self._job)

    def latest_telemetry(self, data_dir: Path | None = None) -> dict[str, Any] | None:
        with self._lock:
            if isinstance(self._job.get("telemetry"), dict):
                return copy.deepcopy(self._job["telemetry"])
        return load_latest_telemetry(data_dir or self._data_dir)

    def stop(self, owner, job_id: str) -> dict | None:
        with self._lock:
            if owner != self._owner or self._job.get("id") != job_id:
                return None
            if self._job["state"] in ACTIVE:
                self._job["state"] = "stopping"
                self._cancel.set()
            return copy.deepcopy(self._job)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel.set()

    def start(
        self,
        owner,
        scope: str,
        volume: str,
        directory: Path,
        *,
        gpu_uuid: str = "",
        gpu_index: int | None = None,
        gpu_targets: list[tuple[int, str]] | None = None,
        gpu_tool: str = "auto",
        psu_duration_s: int = 35,
        gpu_burn_duration_s: int = 30,
        gpu_burn_isolated: bool = False,
        force_isolate: bool = False,
        supervisor: Any = None,
        data_dir: Path | None = None,
    ) -> dict | None:
        if scope not in STEPS:
            raise ValueError(f"Unsupported diagnostic scope: {scope}")
        system = platform.system()
        if system not in {"Windows", "Linux", "Darwin"}:
            raise NotImplementedError
        burn_dur = int(gpu_burn_duration_s)
        if not 5 <= burn_dur <= 600:
            raise ValueError("gpu_burn_duration_s 必须在 5 到 600 秒之间。")

        resolved_gpus: list[tuple[int, str]] = list(gpu_targets or [])
        if not resolved_gpus and gpu_uuid:
            resolved_gpus = [(gpu_index if gpu_index is not None else 0, gpu_uuid)]

        if scope in {"gpu_burn", "dcgm"} and system != "Darwin" and not resolved_gpus:
            raise NotImplementedError

        isolated_mode = bool(gpu_burn_isolated or scope == "gpu_burn")
        if isolated_mode:
            base_steps = ["gpu_burn"]
        elif scope == "gpu":
            if gpu_tool == "dcgm":
                base_steps = ["dcgm"]
            elif gpu_tool == "gpu_burn":
                base_steps = ["gpu_burn"]
            elif gpu_tool == "both":
                base_steps = ["dcgm", "gpu_burn"]
            elif system == "Linux":
                from . import gpu_diagnostic_addons as addons
                auto_steps = []
                if addons._which("dcgmi"):
                    auto_steps.append("dcgm")
                if addons.verified_burn_dir(default_runtimes_dir()):
                    auto_steps.append("gpu_burn")
                base_steps = auto_steps or ["dcgm", "gpu_burn"]
            else:
                base_steps = ["dcgm", "gpu_burn"]
        elif scope == "all":
            base_steps = list(STEPS["all"])
            if gpu_tool == "dcgm":
                base_steps = [s for s in base_steps if s != "gpu_burn"]
            elif gpu_tool == "gpu_burn":
                base_steps = [s for s in base_steps if s != "dcgm"]
        else:
            base_steps = list(STEPS[scope])

        # Capture prior loaded model info before any forced ejection
        prior_model_id: str | None = None
        prior_slot_config: dict[str, Any] | None = None
        if supervisor is not None:
            try:
                st = supervisor.status()
                mdl = st.get("model") if isinstance(st.get("model"), dict) else {}
                if st.get("status") in ("loading", "ready") and (mdl.get("id") or st.get("served_model_id")):
                    prior_model_id = str(mdl.get("id") or st.get("served_model_id"))
                    prior_slot_config = {
                        "slot_id": st.get("slot_id"),
                        "model_id": prior_model_id,
                        "model_name": mdl.get("name") or prior_model_id,
                        "mode": st.get("mode") or "balanced",
                        "engine_id": st.get("engine_id") or "auto",
                        "context_length": st.get("context_length"),
                        "gpu_ids": st.get("gpu_ids") or "",
                        "options": dict(st.get("options") or {}),
                    }
            except Exception:
                pass

        # Isolated GPU Burn preflight & force_isolate conflict guard
        if isolated_mode and resolved_gpus and system in {"Linux", "Windows"}:
            from .gpu_checks import GpuIsolationConflictError, check_gpu_isolation

            target_uuids = [u for _, u in resolved_gpus]
            target_indices = [i for i, _ in resolved_gpus]
            try:
                iso_params = inspect.signature(check_gpu_isolation).parameters
                iso_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in iso_params.values())
            except (TypeError, ValueError):
                iso_params, iso_var_kw = {}, False
            iso_kw: dict[str, Any] = {}
            if iso_var_kw or "supervisor" in iso_params:
                iso_kw["supervisor"] = supervisor
            if iso_var_kw or "max_occupied_mib" in iso_params:
                iso_kw["max_occupied_mib"] = 1024
            if iso_var_kw or "gpu_indices" in iso_params:
                iso_kw["gpu_indices"] = target_indices

            iso = check_gpu_isolation(target_uuids, **iso_kw)
            if iso.get("prior_model_id"):
                prior_model_id = iso["prior_model_id"]
                prior_slot_config = iso.get("prior_slot_config")
            if iso.get("conflict"):
                if not force_isolate:
                    raise GpuIsolationConflictError(
                        "目标显卡当前显存占用超过 1024 MiB，无法执行独占 GPU Burn；"
                        "请先卸载模型或启用强制隔离（force_isolate=true）。",
                        occupied_mib=iso["occupied_mib"],
                        colliding_pids=iso["colliding_pids"],
                        colliding_slots=iso["colliding_slots"],
                        prior_model_id=prior_model_id,
                        prior_slot_config=prior_slot_config,
                    )
                if supervisor is not None and iso.get("colliding_slots"):
                    for slot_info in iso["colliding_slots"]:
                        sid = slot_info.get("slot_id")
                        try:
                            supervisor.eject(slot_id=sid)
                        except Exception:
                            pass
                    # Re-verify VRAM release briefly after slot ejection
                    for _ in range(12):
                        iso_after = check_gpu_isolation(target_uuids, **iso_kw)
                        if not iso_after.get("conflict"):
                            break
                        time.sleep(0.25)
                    else:
                        raise GpuIsolationConflictError(
                            "已卸载 Cosmic 模型实例，但目标显卡仍有外部进程占用超过 1024 MiB 显存。",
                            occupied_mib=iso_after["occupied_mib"],
                            colliding_pids=iso_after["colliding_pids"],
                            colliding_slots=iso_after["colliding_slots"],
                            prior_model_id=prior_model_id,
                            prior_slot_config=prior_slot_config,
                        )
                elif iso.get("occupied_mib", 0) > 1024:
                    raise GpuIsolationConflictError(
                        "目标显卡被非托管外部进程占用超过 1024 MiB 显存，无法安全执行独占 GPU Burn。",
                        occupied_mib=iso["occupied_mib"],
                        colliding_pids=iso["colliding_pids"],
                        colliding_slots=iso["colliding_slots"],
                        prior_model_id=prior_model_id,
                        prior_slot_config=prior_slot_config,
                    )

        steps = tuple(base_steps)
        persist_dir = Path(data_dir) if data_dir is not None else (
            self._data_dir if self._data_dir is not None else (directory if volume == "data" else default_data_dir())
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("service closing")
            if self._job["state"] in ACTIVE:
                return None
            self._owner = owner
            self._cancel = threading.Event()
            self._job = {
                "state": "running",
                "id": uuid.uuid4().hex,
                "scope": scope,
                "volume": volume,
                "started_at": int(time.time()),
                "elapsed_ms": 0,
                "current": steps[0],
                "steps": list(steps),
                "results": [],
                "gpu_burn_duration_s": burn_dur,
                "gpu_burn_isolated": isolated_mode,
                "prior_model_id": prior_model_id,
            }
            if gpu_uuid:
                self._job["gpu_index"] = gpu_index
            if resolved_gpus:
                self._job["gpu_indices"] = [idx for idx, _ in resolved_gpus]
            try:
                threading.Thread(
                    target=self._run,
                    args=(
                        steps, directory, gpu_uuid, resolved_gpus, psu_duration_s,
                        burn_dur, isolated_mode, prior_model_id, prior_slot_config, persist_dir,
                    ),
                    daemon=not (gpu_uuid or resolved_gpus or scope == "psu"),
                    name="factory-hardware-check",
                ).start()
            except RuntimeError:
                self._job = {"state": "idle"}
                raise
            return copy.deepcopy(self._job)

    def _run(
        self,
        steps: tuple[str, ...],
        directory: Path,
        gpu_uuid: str,
        gpu_targets: list[tuple[int, str]] | None = None,
        psu_duration_s: int = 35,
        gpu_burn_duration_s: int = 30,
        gpu_burn_isolated: bool = False,
        prior_model_id: str | None = None,
        prior_slot_config: dict[str, Any] | None = None,
        persist_dir: Path | None = None,
    ) -> None:
        begin = time.monotonic()
        health = None
        completed = False
        targets = list(gpu_targets or ([] if not gpu_uuid else [(0, gpu_uuid)]))
        gpu_telemetry: list[dict[str, Any]] = []
        psu_telemetry: dict[str, Any] = {}
        stage_records: dict[str, dict[str, Any]] = {}
        cpu_tel: dict[str, Any] = {}
        mem_tel: dict[str, Any] = {}
        errors_tel: dict[str, Any] = {
            "ecc_ue_delta": 0,
            "edac_ce_delta": 0,
            "edac_ue_delta": 0,
            "xid_errors": 0,
            "whea_errors": 0,
        }

        try:
            for key in steps:
                with self._lock:
                    if self._cancel.is_set():
                        break
                    self._job["current"] = key
                started = time.monotonic()
                try:
                    if key in {"gpu_burn", "dcgm"}:
                        from .gpu_checks import run_check, run_multi_gpu_check
                        burn_dur = max(5, min(600, int(gpu_burn_duration_s)))
                        if len(targets) > 1:
                            t_list: list[dict[str, Any]] = []
                            try:
                                m_params = inspect.signature(run_multi_gpu_check).parameters
                                m_kw_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in m_params.values())
                            except (TypeError, ValueError):
                                m_params, m_kw_var = {}, False
                            m_kw: dict[str, Any] = {}
                            if (m_kw_var or "duration_s" in m_params) and key == "gpu_burn":
                                m_kw["duration_s"] = burn_dur
                            if m_kw_var or "telemetry_list_out" in m_params:
                                m_kw["telemetry_list_out"] = t_list
                            result = run_multi_gpu_check(key, self._cancel, default_runtimes_dir(), targets, **m_kw)
                            gpu_telemetry.extend(t_list)
                        elif targets or (key == "gpu_burn" and platform.system() == "Darwin"):
                            t_uuid = targets[0][1] if targets else ""
                            t_idx = targets[0][0] if targets else 0
                            t_single: dict[str, Any] = {}
                            try:
                                r_params = inspect.signature(run_check).parameters
                                r_kw_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in r_params.values())
                            except (TypeError, ValueError):
                                r_params, r_kw_var = {}, False
                            r_kw: dict[str, Any] = {}
                            if (r_kw_var or "duration_s" in r_params) and key == "gpu_burn":
                                r_kw["duration_s"] = burn_dur
                            if r_kw_var or "gpu_index" in r_params:
                                r_kw["gpu_index"] = t_idx
                            if r_kw_var or "telemetry_out" in r_params:
                                r_kw["telemetry_out"] = t_single
                            result = run_check(key, self._cancel, default_runtimes_dir(), t_uuid, **r_kw)
                            if t_single:
                                gpu_telemetry.append({"stage": key, "gpu_index": t_idx, **t_single})
                        else:
                            if key == "dcgm" and platform.system() != "Linux":
                                result = _skipped("仅支持 Linux NVIDIA 显卡", "NVIDIA DCGM 显存与核心诊断仅支持 Linux NVIDIA 显卡。")
                            else:
                                result = _skipped("未选择显卡", "请在上方勾选需要检测的显卡后再启动。")
                    elif key == "psu":
                        from .psu_stress import psu_stress_check
                        uuids = [u for _, u in targets]
                        indices = [i for i, _ in targets]
                        try:
                            p_params = inspect.signature(psu_stress_check).parameters
                            p_kw_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in p_params.values())
                        except (TypeError, ValueError):
                            p_params, p_kw_var = {}, False
                        p_kw: dict[str, Any] = {"duration_s": psu_duration_s}
                        if p_kw_var or "gpu_indices" in p_params:
                            p_kw["gpu_indices"] = indices
                        if p_kw_var or "telemetry_out" in p_params:
                            p_kw["telemetry_out"] = psu_telemetry
                        result = psu_stress_check(self._cancel, default_runtimes_dir(), uuids, **p_kw)
                    elif key == "cpu":
                        result = cpu_check(self._cancel)
                        cpu_tel = {"status": result.get("status"), **_extract_metric_map(result)}
                    elif key == "memory":
                        result = memory_check(self._cancel)
                        mem_tel = {"status": result.get("status"), **_extract_metric_map(result)}
                    elif key == "disk":
                        if health is not None and health["disk"]["status"] in {"failed", "warning"}:
                            result = _skipped("系统有磁盘告警", "已跳过写入，请先备份重要文件并检查磁盘。")
                        else:
                            result = _storage(self._cancel, directory)
                    else:
                        if health is None:
                            health = read_health()
                        result = health["disk" if key == "health" else "board"]
                except Exception:
                    # Exceptions can contain account names, directories or raw hardware data.
                    result = _skipped("检测中断", "本项未能取得有效结果，请稍后单独重测。")

                elapsed_item = round((time.monotonic() - started) * 1000)
                with self._lock:
                    if result["status"] == "cancelled":
                        self._cancel.set()
                        break
                    row = {**result, "key": key, "elapsed_ms": elapsed_item}
                    self._job["results"].append(row)
                    self._job["elapsed_ms"] = round((time.monotonic() - begin) * 1000)
                    stage_records[key] = {
                        "status": result.get("status"),
                        "summary": result.get("summary"),
                        "elapsed_ms": elapsed_item,
                        "metrics": result.get("metrics") or [],
                    }
            completed = len(self._job["results"]) == len(steps)
        finally:
            total_elapsed_ms = round((time.monotonic() - begin) * 1000)
            final_state = "cancelled" if self._cancel.is_set() else ("completed" if completed else "error")

            for g_t in gpu_telemetry:
                errors_tel["ecc_ue_delta"] += int(g_t.get("ecc_ue_delta") or 0)
                errors_tel["xid_errors"] += int(g_t.get("xid_errors") or 0)
                errors_tel["whea_errors"] += int(g_t.get("whea_errors") or 0)
            if psu_telemetry:
                errors_tel["ecc_ue_delta"] = max(errors_tel["ecc_ue_delta"], int(psu_telemetry.get("ecc_ue_delta") or 0))
                errors_tel["edac_ce_delta"] = int(psu_telemetry.get("edac_ce_delta") or 0)
                errors_tel["edac_ue_delta"] = int(psu_telemetry.get("edac_ue_delta") or 0)
                errors_tel["xid_errors"] = max(errors_tel["xid_errors"], int(psu_telemetry.get("xid_errors") or 0))
                errors_tel["whea_errors"] = max(errors_tel["whea_errors"], int(psu_telemetry.get("whea_errors") or 0))

            with self._lock:
                tel_snap = DiagnosticTelemetrySnapshot(
                    job_id=str(self._job.get("id") or ""),
                    scope=str(self._job.get("scope") or ""),
                    state=final_state,
                    started_at=int(self._job.get("started_at") or int(time.time())),
                    finished_at=int(time.time()),
                    elapsed_ms=total_elapsed_ms,
                    platform=platform.system(),
                    gpu_burn_duration_s=int(gpu_burn_duration_s),
                    gpu_burn_isolated=bool(gpu_burn_isolated),
                    prior_model_id=prior_model_id,
                    prior_slot_config=prior_slot_config,
                    stages=stage_records,
                    gpus=gpu_telemetry,
                    psu=psu_telemetry,
                    memory=mem_tel,
                    cpu=cpu_tel,
                    errors=errors_tel,
                ).to_dict()
                self._job.update(
                    current=None,
                    elapsed_ms=total_elapsed_ms,
                    state=final_state,
                    telemetry=tel_snap,
                )
            persist_latest_telemetry(tel_snap, persist_dir)
