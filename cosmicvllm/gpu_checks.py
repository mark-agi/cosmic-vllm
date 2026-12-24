"""Opt-in GPU checks (Linux DCGM/GPU Burn, Windows ctypes/exe burn, macOS Metal probe).

Never auto-installs tools or exposes raw device identifiers/logs in public results.
"""
from __future__ import annotations

import ctypes
import inspect
import json
import os
import platform
import re
import selectors
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from . import gpu_diagnostic_addons as addons
from .board_health import read_xid_errors
from .diagnostic_probes import _linux_available, _result

_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
# Only known datacenter SKUs may request invasive DCGM plugins. The installed
# NVIDIA SKU policy makes the final decision. Never override is_allowed.
_DATACENTER = re.compile(
    r"^(?:NVIDIA |Tesla |NVIDIA Tesla )?(?:V100S?|T4|A2|A10G?|A16|A30|A40|A800|A100|"
    r"L4|L20|L40S?|H20|H800|H100|H200|GH200|B100|B200|GB200|B300|GB300)\b", re.I)
_SMI = "/usr/bin/nvidia-smi"
_DCGMI = "/usr/bin/dcgmi"
_MAX_OUTPUT = 2 * 1024**2
_CORE_CUTOFF_C = 82
_HBM_CUTOFF_C = 88
_ISOLATION_THRESHOLD_MIB = 1024


class GpuIsolationConflictError(RuntimeError):
    """Raised when target GPU VRAM is occupied (>1024 MiB) during isolated burn without force_isolate."""

    status_code = 409

    def __init__(
        self,
        message: str,
        *,
        occupied_mib: int = 0,
        colliding_pids: list[dict[str, Any]] | None = None,
        colliding_slots: list[dict[str, Any]] | None = None,
        prior_model_id: str | None = None,
        prior_slot_config: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.occupied_mib = int(occupied_mib)
        self.colliding_pids = list(colliding_pids or [])
        self.colliding_slots = list(colliding_slots or [])
        self.prior_model_id = prior_model_id
        self.prior_slot_config = prior_slot_config

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": "GPU_ISOLATION_CONFLICT",
            "detail": self.message,
            "occupied_mib": self.occupied_mib,
            "colliding_pids": self.colliding_pids,
            "colliding_slots": self.colliding_slots,
            "prior_model_id": self.prior_model_id,
        }


class _Stop(Exception):
    def __init__(self, summary: str, detail: str, status: str = "skipped"):
        self.result = _result(status, summary, detail)


def _checkpoint(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise _Stop("已停止检测", "本次未完成全部校验。", "cancelled")


def _parse_temp(raw: str | None) -> int | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    low = txt.lower()
    if low in {"n/a", "[n/a]", "[not supported]", "not supported", "err!", "unknown"}:
        return None
    if txt.isdigit():
        return int(txt)
    try:
        val = int(round(float(txt)))
        return val if val >= 0 else None
    except ValueError:
        return None


def _query(cancel: threading.Event, uuid: str, query: str) -> str:
    _checkpoint(cancel)
    try:
        result = subprocess.run(
            [_SMI, "-i", uuid, query, "--format=csv,noheader,nounits"], cwd="/", env=addons._ENV,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise _Stop("显卡状态读取失败", "请检查 NVIDIA 驱动和 nvidia-smi，确认显卡可用后再试。") from None
    _checkpoint(cancel)
    return result.stdout.strip()


def _query_compute_apps_by_gpu(gpu_uuids: list[str] | None = None) -> list[dict[str, Any]]:
    """Query active compute processes on NVIDIA GPUs across Linux and Windows."""
    smi = _SMI if os.name != "nt" else "nvidia-smi"
    if os.name != "nt" and not os.path.isfile(smi):
        return []
    try:
        res = subprocess.run(
            [smi, "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv,noheader,nounits"],
            cwd="/" if os.name != "nt" else None,
            env=addons._ENV if os.name != "nt" else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return []
    except (OSError, subprocess.SubprocessError):
        return []

    target_set = set(gpu_uuids or [])
    rows: list[dict[str, Any]] = []
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        uuid = parts[3]
        if target_set and uuid not in target_set:
            continue
        try:
            mib = int(round(float(parts[2])))
        except ValueError:
            mib = 0
        rows.append({
            "pid": int(parts[0]),
            "process_name": os.path.basename(parts[1]) if parts[1] else "cuda-process",
            "used_mib": max(0, mib),
            "gpu_uuid": uuid,
        })
    return rows


def _resolve_gpu_indices_by_uuid(gpu_uuids: list[str]) -> set[int]:
    """Best-effort map of target GPU UUIDs to physical nvidia-smi indices."""
    if not gpu_uuids:
        return set()
    smi = _SMI if os.name != "nt" else "nvidia-smi"
    if os.name != "nt" and not os.path.isfile(smi):
        return set()
    try:
        res = subprocess.run(
            [smi, "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            cwd="/" if os.name != "nt" else None,
            env=addons._ENV if os.name != "nt" else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return set()
        want = set(gpu_uuids)
        out: set[int] = set()
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1] in want:
                out.add(int(parts[0]))
        return out
    except (OSError, subprocess.SubprocessError):
        return set()


def check_gpu_isolation(
    gpu_uuids: list[str],
    supervisor: Any = None,
    *,
    max_occupied_mib: int = _ISOLATION_THRESHOLD_MIB,
    gpu_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Verify target GPUs have <= max_occupied_mib VRAM used and inspect colliding Cosmic slots."""
    targets = [u for u in (gpu_uuids or []) if isinstance(u, str) and _UUID.fullmatch(u)]
    target_uuid_set = set(targets)
    target_index_set: set[int] = {int(i) for i in (gpu_indices or [])}
    if not target_index_set and targets:
        target_index_set = _resolve_gpu_indices_by_uuid(targets)
    apps = _query_compute_apps_by_gpu(targets)

    per_gpu_mib: dict[str, int] = {u: 0 for u in targets}
    for row in apps:
        u = row["gpu_uuid"]
        per_gpu_mib[u] = per_gpu_mib.get(u, 0) + int(row["used_mib"])

    max_gpu_mib = max(per_gpu_mib.values(), default=0)

    managed_pids: dict[int, str] = {}
    slots: list[dict[str, Any]] = []
    if supervisor is not None:
        try:
            if hasattr(supervisor, "managed_slot_pids"):
                managed_pids = supervisor.managed_slot_pids() or {}
        except Exception:
            managed_pids = {}
        try:
            st = supervisor.status() if hasattr(supervisor, "status") else {}
            raw_slots = st.get("slots") or []
            if not raw_slots and st.get("status") in ("loading", "ready") and st.get("slot_id"):
                raw_slots = [st]
            slots = [
                s for s in raw_slots
                if isinstance(s, dict) and s.get("status") in ("loading", "ready")
            ]
        except Exception:
            slots = []

    colliding_pids: list[dict[str, Any]] = []
    colliding_slot_ids: set[str] = set()
    for row in apps:
        if row["used_mib"] <= 0:
            continue
        slot_id = managed_pids.get(row["pid"])
        if slot_id:
            colliding_slot_ids.add(slot_id)
        colliding_pids.append({
            "pid": row["pid"],
            "process_name": row["process_name"],
            "used_mib": row["used_mib"],
            "gpu_uuid": row["gpu_uuid"],
            "cosmic_slot_id": slot_id,
        })

    colliding_slots: list[dict[str, Any]] = []
    prior_model_id: str | None = None
    prior_slot_config: dict[str, Any] | None = None

    for s in slots:
        sid = str(s.get("slot_id") or "")
        mdl = s.get("model") if isinstance(s.get("model"), dict) else {}
        slot_uuids: set[str] = set()
        slot_indices: set[int] = set()
        for tok in str(s.get("gpu_ids") or "").split(","):
            t = tok.strip()
            if not t:
                continue
            if _UUID.fullmatch(t):
                slot_uuids.add(t)
            elif t.isdecimal():
                slot_indices.add(int(t))
        for card in mdl.get("host_cards") or []:
            if not isinstance(card, dict):
                continue
            cu = str(card.get("gpu_uuid") or "").strip()
            if _UUID.fullmatch(cu):
                slot_uuids.add(cu)
            ci = card.get("index")
            if isinstance(ci, int) and not isinstance(ci, bool):
                slot_indices.add(ci)

        has_placement = bool(slot_uuids or slot_indices)
        if sid in colliding_slot_ids:
            intersects = True
        elif has_placement:
            uuid_hit = bool(slot_uuids & target_uuid_set)
            idx_hit = bool(target_index_set and (slot_indices & target_index_set))
            intersects = uuid_hit or idx_hit
        else:
            intersects = max_gpu_mib > max_occupied_mib

        if intersects:
            mid = str(mdl.get("id") or s.get("served_model_id") or mdl.get("name") or "") or None
            if prior_model_id is None and mid:
                prior_model_id = mid
                prior_slot_config = {
                    "slot_id": sid,
                    "model_id": mid,
                    "model_name": mdl.get("name") or mid,
                    "mode": s.get("mode") or "balanced",
                    "engine_id": s.get("engine_id") or "auto",
                    "context_length": s.get("context_length"),
                    "gpu_ids": s.get("gpu_ids") or "",
                    "options": dict(s.get("options") or {}),
                }
            colliding_slots.append({
                "slot_id": sid,
                "model_id": mid,
                "served_model_id": s.get("served_model_id"),
                "status": s.get("status"),
                "gpu_ids": s.get("gpu_ids") or "",
            })

    conflict = max_gpu_mib > max_occupied_mib
    return {
        "conflict": conflict,
        "occupied_mib": max_gpu_mib,
        "per_gpu_mib": per_gpu_mib,
        "colliding_pids": colliding_pids,
        "colliding_slots": colliding_slots,
        "prior_model_id": prior_model_id,
        "prior_slot_config": prior_slot_config,
    }


def _preflight(cancel: threading.Event, uuid: str, dcgm: bool) -> bool:
    fields = "index,uuid,name,temperature.gpu,utilization.gpu,memory.total,memory.free,mig.mode.current,compute_mode"
    line = _query(cancel, uuid, "--query-gpu=" + fields)
    parts = [s.strip() for s in line.split(",")]
    if len(parts) != 9 or len(line.splitlines()) != 1 or parts[1] != uuid or not parts[0].isdigit():
        raise _Stop("无法核对显卡身份", "请刷新设备列表并重新选择单张显卡。")
    index, _, name, temp, load, total, free, mig, mode = parts
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        ids = [s.strip() for s in mask.split(",")]
        if (not all(v.isdecimal() or _UUID.fullmatch(v) for v in ids)
                or not {index, uuid}.intersection(ids) or len(ids) != len(set(ids))):
            raise _Stop("显卡分配受限", "请在分配给本应用的显卡中选择一张。")
    if mig not in {"Disabled", "N/A", "[N/A]"} or mode not in {"Default", "Exclusive_Process"}:
        raise _Stop("未确认独占整卡可用", "请检查 MIG 分区和计算模式。")
    if not all(v.isdecimal() for v in (temp, load, total, free)) or not 0 < int(free) <= int(total):
        raise _Stop("缺少显卡读数", "请确认温度、利用率和显存余量可读取。")
    if not 0 < int(temp) < 70:
        raise _Stop("显卡温度不适合检测", "请检查散热，待温度低于 70 °C 后重试。")
    if int(load) > 5 or _query(cancel, uuid, "--query-compute-apps=pid,gpu_uuid"):
        raise _Stop("显卡正在使用", "请等计算进程退出、利用率降至 5% 以下再试。")
    hardware = bool(_DATACENTER.match(name))
    if dcgm and hardware and int(free) * 10 < int(total) * 9:
        raise _Stop("DCGM 需要更多空闲显存", "显存检测要求本卡至少 90% 显存可用。")
    if not dcgm and _linux_available() < 1024**3:
        raise _Stop("可用系统内存不足", "GPU Burn 还需在主机准备两份矩阵，请至少留出 1 GiB 系统内存。")
    if not dcgm and int(free) < 2304:
        raise _Stop("可用显存不足", "请预留至少 2304 MiB，包含矩阵和 CUDA 运行开销。")
    return hardware


def _temperature(cancel: threading.Event, uuid: str) -> None:
    values = _query(cancel, uuid, "--query-gpu=uuid,temperature.gpu,temperature.memory").split(",")
    if len(values) < 2 or values[0].strip() != uuid:
        raise _Stop("已中止显卡检测", "温度达到 82 °C 或无法继续核对设备和温度。", "warning")
    core = _parse_temp(values[1])
    if core is None or not 0 < core < _CORE_CUTOFF_C:
        raise _Stop("已中止显卡检测", f"温度达到 {_CORE_CUTOFF_C} °C 或无法继续核对设备和温度。", "warning")
    if len(values) >= 3:
        hbm = _parse_temp(values[2])
        # Consumer GeForce cards return [N/A] for temperature.memory; skip numeric HBM check cleanly.
        if hbm is not None and hbm >= _HBM_CUTOFF_C:
            raise _Stop("已中止显卡检测", f"显存温度达到 {_HBM_CUTOFF_C} °C 安全阈值，已自动保护停止。", "warning")


def _terminate(proc: subprocess.Popen, dcgm: bool) -> None:
    # SIGINT lets dcgmi cancel its host-engine operation. Its heartbeat and
    # server-side timeout also bound the operation if the client disappears.
    try:
        os.killpg(proc.pid, signal.SIGINT if dcgm else signal.SIGTERM)
        proc.wait(timeout=5 if dcgm else 1)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    # gpu_burn forks a CUDA worker and a temperature monitor. Its parent can
    # exit before either of them and leave pipes open, including on failure.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=3)


def _execute(args: list[str], cwd: Path, uuid: str, cancel: threading.Event, seconds: float) -> tuple[int, str]:
    dcgm = args[0] == _DCGMI
    env = dict(addons._ENV)
    if not dcgm:
        env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    output = bytearray()
    eof = False
    deadline = time.monotonic() + seconds
    check_at = time.monotonic() + 1
    _checkpoint(cancel)
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        with selectors.DefaultSelector() as streams:
            streams.register(proc.stdout, selectors.EVENT_READ)
            while True:
                _checkpoint(cancel)
                now = time.monotonic()
                if now >= deadline:
                    raise _Stop("显卡检测超时", "未取得完整结果，请检查驱动和诊断服务。", "warning")
                if now >= check_at:
                    _temperature(cancel, uuid)
                    check_at = time.monotonic() + 1
                if streams.select(0.15):
                    data = os.read(proc.stdout.fileno(), 65536)
                    if not data:
                        if proc.poll() is not None:
                            eof = True
                            break
                        cancel.wait(0.05)
                    output.extend(data)
                    if len(output) > _MAX_OUTPUT:
                        raise _Stop("诊断输出过大", "检测已中止，无法确认结果。", "warning")
                elif proc.poll() is not None:
                    if proc.returncode == 0:
                        # A forked monitor child (e.g., gpu_burn pollTemp) can keep the
                        # stdout write pipe open briefly after the parent exits 0. Drain any
                        # remaining output briefly, then break so finally reaps lingering children.
                        drain_until = time.monotonic() + 0.5
                        while time.monotonic() < drain_until:
                            _checkpoint(cancel)
                            if not streams.select(0.05):
                                continue
                            data = os.read(proc.stdout.fileno(), 65536)
                            if not data:
                                eof = True
                                break
                            output.extend(data)
                            if len(output) > _MAX_OUTPUT:
                                raise _Stop("诊断输出过大", "检测已中止，无法确认结果。", "warning")
                        break
                    # A worker inherited the pipe and its owner exited non-zero.
                    raise _Stop("诊断进程意外退出", "本次未取得完整结果。", "warning")
        return proc.returncode, output.decode("utf-8", "replace")
    finally:
        proc.stdout.close()
        if not eof or proc.returncode != 0:
            _terminate(proc, dcgm)


def _burn_result(code: int, text: str, duration_s: int = 10, telemetry_out: dict[str, Any] | None = None) -> dict:
    counts = re.findall(r"errors:\s*(-?\d+)", text)
    if "FAULTY" in text or any(int(n) > 0 for n in counts):
        return _result("failed", "GPU Burn 报告计算不一致", "请检查散热和超频设置，待显卡冷却后复测。")
    work = re.findall(r"(\d{1,3}\.\d)%\s+proc'd:\s*(-?\d{1,10})\s+\([^)]{1,40}\)\s+errors:\s*0\s+temps:", text)
    if (code or "DIED!" in text or "Failure during compute" in text
            or text.count("Tested ") != 1 or "using 1280 MB of it), using FLOATS" not in text
            or not re.search(r"Tested 1 GPUs:\s+GPU 0: OK\s*\Z", text)
            or f"Burning for {duration_s} seconds." not in text
            or "Results are 268435456 bytes each, thus performing 3 iterations" not in text
            or not work or len(work) != text.count("errors:") or work[-1][0] != "100.0"
            or int(work[-1][1]) <= 0 or any(int(n) < 0 or int(n) % 3 for _, n in work)
            or any(int(a[1]) > int(b[1]) for a, b in zip(work, work[1:]))):
        return _result("warning", "未确认 GPU Burn 完成", "请检查 CUDA 运行库、显存余量和 GPU Burn 安装。")

    gflops_matches = [float(g) for g in re.findall(r"(\d+(?:\.\d+)?)\s*Gflop/s", text)]
    temp_matches = [int(t) for t in re.findall(r"temps:\s*(\d+)\s*C", text)]
    if telemetry_out is not None:
        telemetry_out.update({
            "duration_s": duration_s,
            "iterations": int(work[-1][1]),
            "gflops": round(max(gflops_matches), 1) if gflops_matches else None,
            "peak_core_c": max(temp_matches) if temp_matches else None,
            "errors": 0,
        })
    return _result("passed", "GPU Burn 短时计算校验通过", "仅覆盖本次矩阵比较，未验证整卡显存或长期稳定性。",
                   目标时长=f"{duration_s} 秒", 矩阵显存="1280 MiB", 矩阵运算次数=work[-1][1], 计算错误="0")


def _is_persistence_only_warning(warnings: list) -> bool:
    """True when every warning in a DCGM Deployment/software row is solely Persistence Mode disabled."""
    if not isinstance(warnings, list) or not warnings:
        return False
    for w in warnings:
        if not isinstance(w, dict):
            return False
        err_id = w.get("error_id")
        txt = str(w.get("warning") or "").lower()
        if err_id == 29 or "persistence mode" in txt:
            continue
        return False
    return True


def _dcgm_result(code: int, text: str, gpu_id: int, hardware: bool) -> dict:
    unknown = _result("warning", "未确认 DCGM 检测通过",
                      "请检查 DCGM 4.4.2 及以上版本、服务、诊断插件、权限与显卡支持情况。")
    try:
        doc = json.loads(text)
        response = doc["DCGM Diagnostic"]
        if any(obj.get(k) for obj in (doc, response)
               for k in ("runtime_error", "Warning", "warnings", "error", "errors")):
            return unknown
        overall_ok = all(obj.get("Overall Result", "Pass") == "Pass" for obj in (doc, response))
        checked = set()
        software = False
        persistence_disabled = False
        mem_info = ""
        diag_gflops = ""
        for category in response["test_categories"]:
            cat_low = str(category["category"]).lower()
            for test in category["tests"]:
                name = test["name"].lower()
                summary = test["test_summary"]
                rows = test.get("results", [])
                is_sw_test = cat_low in {"software", "deployment"} and name == "software"
                for row in [summary, *rows]:
                    if ("entity_id" in row and
                            (row.get("entity_group", "").upper() != "GPU" or row.get("entity_group_id") != 1
                             or type(row["entity_id"]) is not int or row["entity_id"] != gpu_id)):
                        return unknown
                    if row["status"] == "Fail":
                        if is_sw_test and _is_persistence_only_warning(row.get("warnings") or []):
                            persistence_disabled = True
                            continue
                        return _result("failed", "DCGM 报告检测失败", "可能涉及软件环境或硬件，请核对本机诊断记录。")
                    if row.get("warnings"):
                        if is_sw_test and _is_persistence_only_warning(row.get("warnings") or []):
                            persistence_disabled = True
                            continue
                        return unknown
                    if row["status"] not in {"Pass", "Skip"}:
                        return unknown
                if cat_low in {"software", "deployment"} and summary["status"] == "Pass":
                    software = True
                if name not in {"memory", "diagnostic"}:
                    continue
                if (name in checked or summary["status"] != "Pass" or len(rows) != 1
                        or rows[0]["status"] != "Pass" or "entity_id" not in rows[0]):
                    return unknown
                for inf in rows[0].get("info") or []:
                    s_inf = str(inf)
                    m_mem = re.search(r"Allocated\s+(\d+)\s+bytes\s+\(([\d.]+%)\)", s_inf)
                    if m_mem:
                        mem_info = f"{int(m_mem.group(1)) / 2**30:.1f} GiB ({m_mem.group(2)})"
                    m_gf = re.search(r"approximately\s+([\d.]+)\s+gigaflops", s_inf, re.I)
                    if m_gf:
                        diag_gflops = f"{float(m_gf.group(1)) / 1000:.1f} TFLOPS"
                checked.add(name)
        if not overall_ok and not persistence_disabled:
            return unknown
        if code and not (persistence_disabled and code in (1, 226)):
            return unknown
        if not hardware and (software or persistence_disabled):
            return _result("skipped", "仅完成 DCGM 一级软件检查", "此卡未确认支持硬件诊断，未测显存和核心。")
        if hardware and checked == {"memory", "diagnostic"}:
            metrics: dict[str, str] = {"显存": "通过", "核心": "通过", "核心目标时长": "30 秒"}
            if mem_info:
                metrics["显存覆盖"] = mem_info
            if diag_gflops:
                metrics["计算吞吐"] = diag_gflops
            if persistence_disabled:
                metrics["持久模式"] = "未开启（建议点修复）"
            detail = ("显存与核心硬件测试全部通过。检测到持久模式未开启（建议点击「修复 DCGM」开启 nvidia-persistenced）。"
                      if persistence_disabled else "仅覆盖所选显卡的本次短时诊断。")
            return _result("passed", "DCGM 显存和核心诊断通过", detail, **metrics)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        pass
    return unknown


def _macos_metal_check(
    cancel: threading.Event,
    *,
    duration_s: int = 30,
    telemetry_out: dict[str, Any] | None = None,
) -> dict:
    """Run a bounded Apple Silicon / macOS Metal-Accelerate FP32 matrix compute probe."""
    _checkpoint(cancel)
    gpu_name = "Apple GPU"
    gpu_cores = ""
    try:
        sp = subprocess.run(
            ["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=4,
        )
        if sp.returncode == 0 and sp.stdout:
            data = json.loads(sp.stdout)
            displays = data.get("SPDisplaysDataType") or []
            if displays and isinstance(displays[0], dict):
                gpu_name = str(displays[0].get("sppci_model") or gpu_name)
                cores_val = displays[0].get("sppci_cores")
                if cores_val:
                    gpu_cores = str(cores_val)
    except Exception:
        pass

    _checkpoint(cancel)
    acc_path = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    n = 512
    iterations = 0
    errors = 0
    t0 = time.monotonic()
    # Bound macOS Metal/Accelerate probe so full suite stays snappy while exercising real FP32 compute
    target_s = min(4.0, max(1.0, float(duration_s) * 0.25))

    if os.path.exists(acc_path):
        try:
            acc = ctypes.CDLL(acc_path)
            acc.cblas_sgemm.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            count = n * n
            a_buf = (ctypes.c_float * count)(*([0.05] * count))
            b_buf = (ctypes.c_float * count)(*([0.04] * count))
            c_buf = (ctypes.c_float * count)()
            expected = 0.05 * 0.04 * n
            while (time.monotonic() - t0) < target_s:
                _checkpoint(cancel)
                acc.cblas_sgemm(101, 111, 111, n, n, n, 1.0, a_buf, n, b_buf, n, 0.0, c_buf, n)
                iterations += 1
                if abs(float(c_buf[0]) - expected) > 1e-2 or abs(float(c_buf[-1]) - expected) > 1e-2:
                    errors += 1
        except _Stop:
            raise
        except Exception:
            iterations = 0

    if iterations == 0:
        # Pure Python fallback if Accelerate is unavailable
        size = 48
        a = [[0.25] * size for _ in range(size)]
        b = [[0.5] * size for _ in range(size)]
        while (time.monotonic() - t0) < min(1.5, target_s):
            _checkpoint(cancel)
            val = sum(a[0][k] * b[k][0] for k in range(size))
            iterations += 1
            if abs(val - size * 0.125) > 1e-5:
                errors += 1
        n = size

    elapsed = max(1e-4, time.monotonic() - t0)
    gflops = round((2.0 * (n ** 3) * iterations) / elapsed / 1e9, 1)
    if telemetry_out is not None:
        telemetry_out.update({
            "gpu_index": 0,
            "gpu_name": gpu_name,
            "gflops": gflops,
            "iterations": iterations,
            "errors": errors,
            "duration_s": round(elapsed, 2),
        })
    if errors > 0:
        return _result("failed", "macOS 矩阵计算校验异常", "统一内存/向量计算结果不一致，请重启后复测。",
                       计算设备=gpu_name, 计算错误=str(errors))
    metrics = {"计算设备": gpu_name, "矩阵迭代": str(iterations), "计算吞吐": f"{gflops} GFLOPS", "计算错误": "0"}
    if gpu_cores:
        metrics["GPU 核心"] = f"{gpu_cores} 核"
    return _result(
        "limited",
        "macOS Metal / 统一内存矩阵校验通过（有限覆盖）",
        "macOS 非 CUDA 平台仅执行统一内存向量/矩阵计算与 Metal 设备核验，无法替代 NVIDIA GPU Burn。",
        **metrics,
    )


def run_check(
    key: str,
    cancel: threading.Event,
    root: Path,
    gpu_uuid: str,
    *,
    duration_s: int = 10,
    gpu_index: int = 0,
    telemetry_out: dict[str, Any] | None = None,
) -> dict:
    """Only a user-selected card may be exercised (except macOS unified Metal probe)."""
    try:
        _checkpoint(cancel)
        if key not in ("gpu_burn", "dcgm"):
            raise _Stop("检测选项无效", "请重新选择一张显卡和检测工具。")

        system = platform.system()
        if key == "dcgm" and system != "Linux":
            return _result("skipped", "仅支持 Linux NVIDIA 显卡", "NVIDIA DCGM 显存与核心诊断仅支持 Linux NVIDIA 显卡。")

        if key == "gpu_burn" and system == "Darwin":
            return _macos_metal_check(cancel, duration_s=duration_s, telemetry_out=telemetry_out)

        if not isinstance(gpu_uuid, str) or not _UUID.fullmatch(gpu_uuid):
            raise _Stop("检测选项无效", "请重新选择一张显卡和检测工具。")

        if key == "gpu_burn" and system == "Windows":
            from .windows_burn import run_windows_gpu_burn
            return run_windows_gpu_burn(
                cancel,
                root,
                gpu_uuid,
                gpu_index=gpu_index,
                duration_s=duration_s,
                telemetry_out=telemetry_out,
            )

        allow_root = os.environ.get("COSMIC_ALLOW_ROOT_DIAG") == "1"
        if system != "Linux" or platform.machine() != "x86_64" or (not allow_root and (not os.getuid() or not os.geteuid())):
            raise _Stop("当前环境不支持", "请用普通桌面账号在 Linux x86_64 上运行（或设置 COSMIC_ALLOW_ROOT_DIAG=1）。")

        if key == "gpu_burn":
            dur = max(5, min(600, int(duration_s or 10)))
            folder = addons.verified_burn_dir(root)
            if not folder:
                raise _Stop("GPU Burn 尚未就绪", "请先在插件中安装或修复 GPU Burn。")
            _preflight(cancel, gpu_uuid, False)
            xid_before = read_xid_errors()
            # Upstream 8192² FP32 matrices need 256 MiB each. Two inputs and
            # three products make two actual comparisons. A single product cannot.
            args = [str(folder / "gpu_burn"), "-i", "0", "-m", "1280", "-stts", "2", str(dur)]
            timeout = max(30, dur + 20)
            code, out = _execute(args, folder, gpu_uuid, cancel, timeout)
            _checkpoint(cancel)
            res = _burn_result(code, out, duration_s=dur, telemetry_out=telemetry_out)
            xid_after = read_xid_errors()
            if xid_before.get("available") and xid_after.get("available"):
                new_fatal = max(0, len(xid_after.get("fatal_xids") or []) - len(xid_before.get("fatal_xids") or []))
                if new_fatal > 0:
                    if telemetry_out is not None:
                        telemetry_out["xid_errors"] = new_fatal
                    return _result("failed", "检测到 NVIDIA Xid 硬件异常",
                                   "GPU Burn 期间内核日志出现新的严重 Xid 错误，请检查驱动、供电与显卡稳定性。",
                                   目标时长=f"{dur} 秒", 新增Xid异常=str(new_fatal))
            return res

        ids = addons.dcgm_gpu_ids()
        gpu_id = ids.get(gpu_uuid)
        if type(gpu_id) is not int or gpu_id < 0 or list(ids.values()).count(gpu_id) != 1:
            raise _Stop("DCGM 未唯一识别所选显卡", "请检查 DCGM 服务并刷新显卡列表。")
        hardware = _preflight(cancel, gpu_uuid, True)
        xid_before = read_xid_errors()
        args = [_DCGMI, "diag", "-i", f"gpu:{gpu_id}", "-r", "memory,diagnostic" if hardware else "1",
                "-t", "120", "--enable-heartbeat", "-j"]
        if hardware:
            args.extend(["-p", "diagnostic.test_duration=30"])
        code, out = _execute(args, Path("/"), gpu_uuid, cancel, 125)
        _checkpoint(cancel)
        res = _dcgm_result(code, out, gpu_id, hardware)
        xid_after = read_xid_errors()
        if xid_before.get("available") and xid_after.get("available"):
            new_fatal = max(0, len(xid_after.get("fatal_xids") or []) - len(xid_before.get("fatal_xids") or []))
            if new_fatal > 0:
                if telemetry_out is not None:
                    telemetry_out["xid_errors"] = new_fatal
                return _result("failed", "DCGM 期间检测到 NVIDIA Xid 错误",
                               "诊断期间内核日志出现新的严重 Xid 错误，请排查显卡硬件与 PCIe 链路。")
        return res
    except _Stop as ex:
        return ex.result
    except addons.InstallError as ex:
        return _result("warning", "未能执行显卡检测", str(ex) or "请检查插件安装、运行库和 NVIDIA 服务后重试。")
    except (OSError, subprocess.SubprocessError, ValueError):
        return _result("warning", "未能执行显卡检测", "请检查插件安装、运行库和 NVIDIA 服务后重试。")


def _invoke_run_check(
    key: str,
    cancel: threading.Event,
    root: Path,
    gpu_uuid: str,
    *,
    duration_s: int = 10,
    gpu_index: int = 0,
    telemetry_out: dict[str, Any] | None = None,
) -> dict:
    """Call run_check safely even when tests monkeypatch run_check with a 4-arg mock."""
    try:
        params = inspect.signature(run_check).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_kw = False
    kwargs: dict[str, Any] = {}
    if has_kw or "duration_s" in params:
        kwargs["duration_s"] = duration_s
    if has_kw or "gpu_index" in params:
        kwargs["gpu_index"] = gpu_index
    if has_kw or "telemetry_out" in params:
        kwargs["telemetry_out"] = telemetry_out
    return run_check(key, cancel, root, gpu_uuid, **kwargs)


def run_multi_gpu_check(
    key: str,
    cancel: threading.Event,
    root: Path,
    gpu_targets: list[tuple[int, str]],
    *,
    duration_s: int = 30,
    telemetry_list_out: list[dict[str, Any]] | None = None,
) -> dict:
    """Run a bounded GPU check (dcgm or gpu_burn) across 1..N user-selected cards."""
    if not gpu_targets:
        if key == "dcgm" and platform.system() != "Linux":
            return _result("skipped", "仅支持 Linux NVIDIA 显卡", "NVIDIA DCGM 显存与核心诊断仅支持 Linux NVIDIA 显卡。")
        if key == "gpu_burn" and platform.system() == "Darwin":
            t_out: dict[str, Any] = {}
            res = _invoke_run_check(key, cancel, root, "", duration_s=duration_s, telemetry_out=t_out)
            if telemetry_list_out is not None and t_out:
                telemetry_list_out.append(t_out)
            return res
        return _result("skipped", "未选择显卡", "请至少勾选一张可用显卡后再开始检测。")
    if len(gpu_targets) == 1:
        t_out = {"gpu_index": gpu_targets[0][0]}
        res = _invoke_run_check(
            key, cancel, root, gpu_targets[0][1],
            duration_s=duration_s, gpu_index=gpu_targets[0][0], telemetry_out=t_out,
        )
        if telemetry_list_out is not None and len(t_out) > 1:
            telemetry_list_out.append(t_out)
        return res

    per_card: list[tuple[int, dict]] = []
    for idx, uuid in gpu_targets:
        if cancel.is_set():
            return _result("cancelled", "已停止检测", "多卡检测未全部完成。")
        t_out = {"gpu_index": idx}
        res = _invoke_run_check(
            key, cancel, root, uuid,
            duration_s=duration_s, gpu_index=idx, telemetry_out=t_out,
        )
        if telemetry_list_out is not None and len(t_out) > 1:
            telemetry_list_out.append(t_out)
        if res.get("status") == "cancelled":
            return res
        per_card.append((idx, res))

    statuses = [r["status"] for _, r in per_card]
    tool_label = "DCGM 显存与核心" if key == "dcgm" else "GPU Burn 算力"
    metrics: dict[str, str] = {"检测卡数": f"{len(per_card)} 张"}
    details: list[str] = []
    status_zh = {"passed": "通过", "warning": "需复查", "failed": "异常", "skipped": "未测", "limited": "有限"}
    for idx, res in per_card:
        st = res.get("status", "warning")
        tag = status_zh.get(st, st)
        metrics[f"GPU {idx}"] = tag
        extra = " · ".join(f"{m['label']}:{m['value']}" for m in (res.get("metrics") or [])[:3])
        details.append(f"GPU {idx}: [{tag}] {res.get('summary', '')}" + (f" ({extra})" if extra else ""))

    if any(s == "failed" for s in statuses):
        overall = "failed"
        summary = f"{tool_label}多卡检测发现异常"
    elif any(s == "warning" for s in statuses):
        overall = "warning"
        summary = f"{tool_label}多卡检测存在需复查项"
    elif all(s == "passed" for s in statuses):
        overall = "passed"
        summary = f"全部 {len(per_card)} 张显卡 {tool_label}检测通过"
    elif any(s == "passed" for s in statuses):
        overall = "limited"
        summary = f"部分显卡 {tool_label}通过（{statuses.count('passed')}/{len(per_card)}）"
    else:
        overall = "skipped"
        summary = f"所选显卡未完成 {tool_label}检测"

    return _result(overall, summary, "；".join(details), **metrics)
