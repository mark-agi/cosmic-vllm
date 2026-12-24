"""Bounded local Power Supply (PSU) peak & transient pulse stress diagnostic.

Drives simultaneous multi-GPU + multi-core CPU steady peak load followed by
rapid transient load pulses (0 -> Peak -> 0), sampling GPU wattage, power-brake
throttling, core/VRAM temperatures ([N/A]-safe), motherboard voltage rails
(hwmon / IPMI), EDAC ECC, Linux Xid, and Windows WHEA counters, with strict
hard thermal/voltage emergency cutoffs.
"""
from __future__ import annotations

import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import gpu_diagnostic_addons as addons
from .board_health import diff_whea_events, read_whea_status, read_xid_errors
from .diagnostic_probes import _result

_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_SMI = "/usr/bin/nvidia-smi"
_CORE_CUTOFF_C = 82
_HBM_CUTOFF_C = 88
_RAIL_12V_MIN = 11.40
_RAIL_12V_WARN_DROOP_PCT = 3.5


_CPU_BURN_SNIPPET = (
    "import math\n"
    "x = 1.0000001\n"
    "while True:\n"
    "    for _ in range(50000):\n"
    "        x = math.sin(x) * math.cos(x) + 1.0000001\n"
)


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


def _read_gpu_sample(uuids: list[str]) -> dict:
    """Read live per-GPU power, free VRAM, temperature ([N/A]-safe HBM), throttle, and volatile ECC."""
    if not uuids:
        return {"tot_w": 0.0, "max_core": 0, "max_hbm": 0, "min_free_mib": 0, "power_brake": False,
                "thermal_throttle": False, "ecc_ue": 0, "card_count": 0, "ok": True}
    smi = _SMI if os.name != "nt" else "nvidia-smi"
    if os.name != "nt" and not os.path.isfile(smi):
        return {"tot_w": 0.0, "max_core": 0, "max_hbm": 0, "min_free_mib": 0, "power_brake": False,
                "thermal_throttle": False, "ecc_ue": 0, "card_count": 0, "ok": False}
    cmd = [
        smi,
        "-i", ",".join(uuids),
        "--query-gpu=uuid,power.draw,temperature.gpu,temperature.memory,clocks_throttle_reasons.hw_power_brake_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,ecc.errors.uncorrected.volatile.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(
            cmd,
            cwd="/" if os.name != "nt" else None,
            env=addons._ENV if os.name != "nt" else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return {"tot_w": 0.0, "max_core": 0, "max_hbm": 0, "min_free_mib": 0, "power_brake": False,
                    "thermal_throttle": False, "ecc_ue": 0, "card_count": 0, "ok": False}
    except (OSError, subprocess.SubprocessError):
        return {"tot_w": 0.0, "max_core": 0, "max_hbm": 0, "min_free_mib": 0, "power_brake": False,
                "thermal_throttle": False, "ecc_ue": 0, "card_count": 0, "ok": False}

    tot_w = 0.0
    max_core = 0
    max_hbm = 0
    free_vals: list[int] = []
    power_brake = False
    thermal_throttle = False
    ecc_ue = 0
    seen = set()
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7 or parts[0] not in uuids:
            continue
        seen.add(parts[0])
        try:
            tot_w += float(parts[1])
        except ValueError:
            pass
        core_c = _parse_temp(parts[2])
        if core_c is not None:
            max_core = max(max_core, core_c)
        hbm_c = _parse_temp(parts[3])
        if hbm_c is not None:
            max_hbm = max(max_hbm, hbm_c)
        if parts[4].lower() == "active":
            power_brake = True
        if parts[5].lower() == "active":
            thermal_throttle = True
        if parts[6].isdigit():
            ecc_ue += int(parts[6])
        if len(parts) >= 8 and parts[7].isdigit():
            free_vals.append(int(parts[7]))
    return {
        "tot_w": round(tot_w, 1),
        "max_core": max_core,
        "max_hbm": max_hbm,
        "min_free_mib": min(free_vals) if free_vals else 0,
        "power_brake": power_brake,
        "thermal_throttle": thermal_throttle,
        "ecc_ue": ecc_ue,
        "card_count": len(seen),
        "ok": len(seen) == len(uuids),
    }


def _read_voltage_rails() -> dict[str, float]:
    """Read motherboard +12V/+5V/+3.3V rails from hwmon (or non-interactive IPMI if allowed)."""
    rails: dict[str, float] = {}
    if platform.system() != "Linux":
        return rails
    # 1. Zero-privilege hwmon Super I/O voltage labels
    hwmon_root = Path("/sys/class/hwmon")
    try:
        for hw in sorted(hwmon_root.iterdir()):
            name = (hw / "name").read_text(encoding="utf-8", errors="ignore").strip().lower()
            if not re.match(r"nct6|it8|w836|asus_ec|asus_wmi|ipmi", name):
                continue
            for lbl_file in hw.glob("in*_label"):
                lbl = lbl_file.read_text(encoding="utf-8", errors="ignore").strip().upper()
                inp = hw / lbl_file.name.replace("_label", "_input")
                if not inp.is_file():
                    continue
                val_txt = inp.read_text(encoding="utf-8", errors="ignore").strip()
                if not val_txt.isdigit():
                    continue
                volts = int(val_txt) / 1000.0
                if "12V" in lbl and 9.0 <= volts <= 14.0:
                    rails.setdefault("12V", round(volts, 3))
                elif "5V" in lbl and "SB" not in lbl and 3.5 <= volts <= 6.0:
                    rails.setdefault("5V", round(volts, 3))
                elif ("3.3V" in lbl or lbl in ("3V", "+3.3V", "3VCC")) and 2.5 <= volts <= 4.0:
                    rails.setdefault("3.3V", round(volts, 3))
    except OSError:
        pass
    if rails:
        return rails
    # 2. Optional IPMI SDR read (only if current user can read /dev/ipmi0 or passwordless sudo)
    ipmitool = "/usr/bin/ipmitool"
    if os.path.isfile(ipmitool):
        for cmd in ([ipmitool, "sdr", "type", "Voltage"], ["/usr/bin/sudo", "-n", ipmitool, "sdr", "type", "Voltage"]):
            try:
                p = subprocess.run(cmd, env=addons._ENV, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=3)
                if p.returncode != 0:
                    continue
                for line in p.stdout.splitlines():
                    cols = [c.strip() for c in line.split("|")]
                    if len(cols) < 5:
                        continue
                    m = re.search(r"([\d.]+)\s*Volts", cols[4])
                    if not m:
                        continue
                    v = float(m.group(1))
                    key = cols[0].upper()
                    if key in ("12V", "+12V") and 9.0 <= v <= 14.0:
                        rails["12V"] = round(v, 3)
                    elif key in ("5V", "+5V") and 3.5 <= v <= 6.0:
                        rails["5V"] = round(v, 3)
                    elif key in ("3V", "3.3V", "+3.3V") and 2.5 <= v <= 4.0:
                        rails["3.3V"] = round(v, 3)
                if rails:
                    break
            except (OSError, subprocess.SubprocessError):
                continue
    return rails


def _read_edac_counts() -> tuple[int, int]:
    if platform.system() != "Linux":
        return 0, 0
    ce = ue = 0
    root = Path("/sys/devices/system/edac/mc")
    try:
        for mc in root.glob("mc*"):
            c = (mc / "ce_count").read_text(encoding="utf-8", errors="ignore").strip()
            u = (mc / "ue_count").read_text(encoding="utf-8", errors="ignore").strip()
            if c.isdigit():
                ce += int(c)
            if u.isdigit():
                ue += int(u)
    except OSError:
        pass
    return ce, ue


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=2)
    except Exception:
        try:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass


def psu_stress_check(
    cancel: threading.Event,
    root: Path,
    gpu_uuids: list[str] | None = None,
    duration_s: int = 35,
    *,
    gpu_indices: list[int] | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> dict:
    """Run a safe steady-peak + transient-pulse PSU stress test across GPUs + CPU."""
    system = platform.system()
    duration_s = max(15, min(120, int(duration_s or 35)))
    if system == "Darwin":
        # macOS laptops/desktops do not expose ATX PSU rails; bound CPU/pulse duration cleanly
        duration_s = min(duration_s, 20)
    valid_uuids = [u for u in (gpu_uuids or []) if isinstance(u, str) and _UUID.fullmatch(u)]
    valid_uuids = list(dict.fromkeys(valid_uuids))
    resolved_indices = list(gpu_indices or list(range(len(valid_uuids))))

    is_linux = system == "Linux"
    is_windows = system == "Windows"
    burn_dir = addons.verified_burn_dir(root) if (is_linux and valid_uuids) else None
    if valid_uuids and is_linux and not burn_dir:
        return _result(
            "skipped",
            "尚未安装 GPU Burn，无法满载拉起显卡供电",
            "电源压力测试需要 GPU Burn 同步满载所有勾选显卡以检测峰值功率和瞬态脉冲。请先点击「安装 GPU Burn」后再测。",
            勾选显卡=f"{len(valid_uuids)} 张",
        )

    # Preflight GPU idle/temp/VRAM check
    idle_gpu = _read_gpu_sample(valid_uuids)
    if valid_uuids and not idle_gpu["ok"]:
        return _result("skipped", "无法读取所选显卡状态", "请确认 NVIDIA 驱动正常、显卡在线后再进行电源压测。")
    if valid_uuids and idle_gpu["max_core"] >= 70:
        return _result("skipped", "显卡初始温度过高", "待显卡温度降至 70 °C 以下再启动电源满载压测。",
                       当前最高温=f"{idle_gpu['max_core']} °C")
    min_free_mib = int(idle_gpu.get("min_free_mib") or 0)
    if (burn_dir or (is_windows and valid_uuids)) and valid_uuids and 0 < min_free_mib < 1536:
        return _result("skipped", "显卡可用显存不足", "电源满载压测需每张勾选显卡至少预留 1.5 GiB 空闲显存，请先卸载模型或清理显存。",
                       最低空闲显存=f"{min_free_mib} MiB")
    burn_mem_mib = min(4096, max(1024, int(min_free_mib * 0.65))) if min_free_mib > 0 else 2048

    idle_rails = _read_voltage_rails()
    edac_ce0, edac_ue0 = _read_edac_counts()
    xid0 = read_xid_errors() if is_linux else {"available": False, "fatal_xids": []}
    whea0 = read_whea_status() if is_windows else {"available": False, "count": 0}
    ecc_ue0 = idle_gpu["ecc_ue"]

    peak_gpu_w = idle_gpu["tot_w"]
    peak_core = idle_gpu["max_core"]
    peak_hbm = idle_gpu["max_hbm"] or 0
    min_rails = dict(idle_rails)
    power_brake_seen = False
    thermal_throttle_seen = False
    card_drop_seen = False
    abort_reason = ""
    pulses_done = 0

    cpu_workers = max(2, min(24, (os.cpu_count() or 4) // 2 or 2))
    steady_s = max(8, int(duration_s * 0.55))
    pulse_on_s = max(4, min(7, int(duration_s * 0.13)))
    pulse_off_s = 2.5
    pulse_count = 3 if duration_s >= 28 else 2

    def _run_burst(burst_s: int) -> bool:
        nonlocal peak_gpu_w, peak_core, peak_hbm, power_brake_seen, thermal_throttle_seen, card_drop_seen, abort_reason
        if cancel.is_set():
            return False
        cpu_procs: list[subprocess.Popen] = []
        gpu_proc: subprocess.Popen | None = None
        win_job: int | None = None
        try:
            py_exe = sys.executable or "python3"
            cpu_kwargs: dict = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                cpu_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                cpu_kwargs["start_new_session"] = True
            for _ in range(cpu_workers):
                cpu_procs.append(subprocess.Popen([py_exe, "-S", "-c", _CPU_BURN_SNIPPET], **cpu_kwargs))
            if burn_dir and valid_uuids:
                env = dict(addons._ENV, CUDA_VISIBLE_DEVICES=",".join(valid_uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID")
                gpu_proc = subprocess.Popen(
                    [str(burn_dir / "gpu_burn"), "-tc", "-m", str(burn_mem_mib), str(burst_s)],
                    cwd=burn_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            elif is_windows and valid_uuids:
                from .windows_burn import start_windows_burn_process
                gpu_proc, win_job = start_windows_burn_process(
                    valid_uuids, list(range(len(valid_uuids))), burst_s, burn_mem_mib, root
                )

            t0 = time.monotonic()
            while (time.monotonic() - t0) < burst_s + 4:
                if cancel.is_set():
                    return False
                elapsed = time.monotonic() - t0
                if gpu_proc is not None and gpu_proc.poll() is not None:
                    rc = gpu_proc.returncode
                    if elapsed >= max(1.0, burst_s - 1.5) and rc == 0:
                        break
                    abort_reason = f"GPU 满载压测进程提前退出 (code {rc})，可能为显存不足、驱动重置或供电掉卡"
                    return False
                if gpu_proc is None and elapsed >= burst_s:
                    break
                time.sleep(1.5)
                if cancel.is_set():
                    return False
                s = _read_gpu_sample(valid_uuids)
                if valid_uuids and not s["ok"]:
                    card_drop_seen = True
                    abort_reason = "压测中显卡掉线或无法读取（高度疑似供电不足/掉卡）"
                    return False
                peak_gpu_w = max(peak_gpu_w, s["tot_w"])
                peak_core = max(peak_core, s["max_core"])
                s_hbm = s.get("max_hbm")
                if isinstance(s_hbm, (int, float)) and s_hbm > 0:
                    peak_hbm = max(peak_hbm, int(s_hbm))
                if s["power_brake"]:
                    power_brake_seen = True
                    abort_reason = "触发显卡硬件供电制动（HW Power Brake），电源瞬态供电不足或线缆异常"
                    return False
                if s["thermal_throttle"]:
                    thermal_throttle_seen = True
                if s["ecc_ue"] > ecc_ue0:
                    abort_reason = "压测期间出现不可纠正显存 ECC 错误，已紧急停止"
                    return False
                hbm_exceeded = isinstance(s_hbm, (int, float)) and int(s_hbm) >= _HBM_CUTOFF_C
                if s["max_core"] >= _CORE_CUTOFF_C or hbm_exceeded:
                    hbm_str = f" / 显存 {int(s_hbm)}°C" if isinstance(s_hbm, (int, float)) and int(s_hbm) > 0 else ""
                    abort_reason = f"温度达到安全阈值（核心 {s['max_core']}°C{hbm_str}），已自动保护停止"
                    return False
                r = _read_voltage_rails()
                for k, v in r.items():
                    if k not in min_rails or v < min_rails[k]:
                        min_rails[k] = v
                if "12V" in r and r["12V"] < _RAIL_12V_MIN:
                    abort_reason = f"+12V 电压跌破 ATX 下限（{r['12V']:.2f}V < 11.40V），已自动保护停止"
                    return False
        finally:
            _kill_proc(gpu_proc)
            if win_job is not None:
                from .windows_burn import close_win_job_object
                close_win_job_object(win_job)
            if gpu_proc is not None and getattr(gpu_proc, "stdout", None) is not None:
                try:
                    gpu_proc.stdout.close()
                except Exception:
                    pass
            for p in cpu_procs:
                _kill_proc(p)
        return True

    # Phase 1: Sustained combined peak load
    ok = _run_burst(steady_s)
    # Phase 2: Rapid transient load surges (0 -> Peak -> 0 -> Peak)
    if ok and not cancel.is_set():
        for _ in range(pulse_count):
            if cancel.wait(pulse_off_s):
                break
            if not _run_burst(pulse_on_s):
                break
            pulses_done += 1

    if cancel.is_set():
        return _result("cancelled", "已停止电源压测", "本次供电压力测试未完成全部阶段。")

    edac_ce1, edac_ue1 = _read_edac_counts()
    edac_ue_delta = max(0, edac_ue1 - edac_ue0)
    edac_ce_delta = max(0, edac_ce1 - edac_ce0)
    post_gpu = _read_gpu_sample(valid_uuids)
    ecc_ue_delta = max(0, post_gpu["ecc_ue"] - ecc_ue0) if post_gpu["ok"] else 0

    xid_delta = 0
    if is_linux and xid0.get("available"):
        xid1 = read_xid_errors()
        if xid1.get("available"):
            xid_delta = max(0, len(xid1.get("fatal_xids") or []) - len(xid0.get("fatal_xids") or []))

    whea_delta = 0
    if is_windows and whea0.get("available"):
        whea1 = read_whea_status()
        whea_delta = diff_whea_events(whea0, whea1)

    gpu_load_active = bool((burn_dir or is_windows) and valid_uuids)
    combo_label = (
        f"{len(valid_uuids)} 张显卡 + {cpu_workers} 核 CPU"
        if gpu_load_active
        else (f"{cpu_workers} 核 CPU（仅监控 {len(valid_uuids)} 张显卡状态）" if valid_uuids else f"{cpu_workers} 核 CPU")
    )
    metrics: dict[str, str] = {
        "负载组合": combo_label,
        "脉冲冲击": f"{pulses_done}/{pulse_count} 次",
    }
    if valid_uuids:
        metrics["显卡峰值功耗"] = f"{peak_gpu_w:.0f} W"
        temp_str = f"核心 {peak_core} °C" + (f" / 显存 {peak_hbm} °C" if peak_hbm > 0 else "")
        metrics["峰值温度"] = temp_str
    droop_12v_pct = 0.0
    if "12V" in idle_rails and "12V" in min_rails and idle_rails["12V"] > 0:
        droop_v = min_rails["12V"] - idle_rails["12V"]
        droop_12v_pct = abs(droop_v) / idle_rails["12V"] * 100.0
        metrics["+12V 压降"] = f"{idle_rails['12V']:.2f}V → {min_rails['12V']:.2f}V ({droop_v:+.2f}V)"
    if "5V" in idle_rails and "5V" in min_rails:
        metrics["+5V 压降"] = f"{idle_rails['5V']:.2f}V → {min_rails['5V']:.2f}V"
    metrics["供电降频"] = "触发" if power_brake_seen else "无"
    if edac_ue_delta or edac_ce_delta:
        metrics["内存 ECC 增量"] = f"CE +{edac_ce_delta} / UE +{edac_ue_delta}"
    if xid_delta:
        metrics["Xid 新增异常"] = str(xid_delta)
    if whea_delta:
        metrics["WHEA 新增异常"] = str(whea_delta)

    if telemetry_out is not None:
        telemetry_out.update({
            "cpu_workers": cpu_workers,
            "gpu_count": len(valid_uuids),
            "gpu_load_active": gpu_load_active,
            "peak_gpu_w": round(peak_gpu_w, 1),
            "idle_gpu_w": round(float(idle_gpu.get("tot_w") or 0.0), 1),
            "peak_core_c": peak_core,
            "peak_hbm_c": peak_hbm if peak_hbm > 0 else None,
            "idle_rails": dict(idle_rails),
            "min_rails": dict(min_rails),
            "droop_12v_pct": round(droop_12v_pct, 2),
            "power_brake": power_brake_seen,
            "thermal_throttle": thermal_throttle_seen,
            "card_drop": card_drop_seen,
            "pulses_done": pulses_done,
            "pulse_count": pulse_count,
            "ecc_ue_delta": ecc_ue_delta,
            "edac_ce_delta": edac_ce_delta,
            "edac_ue_delta": edac_ue_delta,
            "xid_errors": xid_delta,
            "whea_errors": whea_delta,
        })

    low_gpu_load = bool(gpu_load_active and peak_gpu_w <= idle_gpu["tot_w"] + 15.0)

    if (card_drop_seen or power_brake_seen or ecc_ue_delta > 0 or edac_ue_delta > 0
            or xid_delta > 0 or whea_delta > 0
            or ("12V" in min_rails and min_rails["12V"] < _RAIL_12V_MIN)):
        return _result(
            "failed",
            "电源压测异常：存在供电不稳或硬件保护",
            abort_reason or "高负载或瞬态脉冲期间触发供电告警/硬件错误，建议立即检查电源额定余量、12V 线缆接触与显卡供电口。",
            **metrics,
        )
    if abort_reason or thermal_throttle_seen or droop_12v_pct >= _RAIL_12V_WARN_DROOP_PCT or low_gpu_load:
        return _result(
            "warning",
            "电源压测需复查",
            abort_reason or (
                "压测期间显卡功耗未明显拉升（增幅不足 15 W），未能有效验证满载供电，请检查 GPU Burn 状态与显存占用后复测。"
                if low_gpu_load
                else (
                    f"+12V 电压跌落偏大（{droop_12v_pct:.1f}%），接近警戒线，出货前建议更换更高余量电源并检查供电模组线。"
                    if droop_12v_pct >= _RAIL_12V_WARN_DROOP_PCT
                    else "压测期间出现高温降频，请改善风道散热后复测。"
                )
            ),
            **metrics,
        )
    rail_note = (
        f"+12V 最低 {min_rails['12V']:.2f}V（ATX 规范 11.40–12.60V），"
        if "12V" in min_rails else "主板未开放电压传感器读数（已核验显卡功耗、零 HW Power Brake 降频与零掉卡），"
    )
    return _result(
        "passed",
        "电源峰值与瞬态脉冲压测通过",
        f"{rail_note}持续满载及 {pulses_done} 次瞬态功耗脉冲均稳定通过，未见供电降频、掉卡或 ECC/Xid/WHEA 异常。",
        **metrics,
    )
