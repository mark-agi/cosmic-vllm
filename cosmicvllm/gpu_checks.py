"""Opt-in Linux single-GPU checks. Never install tools or expose device identifiers and logs."""
from __future__ import annotations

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

from . import gpu_diagnostic_addons as addons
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


class _Stop(Exception):
    def __init__(self, summary: str, detail: str, status: str = "skipped"):
        self.result = _result(status, summary, detail)


def _checkpoint(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise _Stop("已停止检测", "本次未完成全部校验。", "cancelled")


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
    values = _query(cancel, uuid, "--query-gpu=uuid,temperature.gpu").split(",")
    if (len(values) != 2 or values[0].strip() != uuid or not values[1].strip().isdecimal()
            or not 0 < int(values[1]) < 82):
        raise _Stop("已中止显卡检测", "温度达到 82 °C 或无法继续核对设备和温度。", "warning")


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
                    # A worker inherited the pipe but its owner exited.
                    raise _Stop("诊断进程意外退出", "本次未取得完整结果。", "warning")
        return proc.returncode, output.decode("utf-8", "replace")
    finally:
        proc.stdout.close()
        if not eof or proc.returncode != 0:
            _terminate(proc, dcgm)


def _burn_result(code: int, text: str) -> dict:
    counts = re.findall(r"errors:\s*(-?\d+)", text)
    if "FAULTY" in text or any(int(n) > 0 for n in counts):
        return _result("failed", "GPU Burn 报告计算不一致", "请检查散热和超频设置，待显卡冷却后复测。")
    work = re.findall(r"(\d{1,3}\.\d)%\s+proc'd:\s*(-?\d{1,10})\s+\([^)]{1,40}\)\s+errors:\s*0\s+temps:", text)
    if (code or "DIED!" in text or "Failure during compute" in text
            or text.count("Tested ") != 1 or "using 1280 MB of it), using FLOATS" not in text
            or not re.search(r"Tested 1 GPUs:\s+GPU 0: OK\s*\Z", text)
            or "Burning for 10 seconds." not in text
            or "Results are 268435456 bytes each, thus performing 3 iterations" not in text
            or not work or len(work) != text.count("errors:") or work[-1][0] != "100.0"
            or int(work[-1][1]) <= 0 or any(int(n) < 0 or int(n) % 3 for _, n in work)
            or any(int(a[1]) > int(b[1]) for a, b in zip(work, work[1:]))):
        return _result("warning", "未确认 GPU Burn 完成", "请检查 CUDA 运行库、显存余量和 GPU Burn 安装。")
    return _result("passed", "GPU Burn 短时计算校验通过", "仅覆盖本次矩阵比较，未验证整卡显存或长期稳定性。",
                   目标时长="10 秒", 矩阵显存="1280 MiB", 矩阵运算次数=work[-1][1], 计算错误="0")


def _dcgm_result(code: int, text: str, gpu_id: int, hardware: bool) -> dict:
    unknown = _result("warning", "未确认 DCGM 检测通过",
                      "请检查 DCGM 4.4.2 及以上版本、服务、诊断插件、权限与显卡支持情况。")
    try:
        doc = json.loads(text)
        response = doc["DCGM Diagnostic"]
        if any(obj.get(k) for obj in (doc, response)
               for k in ("runtime_error", "Warning", "warnings", "error", "errors")):
            return unknown
        if any(obj.get("Overall Result", "Pass") != "Pass" for obj in (doc, response)):
            return unknown
        checked = set()
        software = False
        for category in response["test_categories"]:
            for test in category["tests"]:
                name = test["name"].lower()
                summary = test["test_summary"]
                rows = test.get("results", [])
                for row in [summary, *rows]:
                    if ("entity_id" in row and
                            (row.get("entity_group", "").upper() != "GPU" or row.get("entity_group_id") != 1
                             or type(row["entity_id"]) is not int or row["entity_id"] != gpu_id)):
                        return unknown
                    if row["status"] == "Fail":
                        return _result("failed", "DCGM 报告检测失败", "可能涉及软件环境或硬件，请核对本机诊断记录。")
                    if row.get("warnings") or row["status"] not in {"Pass", "Skip"}:
                        return unknown
                if category["category"].lower() in {"software", "deployment"} and summary["status"] == "Pass":
                    software = True
                if name not in {"memory", "diagnostic"}:
                    continue
                if (name in checked or summary["status"] != "Pass" or len(rows) != 1
                        or rows[0]["status"] != "Pass" or "entity_id" not in rows[0]):
                    return unknown
                checked.add(name)
        if code:
            return unknown
        if not hardware and software:
            return _result("skipped", "仅完成 DCGM 一级软件检查", "此卡未确认支持硬件诊断，未测显存和核心。")
        if hardware and checked == {"memory", "diagnostic"}:
            return _result("passed", "DCGM 显存和核心诊断通过", "仅覆盖所选显卡的本次短时诊断。",
                           显存="通过", 核心="通过", 核心目标时长="30 秒")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        pass
    return unknown


def run_check(key: str, cancel: threading.Event, root: Path, gpu_uuid: str) -> dict:
    """Only a user-selected card may be exercised. There is no all-GPU default."""
    try:
        _checkpoint(cancel)
        if key not in ("gpu_burn", "dcgm") or not isinstance(gpu_uuid, str) or not _UUID.fullmatch(gpu_uuid):
            raise _Stop("检测选项无效", "请重新选择一张显卡和检测工具。")
        if platform.system() != "Linux" or platform.machine() != "x86_64" or not os.getuid() or not os.geteuid():
            raise _Stop("当前环境不支持", "请用普通桌面账号在 Linux x86_64 上运行。")
        if key == "gpu_burn":
            folder = addons.verified_burn_dir(root)
            if not folder:
                raise _Stop("GPU Burn 尚未就绪", "请先在插件中安装或修复 GPU Burn。")
            _preflight(cancel, gpu_uuid, False)
            # Upstream 8192² FP32 matrices need 256 MiB each. Two inputs and
            # three products make two actual comparisons. A single product cannot.
            args = [str(folder / "gpu_burn"), "-i", "0", "-m", "1280", "-stts", "2", "10"]
            code, out = _execute(args, folder, gpu_uuid, cancel, 30)
            _checkpoint(cancel)
            return _burn_result(code, out)

        ids = addons.dcgm_gpu_ids()
        gpu_id = ids.get(gpu_uuid)
        if type(gpu_id) is not int or gpu_id < 0 or list(ids.values()).count(gpu_id) != 1:
            raise _Stop("DCGM 未唯一识别所选显卡", "请检查 DCGM 服务并刷新显卡列表。")
        hardware = _preflight(cancel, gpu_uuid, True)
        args = [_DCGMI, "diag", "-i", f"gpu:{gpu_id}", "-r", "memory,diagnostic" if hardware else "1",
                "-t", "120", "--enable-heartbeat", "-j"]
        if hardware:
            args.extend(["-p", "diagnostic.test_duration=30"])
        code, out = _execute(args, Path("/"), gpu_uuid, cancel, 125)
        _checkpoint(cancel)
        return _dcgm_result(code, out, gpu_id, hardware)
    except _Stop as ex:
        return ex.result
    except (addons.InstallError, OSError, subprocess.SubprocessError, ValueError):
        return _result("warning", "未能执行显卡检测", "请检查插件安装、运行库和 NVIDIA 服务后重试。")
