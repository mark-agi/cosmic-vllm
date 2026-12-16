"""Background GPU/AI process scanner, safe one-click VRAM cleaner, and managed runtime uninstaller."""
from __future__ import annotations

import os
import platform
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import CosmicConfig, default_data_dir, default_runtimes_dir
from .hardware import _resolve_nvidia_smi, get_hardware_snapshot
from .runtimes import clear_runtime_caches

# Process names that MUST NEVER be terminated by VRAM cleaner (OS display + CosmicVLLM itself)
_PROTECTED_NAMES: frozenset[str] = frozenset({
    "xorg", "xwayland", "wayland", "gnome-shell", "kwin_wayland", "kwin_x11", "mutter",
    "dwm.exe", "csrss.exe", "explorer.exe", "winlogon.exe", "wininit.exe", "services.exe",
    "lsass.exe", "svchost.exe", "system", "windowserver", "loginwindow", "dock", "finder",
    "systemd", "init", "launchd", "nvidia-persistenced", "nvdisplay.container.exe",
    "cosmicvllm", "cosmic vllm", "cosmic-vllm", "cosmicvllm.exe",
})

_PROTECTED_CMD_HINTS: tuple[str, ...] = (
    "cosmicvllm.api",
    "cosmicvllm.__main__",
    "-m cosmicvllm",
    "cosmicvllm-desktop",
    "cosmic vllm.app",
    "cosmic vllm.exe",
    "electron",
)

_AI_CMD_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vllm", ("vllm.entrypoints", "vllm serve", "vllm::", "/vllm", "\\vllm\\")),
    ("llama.cpp", ("llama-server", "llama-cli", "llama.cpp")),
    ("ollama", ("ollama serve", "ollama_llama_server", "ollama.exe", "/ollama")),
    ("ktransformers", ("ktransformers", "kt_kernel")),
    ("cosmic_runtime", ("freetoken", "strata.py", "ninfer-serve", "rapid-mlx", "vllm-mlx", "mlx_lm", "sglang", "llamafactory")),
)


def _protected_pid_set() -> set[int]:
    """Always protect current backend process and its immediate parent (e.g. Electron desktop shell)."""
    out = {os.getpid()}
    ppid = os.getppid()
    if ppid and ppid > 1:
        out.add(ppid)
    return out


def _is_protected_process(pid: int, name: str, cmdline: str, protected_pids: set[int]) -> bool:
    if pid <= 1 or pid in protected_pids:
        return True
    low_name = (name or "").strip().lower()
    low_cmd = (cmdline or "").strip().lower()
    if low_name in _PROTECTED_NAMES:
        return True
    if any(h in low_cmd for h in _PROTECTED_CMD_HINTS):
        return True
    return False


def _classify_ai_process(name: str, cmdline: str, has_gpu_vram: bool) -> str | None:
    hay = f"{name} {cmdline}".lower()
    for cat, pats in _AI_CMD_CATEGORIES:
        if any(p in hay for p in pats):
            return cat
    if has_gpu_vram:
        if "python" in hay or "torch" in hay or "cuda" in hay:
            return "python_gpu"
        return "cuda_compute"
    return None


def _query_nvidia_compute_apps() -> dict[int, dict[str, Any]]:
    """Query active GPU compute processes and per-PID VRAM via nvidia-smi."""
    nvsmi = _resolve_nvidia_smi()
    if not nvsmi:
        return {}
    try:
        res = subprocess.run(
            [nvsmi, "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3.5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return {}
    except Exception:
        return {}

    apps: dict[int, dict[str, Any]] = {}
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        pname = os.path.basename(parts[1]) if parts[1] else "cuda-app"
        try:
            vram_mib = float(parts[2])
        except ValueError:
            vram_mib = 0.0
        uuid = parts[3] if len(parts) >= 4 else ""
        if pid in apps:
            apps[pid]["vram_mib"] = round(apps[pid]["vram_mib"] + vram_mib, 1)
            if uuid and uuid not in apps[pid]["gpu_uuids"]:
                apps[pid]["gpu_uuids"].append(uuid)
        else:
            apps[pid] = {
                "pid": pid,
                "name": pname,
                "vram_mib": round(vram_mib, 1),
                "gpu_uuids": [uuid] if uuid else [],
            }
    return apps


def _scan_os_processes() -> list[dict[str, Any]]:
    """Lightweight cross-platform OS process table scan (PID, name, cmdline, RAM MB, CPU %)."""
    procs: list[dict[str, Any]] = []
    try:
        if os.name == "nt":
            script = (
                "$ErrorActionPreference='SilentlyContinue';[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                "Get-CimInstance Win32_Process | ForEach-Object { "
                "\"$($_.ProcessId)|$($_.Name)|$([math]::Round(($_.WorkingSetSize)/1MB,1))|$($_.CommandLine)\" }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True, text=True, errors="replace", timeout=4.5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if res.returncode == 0:
                for ln in res.stdout.splitlines():
                    parts = ln.split("|", 3)
                    if len(parts) < 4 or not parts[0].strip().isdigit():
                        continue
                    try:
                        ram_mb = float(parts[2].strip() or "0")
                    except ValueError:
                        ram_mb = 0.0
                    procs.append({
                        "pid": int(parts[0].strip()),
                        "name": parts[1].strip(),
                        "ram_mib": round(ram_mb, 1),
                        "cpu_pct": 0.0,
                        "cmdline": parts[3].strip()[:360],
                    })
        else:
            res = subprocess.run(
                ["ps", "-eo", "pid=,rss=,pcpu=,comm=,args="],
                capture_output=True, text=True, errors="replace", timeout=3.0,
            )
            if res.returncode == 0:
                for ln in res.stdout.splitlines():
                    m = re.match(r"^\s*(\d+)\s+(\d+)\s+([0-9.]+)\s+(\S+)\s*(.*)$", ln)
                    if not m:
                        continue
                    procs.append({
                        "pid": int(m.group(1)),
                        "ram_mib": round(int(m.group(2)) / 1024.0, 1),
                        "cpu_pct": round(float(m.group(3)), 1),
                        "name": os.path.basename(m.group(4)),
                        "cmdline": (m.group(5) or m.group(4)).strip()[:360],
                    })
    except Exception:
        pass
    return procs


def list_gpu_and_ai_processes() -> dict[str, Any]:
    """List active GPU compute processes and lingering AI inference engines (vllm, llama-server, ollama, etc.)."""
    protected_pids = _protected_pid_set()
    gpu_apps = _query_nvidia_compute_apps()
    os_procs = _scan_os_processes()
    os_by_pid = {p["pid"]: p for p in os_procs}

    entries: list[dict[str, Any]] = []
    seen_pids: set[int] = set()

    # 1. Include all processes holding GPU VRAM
    for pid, gapp in gpu_apps.items():
        seen_pids.add(pid)
        op = os_by_pid.get(pid) or {}
        name = str(op.get("name") or gapp.get("name") or f"pid-{pid}")
        cmdline = str(op.get("cmdline") or gapp.get("name") or name)
        protected = _is_protected_process(pid, name, cmdline, protected_pids)
        cat = _classify_ai_process(name, cmdline, has_gpu_vram=True) or "cuda_compute"
        entries.append({
            "pid": pid,
            "name": name,
            "cmdline": cmdline,
            "category": cat,
            "vram_mib": float(gapp.get("vram_mib") or 0.0),
            "ram_mib": float(op.get("ram_mib") or 0.0),
            "cpu_pct": float(op.get("cpu_pct") or 0.0),
            "gpu_uuids": list(gapp.get("gpu_uuids") or []),
            "protected": protected,
            "killable": not protected,
        })

    # 2. Include lingering background AI inference engines even if currently holding 0 MiB VRAM
    for op in os_procs:
        pid = op["pid"]
        if pid in seen_pids:
            continue
        name = str(op.get("name") or "")
        cmdline = str(op.get("cmdline") or "")
        protected = _is_protected_process(pid, name, cmdline, protected_pids)
        cat = _classify_ai_process(name, cmdline, has_gpu_vram=False)
        if not cat:
            continue
        seen_pids.add(pid)
        entries.append({
            "pid": pid,
            "name": name,
            "cmdline": cmdline,
            "category": cat,
            "vram_mib": 0.0,
            "ram_mib": float(op.get("ram_mib") or 0.0),
            "cpu_pct": float(op.get("cpu_pct") or 0.0),
            "gpu_uuids": [],
            "protected": protected,
            "killable": not protected,
        })

    entries.sort(key=lambda x: (x["vram_mib"], x["ram_mib"]), reverse=True)
    return {
        "processes": entries,
        "count": len(entries),
        "killable_count": sum(1 for e in entries if e["killable"]),
        "total_vram_mib": round(sum(e["vram_mib"] for e in entries), 1),
        "timestamp": time.time(),
    }


def _kill_pid(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        if os.name == "nt":
            r = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True, text=True, timeout=6,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            return r.returncode == 0
        os.kill(pid, signal.SIGTERM)
        deadline = time.time() + 1.2
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                return True
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return True
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except Exception:
        return False


def clear_vram_processes(
    pids: list[int] | None = None,
    supervisor: Any = None,
) -> dict[str, Any]:
    """Safely terminate lingering GPU compute / AI processes (never killing display or CosmicVLLM UI)."""
    before_hw = get_hardware_snapshot(force=True)
    before_used_mib = round(float(before_hw.get("used_vram_gib") or 0.0) * 1024.0, 1)

    # First cleanly eject any active CosmicVLLM-managed model slots
    if supervisor is not None and not pids:
        try:
            st = supervisor.status()
            if st.get("active_count", 0) > 0 or st.get("status") in ("loading", "ready"):
                supervisor.eject()
        except Exception:
            pass

    listing = list_gpu_and_ai_processes()
    proc_list = listing["processes"]
    wanted = set(int(p) for p in pids) if pids else None

    killed_pids: list[int] = []
    killed_processes: list[dict[str, Any]] = []
    skipped_pids: list[int] = []
    reported_killed_vram = 0.0

    for item in proc_list:
        pid = int(item["pid"])
        if wanted is not None and pid not in wanted:
            continue
        if not item.get("killable"):
            skipped_pids.append(pid)
            continue
        if _kill_pid(pid):
            killed_pids.append(pid)
            killed_processes.append({"pid": pid, "name": item["name"], "vram_mib": item["vram_mib"], "category": item["category"]})
            reported_killed_vram += float(item.get("vram_mib") or 0.0)
        else:
            skipped_pids.append(pid)

    if killed_pids:
        time.sleep(0.35)

    after_hw = get_hardware_snapshot(force=True)
    after_used_mib = round(float(after_hw.get("used_vram_gib") or 0.0) * 1024.0, 1)
    hw_delta_mib = max(0.0, round(before_used_mib - after_used_mib, 1))
    freed_vram_mib = round(max(hw_delta_mib, reported_killed_vram), 1)
    remaining = list_gpu_and_ai_processes()["processes"]

    return {
        "ok": True,
        "killed_pids": killed_pids,
        "killed_processes": killed_processes,
        "skipped_pids": skipped_pids,
        "freed_vram_mib": freed_vram_mib,
        "remaining_processes": remaining,
        "message": (
            f"已清理 {len(killed_pids)} 个后台显存/AI 进程，释放约 {freed_vram_mib:.0f} MB 显存。"
            if killed_pids
            else (
                f"已释放已加载模型，当前无残留可清理的 GPU 进程（释放约 {freed_vram_mib:.0f} MB）。"
                if freed_vram_mib > 0
                else "当前未发现可清理的残留 GPU 计算进程。"
            )
        ),
    }


_MANAGED_RUNTIME_MAP: dict[str, tuple[str, list[str], tuple[str, ...]]] = {
    "standard": ("原装 llama.cpp", ["standard", "llamacpp"], ("llama.cpp",)),
    "vllm": ("原装 vLLM", ["vllm", "vllm-venv"], ("vllm",)),
    "cosmic_turbo": ("极速档专核", ["turbo", "cosmic-mlx-venv"], ("cosmic_runtime",)),
    "cosmic_compress": ("均衡档专核", ["compress"], ("cosmic_runtime",)),
    "cosmic_universe": ("巨模档专核", ["universe"], ("ktransformers",)),
    "cosmic_hyper": ("单卡极限工具", ["hyper"], ("cosmic_runtime",)),
    "cuda_toolkit": ("托管 CUDA 运行库", ["cuda"], ()),
}

_RUNTIME_TARGET_ALIASES: dict[str, str] = {
    "llama_cpp": "standard",
    "llamacpp": "standard",
    "llama.cpp": "standard",
    "vllm_engine": "vllm",
}


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        try:
            return round(path.stat().st_size / (1024 * 1024), 1)
        except OSError:
            return 0.0
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    continue
    except OSError:
        pass
    return round(total / (1024 * 1024), 1)


def _managed_runtime_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for cand in (default_runtimes_dir(), default_data_dir() / "runtimes"):
        s = os.path.normcase(os.path.abspath(str(cand)))
        if s not in seen:
            seen.add(s)
            roots.append(cand)
    if os.name == "nt":
        for letter in "DEFGHIJK":
            alt = Path(f"{letter}:\\cosmicvllm-runtimes")
            if alt.is_dir():
                s = os.path.normcase(os.path.abspath(str(alt)))
                if s not in seen:
                    seen.add(s)
                    roots.append(alt)
    return roots


def list_installed_runtimes(cfg: CosmicConfig) -> list[dict[str, Any]]:
    roots = _managed_runtime_roots()
    bins = cfg.resolved_binaries()
    bin_lookup = {
        "standard": bins.get("llamacpp"),
        "vllm": bins.get("vllm_python"),
        "cosmic_turbo": bins.get("freetoken") or bins.get("cosmic_mlx"),
        "cosmic_compress": bins.get("strata"),
        "cosmic_universe": bins.get("kt"),
        "cosmic_hyper": bins.get("cosmic_hyper"),
        "cuda_toolkit": None,
    }
    items: list[dict[str, Any]] = []
    for rid, (label, subdirs, _) in _MANAGED_RUNTIME_MAP.items():
        found_paths: list[str] = []
        size_mb = 0.0
        for root in roots:
            for sd in subdirs:
                p = root / sd
                if p.exists():
                    found_paths.append(str(p))
                    size_mb += _dir_size_mb(p)
        ext_bin = bin_lookup.get(rid)
        installed = bool(found_paths) or bool(ext_bin and os.path.isfile(ext_bin))
        items.append({
            "id": rid,
            "name": label,
            "installed": installed,
            "managed": bool(found_paths),
            "paths": found_paths,
            "binary": ext_bin,
            "size_mb": round(size_mb, 1),
        })
    return items


def uninstall_runtime(
    target: str,
    cfg: CosmicConfig,
    supervisor: Any = None,
    config_store: Any = None,
    *,
    also_kill_processes: bool = True,
) -> dict[str, Any]:
    """Stop lingering engine processes and cleanly remove managed runtime directories from disk."""
    norm = (target or "all").strip().lower()
    norm = _RUNTIME_TARGET_ALIASES.get(norm, norm)
    if norm == "all":
        targets = list(_MANAGED_RUNTIME_MAP.keys())
    elif norm in _MANAGED_RUNTIME_MAP:
        targets = [norm]
    else:
        raise ValueError(f"未知卸载目标: {target}")

    # 1. Eject any active CosmicVLLM supervisor slots cleanly
    if supervisor is not None:
        try:
            st = supervisor.status()
            if norm == "all":
                supervisor.eject()
            else:
                for slot in list(st.get("slots") or []):
                    if slot.get("engine_id") in targets or (norm == "standard" and slot.get("engine_id") in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe")):
                        supervisor.eject(slot.get("slot_id"))
        except Exception:
            pass

    # 2. Terminate lingering background processes associated with target runtime(s)
    killed_pids: list[int] = []
    if also_kill_processes:
        target_cats: set[str] = set()
        for t in targets:
            target_cats.update(_MANAGED_RUNTIME_MAP[t][2])
        if target_cats:
            for proc in list_gpu_and_ai_processes()["processes"]:
                if proc.get("killable") and proc.get("category") in target_cats:
                    if _kill_pid(int(proc["pid"])):
                        killed_pids.append(int(proc["pid"]))
        if killed_pids:
            time.sleep(0.35)

    # 3. Remove managed runtime directories ONLY inside managed runtime roots
    roots = _managed_runtime_roots()
    removed_paths: list[str] = []
    freed_mb = 0.0
    errors: list[str] = []

    for root in roots:
        root_resolved = root.resolve() if root.exists() else root
        for t in targets:
            for sd in _MANAGED_RUNTIME_MAP[t][1]:
                cand = root / sd
                if not cand.exists() and not cand.is_symlink():
                    continue
                try:
                    # Safety boundary: ensure target lives strictly inside managed runtimes root
                    cand_resolved = cand.resolve()
                    if root_resolved != cand_resolved and root_resolved not in cand_resolved.parents:
                        continue
                    freed_mb += _dir_size_mb(cand)
                    if cand.is_symlink() or cand.is_file():
                        cand.unlink(missing_ok=True)
                    else:
                        shutil.rmtree(cand)
                    removed_paths.append(str(cand))
                except Exception as exc:
                    errors.append(f"{cand}: {exc}")

    # Clear config binary overrides pointing into removed directories
    if config_store is not None:
        field_map = {
            "standard": "llamacpp_bin",
            "vllm": "vllm_python",
            "cosmic_turbo": "freetoken_bin",
            "cosmic_compress": "strata_bin",
            "cosmic_universe": "kt_bin",
            "cosmic_hyper": "cosmic_hyper_bin",
        }
        patch: dict[str, Any] = {}
        for t in targets:
            fk = field_map.get(t)
            if fk:
                cur_val = str(getattr(cfg, fk, "") or "")
                if cur_val and (not os.path.exists(cur_val) or any(cur_val.startswith(rp) for rp in removed_paths)):
                    patch[fk] = ""
        if "cuda_toolkit" in targets:
            patch["preferred_cuda_path"] = ""
            patch["preferred_cuda_version"] = ""
        if patch:
            config_store.update(patch)

    clear_runtime_caches(targets)
    label = "全部推理运行时" if norm == "all" else _MANAGED_RUNTIME_MAP[norm][0]
    msg = (
        f"已停止 {len(killed_pids)} 个残留进程并卸载 {label}（移除 {len(removed_paths)} 个目录，释放 {freed_mb:.1f} MB 磁盘空间）。"
        if (removed_paths or killed_pids)
        else f"未检测到已安装的托管 {label} 目录（已清理缓存状态）。"
    )
    return {
        "ok": len(errors) == 0,
        "target": norm,
        "removed_paths": removed_paths,
        "freed_disk_mb": round(freed_mb, 1),
        "killed_pids": killed_pids,
        "errors": errors,
        "runtimes": list_installed_runtimes(cfg),
        "message": msg if not errors else f"{msg} 部分文件删除失败：{errors[0]}",
    }
