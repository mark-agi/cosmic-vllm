"""Read bounded, local build metadata. No dependence on Ninja or CUDA at import."""
from __future__ import annotations

import os
import re
import stat
import statistics
from dataclasses import dataclass
from itertools import islice
from pathlib import Path


@dataclass(frozen=True)
class KernelProgress:
    done: int
    total: int
    last_write: float
    seconds_left: float


def needs_gguf_build(cache: str | None) -> bool:
    """Give a cold estimate only for a configured cache with no linked GGUF kernel.

    This is an estimate. Never import, dlopen or trust the contents for execution.
    A changed compiler can still start a new build, picked up by kernel_progress.
    """
    if not cache or os.name != "posix":
        return False
    root = Path(cache)
    if not root.is_absolute() or root.is_symlink():
        return False
    try:
        for d in islice(root.iterdir(), 96):
            if not re.fullmatch(r"freetoken__ggml_[a-zA-Z0-9_]+", d.name) or d.is_symlink():
                continue
            try:
                meta = (d / "freetoken__ggml.so").lstat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            if stat.S_ISREG(meta.st_mode) and meta.st_size > 0:
                return False
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _read(path: Path) -> tuple[float, str]:
    # A FIFO, symlink, runaway log or invalid input must not block health probes.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        limit = 512 * 1024
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise ValueError("unsupported build metadata")
        return st.st_mtime, f.read(limit).decode("utf-8", "replace")


def _weighted_seconds(manifest: str, targets: set[str], seen: set[str],
                      recent: dict[str, tuple[int, int]]) -> float | None:
    """A GGML build interleaves short shims and template-heavy quantizers.

    Relative costs from 0.2.5, calibrated to this machine using actual task
    durations. A new target layout falls back to observed wall throughput.
    """
    weights: dict[str, float] = {}
    for target, path in re.findall(r"(?m)^build ([a-zA-Z0-9_.-]+[.]o): compile_cuda (.+?[.]cu)$", manifest):
        unit = path.rsplit("/", 1)[-1]
        if unit == "mmvq.cu":
            weight = 17
        elif unit.startswith(("mmq-instance-mxfp4", "mmq-instance-nvfp4")):
            weight = 10
        elif unit.startswith("mmq-instance-"):
            weight = 5.6
        else:
            weight = 1
        weights[target] = weight
    if set(weights) != targets or not any(w > 1 for w in weights.values()):
        return None
    if len(seen) == len(targets):
        return 20
    # Estimate concurrent workers from intervals, not from reported GPU load.
    events = [(start, 1) for start, _ in recent.values()] + [(end, -1) for _, end in recent.values()]
    jobs = active = 0
    for _, delta in sorted(events):
        active += delta
        jobs = max(jobs, active)
    # On the first very short wave there is not enough evidence of the pool
    # width. Use the small default pool only until a complete wave is observed.
    if len(recent) <= 2 and all(start < 50 for start, _ in recent.values()):
        jobs = max(jobs, 3)
    work = {obj: (b - a) / 1000 for obj, (a, b) in recent.items()}
    heavy = [t / weights[obj] for obj, t in work.items() if weights[obj] > 1]
    samples = heavy if len(heavy) >= 3 else [t / weights[obj] for obj, t in work.items()]
    unit_time = min(90, max(.1, statistics.median(samples)))
    pending = sum(weights[obj] * unit_time for obj in targets - seen)
    elapsed = max(end for _, end in recent.values()) / 1000
    # Subtract work already spent on unfinished tasks, and leave an allowance
    # for the last partially filled wave, linking and graph capture.
    projected = (sum(work.values()) + pending) / max(1, jobs)
    return max(0, projected - elapsed) + min(35, pending * .25) + 20


def _resume_progress(directory: Path, targets: set[str], seen: set[str],
                     started: float, now: float) -> KernelProgress | None:
    """A resumed build can spend minutes on its first new object.

    A fresh dependency file for a previously complete build indicates that
    even the old objects may be stale. Do not credit them before the new
    command hashes arrive, or extrapolate throughput from old Ninja clocks.
    """
    if not seen or len(targets) > 128:
        return None
    complete = len(seen) == len(targets)
    reused = 0
    first = None
    for target in targets:
        try:
            if target in seen and not complete:
                old = (directory / target).lstat()
                if stat.S_ISREG(old.st_mode) and old.st_size and old.st_mtime < started:
                    reused += 1
            else:
                dep = (directory / (target + ".d")).lstat()
                if (stat.S_ISREG(dep.st_mode) and dep.st_size
                        and started <= dep.st_mtime <= now + 1):
                    first = dep.st_mtime if first is None else min(first, dep.st_mtime)
        except OSError:
            continue
    if first is None or (not complete and not reused):
        return None
    # Same conservative 12-minute prior as LoadTiming until a new unit finishes.
    return KernelProgress(reused, len(targets), first, 20 + 720 * (len(targets) - reused) / len(targets))


def kernel_progress(cache: str | None, started: float, now: float) -> KernelProgress | None:
    """Observe the current GGUF JIT only. Count targets, not retries or log lines.

    Ninja restarts its clock at each invocation. Reusable objects count toward
    completion but only outputs of this invocation inform its throughput.
    """
    if not cache or os.name != "posix":
        return None
    latest = None
    try:
        root = Path(cache)
        if not root.is_absolute() or root.is_symlink():
            return None
        for d in islice(root.iterdir(), 96):
            if not re.fullmatch(r"freetoken__ggml_[a-zA-Z0-9_]+", d.name) or d.is_symlink():
                continue
            try:
                logtime, log = _read(d / ".ninja_log")
                if logtime > now + 1 or (logtime < started and d.stat().st_mtime < started):
                    continue
                _, manifest = _read(d / "build.ninja")
                targets = set(re.findall(r"(?m)^build ([a-zA-Z0-9_.-]+\.o):\s", manifest))
                if not 1 <= len(targets) <= 4096:
                    continue
                commands: dict[str, str] = {}
                since_link: set[str] = set()
                rebuilding = False
                recent: dict[str, tuple[int, int]] = {}
                for line in log.splitlines():
                    row = line.split("\t")
                    if len(row) != 5 or (row[3] not in targets and row[3] != "freetoken__ggml.so"):
                        continue
                    try:
                        begin, finished, stamp = int(row[0]), int(row[1]), int(row[2]) / 1e9
                    except (ValueError, OverflowError):
                        continue
                    if not 0 < stamp <= now + 1 or not 0 <= begin < finished < 86400000:
                        continue
                    target, command = row[3], row[4]
                    if target == "freetoken__ggml.so":
                        since_link.clear()
                        rebuilding = False
                        continue
                    # A new nvcc path changes the command hash without changing
                    # the cache directory or filenames. Ninja appends to the old
                    # log. Count only post-link work until a successful relink,
                    # including any of that work resumed after an interruption.
                    if target in commands and commands[target] != command:
                        if target in since_link:  # Toolchain changed before linking.
                            since_link.clear()
                            recent.clear()
                        rebuilding = True
                    commands[target] = command
                    since_link.add(target)
                    if stamp >= started:
                        recent[target] = (begin, finished)
                seen = since_link if rebuilding else set(commands)
                if logtime < started or not recent:
                    resumed = _resume_progress(d, targets, seen, started, now)
                    if resumed and (not latest or resumed.last_write > latest.last_write):
                        latest = resumed
                    continue
                if latest and latest.last_write >= logtime:
                    continue
                # Use the batch wall clock, not the sum of parallel compilation times.
                per_object = max(end for _, end in recent.values()) / 1000 / len(recent)
                left = len(targets) - len(seen)
                estimate = _weighted_seconds(manifest, targets, seen, recent)
                if estimate is None:
                    estimate = left * min(120, max(2, per_object)) + 20
                latest = KernelProgress(len(seen), len(targets), logtime, estimate)
            except (OSError, ValueError):
                continue
    except (OSError, ValueError):
        return None
    return latest
