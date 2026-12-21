"""Versioned projection for paired clients. Do not forward raw config or engine logs."""
from __future__ import annotations

import time


def project_slot(slot):
    view = {key: slot[key] for key in (
        "slot_id", "is_primary", "status", "mode", "verified_ready", "context_length",
        "vram_allocated_gib", "gpu_ids", "load_progress_pct", "load_elapsed_s", "load_remaining_s",
        "load_timeout_remaining_s", "load_eta_source", "load_seconds", "started_at", "ready_at",
    ) if key in slot}
    model = slot.get("model") or {}
    view["model"] = {key: model.get(key) for key in ("id", "name", "params", "size_gib")} if model else None
    view["served_model_id"] = slot.get("served_model_id")
    if view.get("status") == "error":
        view["error"] = "此模型未能启动，请切换模型或在主机查看诊断。"
    return view


def summary(hw, runtime, *, version, requests_active=0, timestamp=None):
    # Never forward command-line arguments, provider keys, log excerpts, user
    # prompts, device serial numbers or absolute paths from the host.
    result = {
        "schema": 1,
        "observed_at": time.time() if timestamp is None else timestamp,
        "version": version,
        "host": {
            "name": str(hw.get("hostname") or "Cosmic Factory"),
            "platform": str(hw.get("os") or ""),
            "arch": str(hw.get("arch") or ""),
            "cpu": hw.get("cpu_model"),
            "cpu_used_pct": hw.get("cpu_usage_pct"),
            "ram": {k: (hw.get("ram") or {}).get(k) for k in ("total_gib", "available_gib", "used_pct")},
            "driver": hw.get("driver_version"),
            "gpu_inventory_complete": hw.get("gpu_inventory_complete", True),
            "degraded": bool(hw.get("gpu_driver_degraded") or hw.get("unavailable_gpus")),
            "gpus": [
                {k: g.get(k) for k in (
                    "name", "index", "vram_total_mib", "vram_used_mib", "vram_free_mib",
                    "utilization_pct", "temperature_c", "power_draw_w", "power_limit_w", "unified_memory",
                    "sm_clock_mhz", "thermal_slowdown", "sw_power_cap",
                )} for g in hw.get("gpus") or []
            ],
            "unavailable": [
                {"name": g.get("name") or "未就绪的显卡", "index": g.get("index")}
                for g in hw.get("unavailable_gpus") or []
            ],
        },
        "runtime": {
            **project_slot(runtime),
            "slots": [project_slot(slot) for slot in runtime.get("slots") or []],
            "active_count": runtime.get("active_count") or 0,
            "ready_count": runtime.get("ready_count") or 0,
            "in_flight": requests_active,
        },
    }
    return result
