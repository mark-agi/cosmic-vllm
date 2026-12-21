import type { RuntimeSlot } from "../types";

type Timing = Pick<RuntimeSlot, "load_remaining_s" | "load_eta_source" | "load_timeout_remaining_s" | "load_elapsed_s">;

export function loadDuration(seconds: number): string {
  const total = Math.max(0, Math.ceil(seconds));
  const min = Math.floor(total / 60);
  const sec = total % 60;
  if (min === 0) return sec + " 秒";
  return min + " 分" + (sec ? " " + sec + " 秒" : "钟");
}

export function remainingLabel(r: Timing, compact = false): string {
  const left = r.load_remaining_s;
  if (left != null && Number.isFinite(left) && left > 0) {
    const step = ["cold", "jit", "experts", "compile"].includes(r.load_eta_source || "") && left > 60 ? 10 : 1;
    return (compact ? "约 " : "预计还需 ") + loadDuration(Math.ceil(left / step) * step);
  }
  if (r.load_eta_source === "overdue") return compact ? "超出预计时间" : "已超出预估，仍在加载";
  if (r.load_eta_source === "beyond_timeout") return "预计超过等待上限";
  return compact ? "正在估时" : "正在估算剩余时间";
}

export function timingDetail(r: Timing): string {
  const elapsed = r.load_elapsed_s == null ? "" : "已用 " + loadDuration(Math.floor(r.load_elapsed_s));
  const source = r.load_eta_source;
  const hint = source === "history" ? "依据本机加载记录"
    : source === "cold" ? "首次粗估，受硬盘与缓存影响"
    : source === "jit" ? "含首次 CUDA 编译粗估"
    : source === "compile" ? "按本次 GPU 编译进度估算"
    : source === "experts" ? "专家缓存构建粗估"
    : source === "warmup" ? "预热阶段粗估"
    : source === "transfer" ? "依据当前读取速度"
    : r.load_timeout_remaining_s && r.load_timeout_remaining_s > 0
      ? "距等待上限 " + loadDuration(r.load_timeout_remaining_s) : "";
  return [elapsed, hint].filter(Boolean).join(" · ");
}

const backendNames: Record<string, string> = {
  turbo_core: "FreeToken", compress_core: "Strata", universe_core: "KTransformers",
  cosmic_apple_mlx: "MLX", native_cuda_core: "llama.cpp", vllm_core: "vLLM", hyper_core: "ninfer",
};

export function backendName(driver?: string | null): string {
  return driver && Object.prototype.hasOwnProperty.call(backendNames, driver) ? backendNames[driver] : "";
}
