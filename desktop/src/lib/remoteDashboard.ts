import type { GpuInfo, HardwareSnapshot, RuntimeSlot } from "../types";
import { getApiBase } from "./api";

type Sensor = Pick<GpuInfo, "index" | "name" | "vram_total_mib" | "vram_used_mib" | "vram_free_mib" | "utilization_pct" |
  "temperature_c" | "power_draw_w" | "power_limit_w" | "unified_memory" | "sm_clock_mhz" | "thermal_slowdown" | "sw_power_cap">;
export type RemoteSlot = Pick<RuntimeSlot, "slot_id" | "is_primary" | "mode" | "status" | "verified_ready" |
  "context_length" | "load_progress_pct" | "load_remaining_s" | "load_elapsed_s" | "load_timeout_remaining_s" |
  "load_eta_source" | "served_model_id" | "gpu_ids" | "error"> & {
    model: {id: string; name: string; size_gib?: number} | null;
  };
export interface DashboardSummary {
  schema: 1;
  observed_at: number;
  version: string;
  host: {
    name: string;
    platform: string;
    arch: string;
    cpu: string | null;
    cpu_used_pct: number | null;
    ram: Partial<HardwareSnapshot["ram"]>;
    driver: string | null;
    degraded: boolean;
    gpu_inventory_complete: boolean;
    gpus: Sensor[];
    unavailable: { index: number; name: string }[];
  };
  runtime: {
    slot_id: string | null;
    status: "idle" | RemoteSlot["status"];
    ready_count: number;
    active_count: number;
    in_flight: number;
    slots: RemoteSlot[];
  };
}

export type ChatLine = { role: "assistant" | "user"; content: string };

export async function streamRemoteChat(
  slot: RemoteSlot, messages: ChatLine[], signal: AbortSignal, receive: (text: string) => void,
) {
  const response = await fetch(getApiBase() + "/v1/chat/completions", {
    method: "POST", cache: "no-store", signal,
    headers: { "Content-Type": "application/json", "x-cosmic-slot": slot.slot_id },
    body: JSON.stringify({
      model: slot.served_model_id || slot.model?.name, messages, stream: true,
      max_tokens: 2048, chat_template_kwargs: { enable_thinking: false },
    }),
  });
  if (response.status === 401) {
    window.dispatchEvent(new Event("cosmic:remote-expired"));
    throw new Error("会话已过期，请重新解锁。");
  }
  if (!response.ok || !response.body) throw new Error("主机无法处理消息，请检查模型状态。");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", answer = "", completed = false;
  try {
    while (!completed) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split(/\r?\n/);
      buffer = done ? "" : (lines.pop() ?? "");
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const source = line.slice(5).trim();
        if (source === "[DONE]") { completed = true; break; }
        if (!source) continue;
        const event = JSON.parse(source);
        if (event.error) throw new Error("模型返回错误，请重试。");
        const chunk = event.choices?.[0];
        if (typeof chunk?.delta?.content === "string") {
          answer += chunk.delta.content;
          receive(answer);
        }
        if (chunk?.finish_reason != null) completed = true;
      }
      if (done) break;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (!completed) throw new Error("连接中断，前面是已收到的部分回复。");
  if (!answer.trim()) throw new Error("没有收到正文，请查看主机状态。");
  return answer;
}
