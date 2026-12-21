/** UI metrics come from the engine. A stream event can represent zero or many tokens. */
export class CompletionError extends Error {}

export type CompletionUpdate = {
  content: string;
  reasoning: string;
  ttftMs?: number;
  tokens?: number;
  tps?: number;
  metricsSource: "engine";
};

function positive(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

export function chatRequestError(status: number, response: string) {
  let type = "";
  try { type = JSON.parse(response)?.error?.type; } catch { /* non-JSON gateway response */ }
  if (type === "empty_completion") return "模型没有返回正文，请重试或更换缓存精度。";
  if (status === 401 || status === 403) return "当前连接未获授权，请检查本机网关的访问设置。";
  if (status === 413) return "消息或附件过大，请缩短内容后重试。";
  if (status === 429) return "推理请求较多，请稍后重试。";
  if (status === 503) return "模型还没就绪，请稍后重试。";
  return `推理请求失败（HTTP ${status}），请检查模型状态后重试。`;
}

export async function readCompletion(
  body: ReadableStream<Uint8Array>,
  startedAt: number,
  publish: (state: CompletionUpdate) => void,
  now: () => number = () => performance.now(),
) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const state: CompletionUpdate = { content: "", reasoning: "", metricsSource: "engine" };
  let buffer = "";
  let endMarker = false;
  let finished = false;
  let engineTokens: number | undefined;
  let usageTokens: number | undefined;
  let rate: number | undefined;

  function readLine(raw: string) {
    const line = raw.trim();
    if (!line.startsWith("data:")) return;
    const data = line.slice(5).trim();
    if (!data) return;
    if (data === "[DONE]") {
      endMarker = true;
      return;
    }
    let event;
    try { event = JSON.parse(data); } catch { throw new CompletionError("回复数据不完整，请重试。"); }
    if (event?.error) throw new CompletionError("推理中断，已保留接收到的内容。请检查引擎状态后重试。");
    const choice = event?.choices?.[0];
    const delta = choice?.delta;
    const text = typeof delta?.content === "string" ? delta.content : "";
    const thought = typeof delta?.reasoning_content === "string" ? delta.reasoning_content : "";
    if (text || thought) {
      state.ttftMs ??= Math.max(1, Math.round(now() - startedAt));
      state.content += text;
      state.reasoning += thought;
    }
    if (choice?.finish_reason) finished = true;
    const times = event?.timings;
    const usage = positive(event?.usage?.completion_tokens);
    const predicted = positive(times?.predicted_n);
    if (usage && Number.isSafeInteger(usage)) usageTokens = usage;
    if (predicted && Number.isSafeInteger(predicted)) engineTokens = predicted;
    const speed = positive(times?.predicted_per_second);
    if (speed && speed >= 0.1) rate = Number(speed.toFixed(1));
    // Tiny answers do not contain enough decode steps for a useful rate.
    state.tokens = usageTokens ?? engineTokens;
    state.tps = (engineTokens ?? state.tokens ?? 0) >= 4 ? rate : undefined;
  }

  try {
    while (!endMarker) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      const lines = buffer.split("\n");
      buffer = done ? "" : lines.pop() ?? "";
      if (buffer.length > 4 * 1024 * 1024) throw new CompletionError("单条回复数据过大，请重试。");
      const before = [state.content.length, state.reasoning.length, state.tokens, state.tps];
      try {
        for (const raw of lines) {
          readLine(raw);
          if (endMarker) break;
        }
      } finally {
        if (state.content.length !== before[0] || state.reasoning.length !== before[1] ||
            state.tokens !== before[2] || state.tps !== before[3]) publish({...state});
      }
      if (done) break;
    }
    if (!state.content.trim()) throw new CompletionError("模型没有返回正文，请重试或更换缓存精度。");
    if (!finished && !endMarker) throw new CompletionError("连接提前断开，已保留部分回复。请重试。");
    return {...state};
  } finally {
    // Some proxies keep an SSE connection open after [DONE].
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function completedTurns<T extends {role: string; content: string; failure?: string}>(messages: T[]): T[] {
  return messages.filter((m, i) => {
    if (m.role === "assistant") return !m.failure && Boolean(m.content.trim());
    if (m.role === "user" && messages[i + 1]?.role === "assistant") {
      const answer = messages[i + 1];
      return !answer.failure && Boolean(answer.content.trim());
    }
    return true;
  });
}
