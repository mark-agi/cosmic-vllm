import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { formatEngineLabel, getApiBase } from "../lib/api";
import type { AppEdition, ChatMessage, ChatSession, NavTab, PerformanceModeId, RuntimeStatus } from "../types";
import {
  CosmicLogo,
  IconCpu,
  IconFileText,
  IconLock,
  IconPlay,
  IconPlus,
  IconSend,
  IconSliders,
  IconSparkle,
  IconStop,
  IconTerminal,
  IconTrash,
} from "../components/Icons";

gsap.registerPlugin(useGSAP);

interface Props {
  runtime: RuntimeStatus | null;
  activeMode: PerformanceModeId;
  edition: AppEdition;
  apiKey?: string;
  onOpenLoadModal: () => void;
  onEject: () => void;
  onNavigate: (tab: NavTab) => void;
}

const STORAGE_KEY = "cosmicvllm_sessions_v2";

function newSession(): ChatSession {
  return {
    id: `chat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    title: "新对话",
    messages: [],
    updatedAt: Date.now(),
  };
}

const STARTERS: {
  icon: React.FC<{ size?: number }>;
  tag: string;
  title: string;
  prompt: string;
}[] = [
  {
    icon: IconTerminal,
    tag: "工程架构",
    title: "异步服务设计",
    prompt: "帮我设计一个高并发异步 Python HTTP/WebSocket 网关架构，并给出核心代码实现。",
  },
  {
    icon: IconCpu,
    tag: "推理系统",
    title: "显存与并行分析",
    prompt: "对比分析分布式大模型推理中流水线并行与张量并行的带宽与 KV Cache 瓶颈。",
  },
  {
    icon: IconFileText,
    tag: "产品文案",
    title: "极简发布说明",
    prompt: "为本地大模型推理工作台写一段克制、专业、面向开发者的版本更新说明。",
  },
];

export const ChatView: React.FC<Props> = ({ runtime, edition, apiKey, onOpenLoadModal, onEject }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      /* noop */
    }
    return [newSession()];
  });
  const [activeId, setActiveId] = useState<string>(() => sessions[0]?.id || "");
  const [input, setInput] = useState<string>("");
  const [systemPrompt, setSystemPrompt] = useState<string>("你是 Cosmic vLLM 本地 AI 助手，回答精准、清晰、高效。");
  const [temperature, setTemperature] = useState<number>(0.7);
  const [topP, setTopP] = useState<number>(0.9);
  const [maxTokens, setMaxTokens] = useState<number>(2048);
  const [enableThinking, setEnableThinking] = useState<boolean>(true);
  const [streaming, setStreaming] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);
  const listEndRef = useRef<HTMLDivElement | null>(null);

  const activeSession = sessions.find((s) => s.id === activeId) || sessions[0];

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".chat-hero-anim", {
          y: 10,
          opacity: 0,
          duration: 0.36,
          stagger: 0.05,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [activeSession?.messages.length === 0] },
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 30)));
    } catch {
      /* noop */
    }
  }, [sessions]);

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.messages.length, streaming]);

  const updateSession = (id: string, updater: (s: ChatSession) => ChatSession) => {
    setSessions((prev) => prev.map((s) => (s.id === id ? updater(s) : s)));
  };

  const handleNewChat = () => {
    const s = newSession();
    setSessions((prev) => [s, ...prev]);
    setActiveId(s.id);
  };

  const handleDeleteChat = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (next.length === 0) {
        const fresh = newSession();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (activeId === id) setActiveId(next[0].id);
      return next;
    });
  };

  const handleSend = async (customText?: string) => {
    const text = (customText ?? input).trim();
    if (!text || streaming) return;
    if (runtime?.status !== "ready" || !runtime.served_model_id) {
      onOpenLoadModal();
      return;
    }

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
      ts: Date.now(),
    };
    const asstId = `a-${Date.now() + 1}`;
    const asstMsg: ChatMessage = {
      id: asstId,
      role: "assistant",
      content: "",
      reasoning: "",
      engine: runtime.engine_label || formatEngineLabel(runtime.engine_id),
      ts: Date.now(),
    };

    const sessionId = activeSession.id;
    const prevMsgs = activeSession.messages;
    const nextTitle = prevMsgs.length === 0 ? text.slice(0, 22) : activeSession.title;

    updateSession(sessionId, (s) => ({
      ...s,
      title: nextTitle,
      updatedAt: Date.now(),
      messages: [...s.messages, userMsg, asstMsg],
    }));
    setInput("");
    setStreaming(true);

    const payloadMessages = [
      ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }] : []),
      ...prevMsgs.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: text },
    ];

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const t0 = performance.now();
    let firstTokenAt: number | null = null;
    let accContent = "";
    let accReason = "";
    let tokenCount = 0;

    try {
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        "x-cosmic-client": "workbench",
      };
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
      const res = await fetch(`${getApiBase()}/v1/chat/completions`, {
        method: "POST",
        headers,
        signal: ctrl.signal,
        body: JSON.stringify({
          model: runtime.served_model_id,
          messages: payloadMessages,
          temperature,
          top_p: topP,
          max_tokens: maxTokens,
          stream: true,
          chat_template_kwargs: { enable_thinking: enableThinking },
        }),
      });
      if (!res.ok || !res.body) {
        const errText = await res.text().catch(() => `HTTP ${res.status}`);
        throw new Error(errText || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const raw of lines) {
          const line = raw.trim();
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;
          try {
            const evt = JSON.parse(dataStr);
            const delta = evt?.choices?.[0]?.delta;
            if (!delta) continue;
            if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
              if (firstTokenAt === null) firstTokenAt = performance.now();
              accReason += delta.reasoning_content;
              tokenCount += 1;
            }
            if (typeof delta.content === "string" && delta.content) {
              if (firstTokenAt === null) firstTokenAt = performance.now();
              accContent += delta.content;
              tokenCount += 1;
            }
            const elapsedSec = Math.max((performance.now() - (firstTokenAt ?? t0)) / 1000, 0.05);
            const tps = Number((tokenCount / elapsedSec).toFixed(1));
            const ttftMs = firstTokenAt ? Math.round(firstTokenAt - t0) : undefined;
            updateSession(sessionId, (s) => ({
              ...s,
              messages: s.messages.map((m) =>
                m.id === asstId
                  ? { ...m, content: accContent, reasoning: accReason, tokens: tokenCount, tps, ttftMs }
                  : m,
              ),
            }));
          } catch {
            /* ignore partial chunk */
          }
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        updateSession(sessionId, (s) => ({
          ...s,
          messages: s.messages.map((m) =>
            m.id === asstId ? { ...m, content: `推理请求失败：${err instanceof Error ? err.message : String(err)}` } : m,
          ),
        }));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  return (
    <div ref={rootRef} className="chat-layout">
      {/* Left Sessions Column */}
      <aside className="chat-sidebar">
        <button type="button" className="btn" style={{ width: "100%", justifyContent: "flex-start" }} onClick={handleNewChat}>
          <IconPlus size={15} />
          新建会话
        </button>

        <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: "0.04em", color: "var(--ink-muted)", padding: "8px 6px 2px" }}>
          最近会话 ({sessions.length})
        </div>

        <div className="scroll-area" style={{ flex: 1, display: "flex", flexDirection: "column", gap: 2 }}>
          {sessions.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`session-item ${s.id === activeSession.id ? "active" : ""}`}
              onClick={() => setActiveId(s.id)}
            >
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {s.title || "新对话"}
              </span>
              <span
                role="button"
                tabIndex={-1}
                aria-label="删除会话"
                onClick={(e) => handleDeleteChat(s.id, e)}
                style={{ opacity: 0.45, display: "inline-flex", padding: 3 }}
              >
                <IconTrash size={13} />
              </span>
            </button>
          ))}
        </div>
      </aside>

      {/* Main Editorial Conversation Canvas */}
      <section className="chat-main">
        <div className="chat-messages scroll-area">
          {activeSession.messages.length === 0 ? (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 22,
                padding: "24px 0",
                minHeight: "min(60dvh, 480px)",
              }}
            >
              {/* Serene Centered Brand Header with Official Square-Rounded Logo */}
              <div
                className="chat-hero-anim"
                style={{
                  borderRadius: 15,
                  boxShadow: "0 8px 24px rgba(25, 24, 21, 0.14)",
                }}
              >
                <CosmicLogo size={62} />
              </div>

              <div className="chat-hero-anim" style={{ textAlign: "center", maxWidth: 520 }}>
                <h1
                  style={{
                    margin: "0 0 8px",
                    fontFamily: "var(--font-serif)",
                    fontSize: "clamp(1.7rem, 1.35rem + 1vw, 2.2rem)",
                    fontWeight: 500,
                    letterSpacing: "-0.02em",
                    color: "var(--ink)",
                  }}
                >
                  {runtime?.status === "ready" && runtime.model
                    ? `与 ${runtime.model.name} 对话`
                    : "本地推理，静谧而迅速"}
                </h1>
                <p style={{ margin: 0, color: "var(--ink-muted)", fontSize: 13.5, lineHeight: 1.6 }}>
                  {edition === "macos"
                    ? "macOS Apple Silicon · Cosmic 苹果超频引擎"
                    : edition === "linux"
                      ? "Linux · 五大推理内核"
                      : "Windows · 全本地私有运行"}
                </p>
              </div>

              {runtime?.status === "loading" ? (
                <div
                  className="glass-card chat-hero-anim"
                  style={{ width: "100%", maxWidth: 520, padding: "16px 20px", display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                    <span style={{ fontWeight: 600, fontSize: 14, color: "var(--ink)" }}>
                      正在加载 {runtime.model?.name || "模型"}…
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--accent)" }}>
                      {runtime.load_progress_pct ?? 10}%
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.max(8, Math.min(100, runtime.load_progress_pct ?? 10))}%`,
                      }}
                    />
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, color: "var(--ink-secondary)" }}>
                    <span>{runtime.load_stage || "正在分配显存与内存分层…"}</span>
                    <button type="button" className="btn btn-sm" onClick={onOpenLoadModal}>
                      查看日志
                    </button>
                  </div>
                </div>
              ) : runtime?.status !== "ready" && (
                <div className="chat-hero-anim">
                  <button type="button" className="btn btn-primary btn-lg" onClick={onOpenLoadModal}>
                    <IconPlay size={14} />
                    选择并加载本地模型
                  </button>
                </div>
              )}

              <div className="chat-hero-anim grid-3" style={{ width: "100%", maxWidth: 780, marginTop: 4 }}>
                {STARTERS.map((st) => {
                  const Icon = st.icon;
                  return (
                    <button
                      key={st.title}
                      type="button"
                      className="glass-card interactive"
                      style={{ textAlign: "left", cursor: "pointer", padding: "15px 16px", display: "flex", flexDirection: "column", gap: 8 }}
                      onClick={() => handleSend(st.prompt)}
                    >
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", color: "var(--ink-muted)" }}>
                        <span style={{ fontSize: 11, fontWeight: 600, letterSpacing: "0.04em", color: "var(--accent)" }}>{st.tag}</span>
                        <Icon size={15} />
                      </div>
                      <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>{st.title}</div>
                      <div style={{ fontSize: 12, color: "var(--ink-muted)", lineHeight: 1.55 }}>{st.prompt}</div>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div style={{ width: "100%", maxWidth: 780, margin: "0 auto", display: "flex", flexDirection: "column", gap: 16 }}>
              {activeSession.messages.map((m, idx) => {
                const isActiveStream = streaming && m.role === "assistant" && idx === activeSession.messages.length - 1;
                return (
                  <div key={m.id} className={`chat-bubble ${m.role}`}>
                    {m.reasoning && (
                      <details
                        open={isActiveStream && !m.content}
                        style={{
                          marginBottom: 12,
                          padding: "10px 13px",
                          borderRadius: 10,
                          background: "var(--surface-subtle)",
                          border: "1px solid var(--line)",
                          fontSize: 12.5,
                          color: "var(--ink-secondary)",
                        }}
                      >
                        <summary
                          style={{
                            cursor: "pointer",
                            fontWeight: 600,
                            color: "var(--accent)",
                            display: "flex",
                            alignItems: "center",
                            gap: 7,
                            listStyle: "none",
                          }}
                        >
                          <IconSparkle size={13} />
                          <span>{isActiveStream && !m.content ? "正在深度思考…" : "思考过程"}</span>
                          {isActiveStream && !m.content && m.tps && (
                            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-muted)", marginLeft: "auto" }}>
                              {m.tps} tok/s · {m.tokens || 0} tokens
                            </span>
                          )}
                        </summary>
                        <div style={{ marginTop: 8, whiteSpace: "pre-wrap", lineHeight: 1.6, color: "var(--ink-secondary)" }}>
                          {m.reasoning}
                        </div>
                      </details>
                    )}
                    <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.72 }}>
                      {m.content ||
                        (isActiveStream
                          ? m.reasoning
                            ? "思考完成，即将输出正文…"
                            : "正在首字预填充（Prefill）…"
                          : "")}
                    </div>
                    {m.role === "assistant" && (m.tps || m.ttftMs || isActiveStream) && (
                      <div
                        style={{
                          marginTop: 12,
                          paddingTop: 9,
                          borderTop: "1px solid var(--line)",
                          display: "flex",
                          flexWrap: "wrap",
                          alignItems: "center",
                          gap: 10,
                          fontSize: 11,
                          fontFamily: "var(--font-mono)",
                          color: "var(--ink-muted)",
                        }}
                      >
                        {m.engine && <span className="tag" style={{ height: 20, fontSize: 10.5 }}>{m.engine}</span>}
                        {m.tps ? <span>{m.tps} tok/s</span> : isActiveStream ? <span>等待首字…</span> : null}
                        {m.ttftMs && <span>首字 {m.ttftMs} ms</span>}
                        {m.tokens && <span>{m.tokens} tokens</span>}
                        {isActiveStream && (
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            style={{ marginLeft: "auto", minHeight: 24, padding: "0 9px", fontSize: 11 }}
                            onClick={() => abortRef.current?.abort()}
                          >
                            <IconStop size={10} /> 停止生成
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
          <div ref={listEndRef} />
        </div>

        {/* Clean Editorial Paper Composer */}
        <div className="composer-dock">
          <div className="composer-box">
            <textarea
              placeholder={
                runtime?.status === "ready"
                  ? `向 ${runtime.model?.name || "当前模型"} 提问（Enter 发送 · Shift+Enter 换行）…`
                  : "先点击上方选择本地模型，或直接输入问题触发加载…"
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
            />
            {streaming ? (
              <button
                type="button"
                className="btn btn-danger"
                style={{ minHeight: 38, borderRadius: 10 }}
                onClick={() => abortRef.current?.abort()}
              >
                <IconStop size={13} /> 停止
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-primary"
                style={{ minHeight: 38, borderRadius: 10, padding: "0 16px" }}
                onClick={() => void handleSend()}
                disabled={!input.trim()}
              >
                <IconSend size={14} /> 发送
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Right Parameters Inspector */}
      <aside className="chat-inspector scroll-area">
        <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 600, fontSize: 13, color: "var(--ink)" }}>
          <IconSliders size={15} />
          推理参数与状态
        </div>

        <div className="glass-card" style={{ padding: "14px 15px" }}>
          <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginBottom: 6 }}>当前运行模型</div>
          {runtime?.status === "ready" && runtime.model ? (
            <>
              <div style={{ fontWeight: 600, fontSize: 13, wordBreak: "break-word", color: "var(--ink)" }}>{runtime.model.name}</div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 8, flexWrap: "wrap" }}>
                <span className="tag cyan">
                  <IconLock size={10} />
                  {runtime.engine_label || formatEngineLabel(runtime.engine_id)}
                </span>
                {runtime.context_length && (
                  <span className="tag">{Math.round(runtime.context_length / 1024)}K 上下文</span>
                )}
              </div>
              {runtime.plan_summary && (
                <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 8, lineHeight: 1.5 }}>
                  {runtime.plan_summary}
                </div>
              )}
              <button type="button" className="btn btn-danger btn-sm" style={{ width: "100%", marginTop: 10 }} onClick={onEject}>
                <IconStop size={11} /> 卸载释放显存
              </button>
            </>
          ) : runtime?.status === "loading" ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, fontWeight: 600 }}>
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {runtime.model?.name || "正在加载…"}
                </span>
                <span style={{ fontFamily: "var(--font-mono)", color: "var(--accent)" }}>
                  {runtime.load_progress_pct ?? 10}%
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.max(8, Math.min(100, runtime.load_progress_pct ?? 10))}%` }}
                />
              </div>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                {runtime.load_stage || "正在加载模型权重…"}
              </div>
              <button type="button" className="btn btn-sm" style={{ width: "100%" }} onClick={onOpenLoadModal}>
                查看加载进度与日志
              </button>
            </div>
          ) : (
            <>
              <div style={{ fontSize: 13, fontWeight: 500, color: "var(--ink-secondary)" }}>尚未加载模型</div>
              <button type="button" className="btn btn-primary btn-sm" style={{ width: "100%", marginTop: 10 }} onClick={onOpenLoadModal}>
                选择并加载模型
              </button>
            </>
          )}
        </div>

        <div className="glass-card" style={{ padding: "14px 15px", display: "flex", flexDirection: "column", gap: 12 }}>
          <div>
            <label htmlFor="sys-prompt" style={{ display: "block", fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)", marginBottom: 5 }}>
              系统提示词
            </label>
            <textarea
              id="sys-prompt"
              className="textarea"
              rows={3}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
              <label htmlFor="chat-temp" style={{ fontWeight: 500, color: "var(--ink-secondary)" }}>Temperature</label>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>{temperature.toFixed(2)}</span>
            </div>
            <input
              id="chat-temp"
              type="range"
              className="cosmic-slider"
              min={0}
              max={1.5}
              step={0.05}
              value={temperature}
              style={{ "--attr-min": "0", "--attr-max": "1.5", "--control-value": String(temperature) } as React.CSSProperties}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
              <label htmlFor="chat-topp" style={{ fontWeight: 500, color: "var(--ink-secondary)" }}>Top-P</label>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>{topP.toFixed(2)}</span>
            </div>
            <input
              id="chat-topp"
              type="range"
              className="cosmic-slider"
              min={0.1}
              max={1}
              step={0.05}
              value={topP}
              style={{ "--attr-min": "0.1", "--attr-max": "1", "--control-value": String(topP) } as React.CSSProperties}
              onChange={(e) => setTopP(Number(e.target.value))}
            />
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
              <label htmlFor="chat-maxtok" style={{ fontWeight: 500, color: "var(--ink-secondary)" }}>Max Tokens</label>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>{maxTokens}</span>
            </div>
            <input
              id="chat-maxtok"
              type="range"
              className="cosmic-slider"
              min={256}
              max={16384}
              step={256}
              value={maxTokens}
              style={{ "--attr-min": "256", "--attr-max": "16384", "--control-value": String(maxTokens) } as React.CSSProperties}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            />
          </div>

          <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 12.5, fontWeight: 500, cursor: "pointer", paddingTop: 2 }}>
            <span>显示思考链 (&lt;think&gt;)</span>
            <input
              type="checkbox"
              checked={enableThinking}
              onChange={(e) => setEnableThinking(e.target.checked)}
              style={{ accentColor: "var(--accent)" }}
            />
          </label>
        </div>
      </aside>
    </div>
  );
};
