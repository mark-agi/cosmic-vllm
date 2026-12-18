import { LoadTiming } from "../components/LoadTiming";
import { factoryName } from "../lib/brand";
import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, formatEngineLabel, getApiBase } from "../lib/api";
import type { AppEdition, ChatAttachment, ChatMessage, ChatSession, NavTab, PerformanceModeId, RuntimeStatus } from "../types";
import { MarkdownMessage } from "../components/MarkdownMessage";
import { ApplePillDropdown } from "../components/ApplePillDropdown";
import {
  CosmicLogo,
  IconChat,
  IconCheck,
  IconChevronDown,
  IconCopy,
  IconCpu,
  IconFileText,
  IconLock,
  IconPaperclip,
  IconPlay,
  IconPlus,
  IconSend,
  IconSliders,
  IconSparkle,
  IconStop,
  IconTerminal,
  IconTrash,
  IconUpload,
  IconX,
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
const MAX_ATTACHMENTS = 8;
const MAX_LOCAL_TEXT_CHARS = 80_000;
const ACCEPTED_FILES =
  "image/*,.pdf,.docx,.txt,.md,.json,.csv,.py,.ts,.tsx,.js,.jsx,.html,.css,.yml,.yaml,.xml,.sql,.sh,.log,.go,.rs,.java,.c,.cpp,.h";

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`无法读取文件 ${file.name}`));
    reader.readAsDataURL(file);
  });
}

function isImageFile(file: File): boolean {
  if (file.type.startsWith("image/")) return true;
  return /\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name);
}

function isBinaryDocFile(file: File): boolean {
  return /\.(pdf|docx)$/i.test(file.name);
}

function buildApiMessageContent(msg: { content: string; attachments?: ChatAttachment[] }): string | Array<Record<string, unknown>> {
  const atts = msg.attachments || [];
  const docBlocks = atts
    .filter((a) => a.kind === "file" && a.extractedText)
    .map((a) => `[附件文档: ${a.name}]\n${a.extractedText}\n[/附件文档]`);
  const combinedText = [...docBlocks, msg.content].filter(Boolean).join("\n\n") || "请分析这些附件内容。";
  const images = atts.filter((a) => a.kind === "image" && a.dataUrl);
  if (images.length === 0) return combinedText;
  return [
    { type: "text", text: combinedText },
    ...images.map((img) => ({ type: "image_url", image_url: { url: img.dataUrl! } })),
  ];
}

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
  const [systemPrompt, setSystemPrompt] = useState<string>("你是奇点工厂本地 AI 助手，回答精准、清晰、高效。");
  const [temperature, setTemperature] = useState<number>(0.7);
  const [topP, setTopP] = useState<number>(0.9);
  const [maxTokens, setMaxTokens] = useState<number>(2048);
  const [enableThinking, setEnableThinking] = useState<boolean>(true);
  const [streaming, setStreaming] = useState<boolean>(false);
  const [sessionsOpen, setSessionsOpen] = useState<boolean>(false);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(false);
  const [pendingAttachments, setPendingAttachments] = useState<ChatAttachment[]>([]);
  const [attachBusy, setAttachBusy] = useState<boolean>(false);
  const [attachError, setAttachError] = useState<string>("");
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [selectedSlotId, setSelectedSlotId] = useState<string>("");
  const abortRef = useRef<AbortController | null>(null);

  const readySlots = (runtime?.slots || []).filter((s) => s.status === "ready" && s.served_model_id);
  const activeChatSlot = readySlots.find((s) => s.slot_id === selectedSlotId) ||
    readySlots.find((s) => s.is_primary) || readySlots[0];
  const activeChatModelId = activeChatSlot?.served_model_id || runtime?.served_model_id || "";
  const listEndRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef<number>(0);

  const activeSession = sessions.find((s) => s.id === activeId) || sessions[0];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSessionsOpen(false);
        setInspectorOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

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
      // Fallback when large inline image base64 exceeds localStorage quota: strip image dataUrls only
      try {
        const compact = sessions.slice(0, 20).map((s) => ({
          ...s,
          messages: s.messages.map((m) =>
            m.attachments?.length
              ? {
                  ...m,
                  attachments: m.attachments.map((a) =>
                    a.kind === "image" && (a.dataUrl?.length || 0) > 64_000 ? { ...a, dataUrl: undefined } : a,
                  ),
                }
              : m,
          ),
        }));
        localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
      } catch {
        /* noop */
      }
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

  const handleCopyMessage = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
      } catch {
        /* noop */
      }
      document.body.removeChild(ta);
    }
    setCopiedMsgId(id);
    window.setTimeout(() => {
      setCopiedMsgId((cur) => (cur === id ? null : cur));
    }, 1800);
  };

  const handleAddFiles = async (fileList: FileList | File[]) => {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;
    setAttachError("");
    const remainingSlots = Math.max(0, MAX_ATTACHMENTS - pendingAttachments.length);
    if (remainingSlots === 0) {
      setAttachError(`单条消息最多附加 ${MAX_ATTACHMENTS} 个文件`);
      return;
    }
    const batch = incoming.slice(0, remainingSlots);
    setAttachBusy(true);
    const added: ChatAttachment[] = [];
    const errs: string[] = [];

    for (const file of batch) {
      try {
        if (file.size > 20 * 1024 * 1024) {
          errs.push(`${file.name} 超过 20 MB 限制`);
          continue;
        }
        const id = `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
        if (isImageFile(file)) {
          const dataUrl = await readFileAsDataUrl(file);
          added.push({
            id,
            name: file.name || "screenshot.png",
            kind: "image",
            mime: file.type || "image/png",
            sizeBytes: file.size,
            dataUrl,
          });
        } else if (isBinaryDocFile(file)) {
          const dataUrl = await readFileAsDataUrl(file);
          const extracted = await api.chatExtractFile(file.name, dataUrl);
          added.push({
            id,
            name: extracted.filename || file.name,
            kind: "file",
            mime: file.type || "application/octet-stream",
            sizeBytes: file.size,
            extractedText: extracted.text,
            charCount: extracted.char_count,
            truncated: extracted.truncated,
          });
        } else {
          const rawText = await file.text();
          const truncated = rawText.length > MAX_LOCAL_TEXT_CHARS;
          const cleanText = truncated
            ? `${rawText.slice(0, MAX_LOCAL_TEXT_CHARS)}\n\n...（文件内容已截断至前 ${MAX_LOCAL_TEXT_CHARS.toLocaleString()} 字符）`
            : rawText;
          added.push({
            id,
            name: file.name,
            kind: "file",
            mime: file.type || "text/plain",
            sizeBytes: file.size,
            extractedText: cleanText,
            charCount: cleanText.length,
            truncated,
          });
        }
      } catch (err) {
        errs.push(`${file.name}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }

    if (added.length > 0) {
      setPendingAttachments((prev) => [...prev, ...added].slice(0, MAX_ATTACHMENTS));
    }
    if (errs.length > 0) {
      setAttachError(errs.join("；"));
    }
    setAttachBusy(false);
  };

  const handleRemoveAttachment = (id: string) => {
    setPendingAttachments((prev) => prev.filter((a) => a.id !== id));
  };

  const handleComposerPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items || []);
    const pastedFiles: File[] = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) pastedFiles.push(f);
      }
    }
    if (pastedFiles.length > 0) {
      e.preventDefault();
      void handleAddFiles(pastedFiles);
    }
  };

  const handleDragEnter = (e: React.DragEvent) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    dragDepthRef.current += 1;
    setDragActive(true);
  };

  const handleDragOver = (e: React.DragEvent) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  };

  const handleDragLeave = (e: React.DragEvent) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setDragActive(false);
    if (e.dataTransfer?.files?.length) {
      void handleAddFiles(e.dataTransfer.files);
    }
  };

  const handleSend = async (customText?: string) => {
    const rawText = (customText ?? input).trim();
    const attached = customText !== undefined ? [] : pendingAttachments;
    if ((!rawText && attached.length === 0) || streaming || attachBusy) return;
    if (runtime?.status !== "ready" || !runtime.served_model_id) {
      onOpenLoadModal();
      return;
    }

    const displayText = rawText || (attached.some((a) => a.kind === "image") ? "请分析这张图片的内容。" : "请阅读并总结我上传的附件内容。");
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: displayText,
      attachments: attached.length > 0 ? attached : undefined,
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
    const nextTitle = prevMsgs.length === 0 ? displayText.slice(0, 22) : activeSession.title;

    updateSession(sessionId, (s) => ({
      ...s,
      title: nextTitle,
      updatedAt: Date.now(),
      messages: [...s.messages, userMsg, asstMsg],
    }));
    setInput("");
    if (customText === undefined) {
      setPendingAttachments([]);
      setAttachError("");
    }
    setStreaming(true);

    const payloadMessages = [
      ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }] : []),
      ...prevMsgs.map((m) => ({ role: m.role, content: buildApiMessageContent(m) })),
      { role: "user", content: buildApiMessageContent(userMsg) },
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
      if (activeChatSlot?.slot_id) headers["x-cosmic-slot"] = activeChatSlot.slot_id;
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
      const res = await fetch(`${getApiBase()}/v1/chat/completions`, {
        method: "POST",
        headers,
        signal: ctrl.signal,
        body: JSON.stringify({
          model: activeChatModelId || runtime.served_model_id,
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

  const latestAssistant = [...activeSession.messages].reverse().find((m) => m.role === "assistant" && (m.tps || m.ttftMs || m.tokens));
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);

  return (
    <div
      ref={rootRef}
      className="chat-stage"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {dragActive && (
        <div className="chat-drop-overlay" aria-live="polite">
          <div
            style={{
              width: 56,
              height: 56,
              borderRadius: 18,
              background: "var(--accent-soft)",
              border: "1px solid var(--accent-border)",
              color: "var(--accent)",
              display: "grid",
              placeItems: "center",
            }}
          >
            <IconUpload size={26} />
          </div>
          <div style={{ fontFamily: "var(--font-display)", fontSize: 18, fontWeight: 600 }}>
            松开即可添加图片或文档
          </div>
          <div style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
            支持看图识图（PNG / JPG / WebP）以及 PDF · Word (.docx) · TXT · Markdown · 代码文件
          </div>
        </div>
      )}
      {/* Top Floating Liquid Glass Drawer Triggers — Zero Permanent Sidebars, Zero Lost Controls */}
      <div className="chat-floating-controls">
        <div>
          <button
            type="button"
            className={`chat-glass-chip ${sessionsOpen ? "is-open" : ""}`}
            onClick={() => {
              setSessionsOpen((v) => !v);
              setInspectorOpen(false);
            }}
            aria-expanded={sessionsOpen}
          >
            <IconChat size={13} />
            <span>会话历史</span>
            <span className="dock-badge">{sessions.length}</span>
          </button>
          <button
            type="button"
            className="chat-glass-chip"
            onClick={() => {
              handleNewChat();
              setSessionsOpen(false);
            }}
            title="开启新对话"
          >
            <IconPlus size={13} />
            <span>新建</span>
          </button>
        </div>

        <div>
          <button
            type="button"
            className={`chat-glass-chip ${inspectorOpen ? "is-open" : ""}`}
            onClick={() => {
              setInspectorOpen((v) => !v);
              setSessionsOpen(false);
            }}
            aria-expanded={inspectorOpen}
          >
            <IconSliders size={13} />
            <span>推理参数</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-muted)" }}>
              T {temperature.toFixed(1)}
            </span>
          </button>
        </div>
      </div>

      {/* Floating Frosted Glass Sessions Drawer (100% Preserved) */}
      {sessionsOpen && (
        <aside className="chat-float-drawer is-left" aria-label="会话历史抽屉">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "2px 4px" }}>
            <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink)" }}>
              最近会话 ({sessions.length})
            </span>
            <button
              type="button"
              className="icon-btn"
              style={{ width: 26, height: 26 }}
              onClick={() => setSessionsOpen(false)}
              aria-label="关闭会话历史"
            >
              <IconX size={14} />
            </button>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            style={{ width: "100%" }}
            onClick={() => {
              handleNewChat();
              setSessionsOpen(false);
            }}
          >
            <IconPlus size={14} />
            新建会话
          </button>

          <div className="scroll-area" style={{ flex: 1, display: "flex", flexDirection: "column", gap: 3 }}>
            {sessions.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`session-item ${s.id === activeSession.id ? "active" : ""}`}
                onClick={() => {
                  setActiveId(s.id);
                  setSessionsOpen(false);
                }}
              >
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {s.title || "新对话"}
                </span>
                <span
                  role="button"
                  tabIndex={-1}
                  aria-label="删除会话"
                  onClick={(e) => handleDeleteChat(s.id, e)}
                  style={{ opacity: 0.48, display: "inline-flex", padding: 3 }}
                >
                  <IconTrash size={13} />
                </span>
              </button>
            ))}
          </div>
        </aside>
      )}

      {/* Floating Frosted Glass Parameters Inspector Drawer (100% Preserved) */}
      {inspectorOpen && (
        <aside className="chat-float-drawer is-right scroll-area" aria-label="推理参数与状态抽屉">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "2px 4px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 600, fontSize: 13, color: "var(--ink)" }}>
              <IconSliders size={14} />
              推理参数与状态
            </div>
            <button
              type="button"
              className="icon-btn"
              style={{ width: 26, height: 26 }}
              onClick={() => setInspectorOpen(false)}
              aria-label="关闭推理参数"
            >
              <IconX size={14} />
            </button>
          </div>

          <div className="glass-card-subtle" style={{ padding: "12px 14px" }}>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginBottom: 5 }}>当前运行模型</div>
            {isModelLoaded && runtime?.model ? (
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
                <button type="button" className="btn btn-danger btn-sm" style={{ width: "100%", marginTop: 10 }} onClick={() => onEject()}>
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
                  <LoadTiming runtime={runtime} />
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

          <div className="glass-card-subtle" style={{ padding: "12px 14px", display: "flex", flexDirection: "column", gap: 12 }}>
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

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 12.5, fontWeight: 500, paddingTop: 2 }}>
              <span>显示思考链 (&lt;think&gt;)</span>
              <button
                type="button"
                role="switch"
                aria-checked={enableThinking}
                className={`apple-switch ${enableThinking ? "is-on" : ""}`}
                onClick={() => setEnableThinking((v) => !v)}
              >
                <span className="apple-switch-thumb" />
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* Main Editorial Conversation Canvas */}
      <section
        className="chat-main"
        onClick={() => {
          if (sessionsOpen) setSessionsOpen(false);
          if (inspectorOpen) setInspectorOpen(false);
        }}
      >
        <div className="chat-messages scroll-area">
          {activeSession.messages.length === 0 ? (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 20,
                padding: "12px 0 8px",
                minHeight: "min(58dvh, 470px)",
              }}
            >
              {/* Theme-Paired 3D Optical Liquid Glass Centerpiece + Official Logo */}
              <div
                className="chat-hero-anim shen-art-pair"
                style={{
                  width: 248,
                  height: 132,
                  borderRadius: 24,
                  border: "1px solid var(--glass-border)",
                  boxShadow: "var(--shadow-dock)",
                }}
              >
                <img className="art-light" src="./art/hero-light.jpg" alt="Cosmic Optical Glass" />
                <img className="art-dark" src="./art/hero-dark.jpg" alt="Cosmic Optical Glass Dark" />
                <div
                  style={{
                    position: "absolute",
                    bottom: 10,
                    right: 10,
                    borderRadius: 11,
                    padding: 3,
                    background: "var(--glass-bg)",
                    backdropFilter: "blur(16px)",
                    border: "1px solid var(--glass-border)",
                    boxShadow: "0 6px 16px rgba(0,0,0,0.18)",
                  }}
                >
                  <CosmicLogo size={26} />
                </div>
              </div>

              <div className="chat-hero-anim" style={{ textAlign: "center", maxWidth: 520 }}>
                <h1
                  style={{
                    margin: 0,
                    fontFamily: "var(--font-display)",
                    fontSize: "clamp(1.85rem, 1.5rem + 0.9vw, 2.4rem)",
                    fontWeight: 600,
                    letterSpacing: "-0.03em",
                    color: "var(--ink)",
                    lineHeight: 1.18,
                  }}
                >
                  {factoryName}
                </h1>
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
                    <div><LoadTiming runtime={runtime} />{runtime.load_stage || "正在加载权重…"}</div>
                    <button type="button" className="btn btn-sm" onClick={onOpenLoadModal}>
                      查看日志
                    </button>
                  </div>
                </div>
              ) : !isModelLoaded && (
                <div className="chat-hero-anim">
                  <button type="button" className="btn btn-primary btn-lg" onClick={onOpenLoadModal}>
                    <IconPlay size={14} />
                    加载本地模型
                  </button>
                </div>
              )}

              <div
                className="chat-hero-anim"
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  justifyContent: "center",
                  gap: 10,
                  maxWidth: 740,
                  marginTop: 2,
                }}
              >
                {STARTERS.map((st) => {
                  const Icon = st.icon;
                  return (
                    <button
                      key={st.title}
                      type="button"
                      className="btn"
                      style={{
                        minHeight: 38,
                        padding: "0 16px",
                        gap: 8,
                        color: "var(--ink-secondary)",
                      }}
                      title={st.prompt}
                      onClick={() => handleSend(st.prompt)}
                    >
                      <Icon size={14} />
                      <span>{st.title}</span>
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
                        className="chat-thinking-box"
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
                        <div style={{ marginTop: 8, whiteSpace: "pre-wrap", lineHeight: 1.65, color: "var(--ink-secondary)" }}>
                          {m.reasoning}
                        </div>
                      </details>
                    )}
                    {m.attachments && m.attachments.length > 0 && (
                      <div className="chat-bubble-attachments">
                        {m.attachments.map((att) =>
                          att.kind === "image" && att.dataUrl ? (
                            <img key={att.id} className="chat-bubble-img" src={att.dataUrl} alt={att.name} />
                          ) : (
                            <span key={att.id} className="chat-bubble-doc" title={att.name}>
                              <IconFileText size={13} />
                              <span style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                {att.name}
                              </span>
                              {att.charCount ? (
                                <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--ink-muted)" }}>
                                  {att.charCount.toLocaleString()} 字
                                </span>
                              ) : null}
                            </span>
                          ),
                        )}
                      </div>
                    )}
                    {m.role === "assistant" ? (
                      m.content ? (
                        <MarkdownMessage content={m.content} isStreaming={isActiveStream} />
                      ) : (
                        <div style={{ lineHeight: 1.75, color: "var(--ink-secondary)" }}>
                          {isActiveStream
                            ? m.reasoning
                              ? "思考完成，即将输出正文…"
                              : "正在首字预填充（Prefill）…"
                            : ""}
                        </div>
                      )
                    ) : (
                      <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.75 }}>{m.content}</div>
                    )}
                    {m.role === "assistant" && (m.content || m.tps || m.ttftMs || isActiveStream) && (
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
                        {m.content && !isActiveStream && (
                          <button
                            type="button"
                            className={`md-copy-btn ${copiedMsgId === m.id ? "is-copied" : ""}`}
                            style={{ marginLeft: "auto" }}
                            onClick={() => void handleCopyMessage(m.id, m.content)}
                            title="复制完整回复（Markdown）"
                          >
                            {copiedMsgId === m.id ? <IconCheck size={11} /> : <IconCopy size={11} />}
                            <span>{copiedMsgId === m.id ? "已复制" : "复制"}</span>
                          </button>
                        )}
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

        {/* Floating Frosted Liquid Glass Composer + Live Speed HUD */}
        <div className="composer-dock">
          {latestAssistant && (
            <div style={{ display: "flex", justifyContent: "center" }}>
              <div className="chat-telemetry-hud">
                <span className={`status-dot ${streaming ? "loading" : "ready"}`} />
                {latestAssistant.engine && <span>{latestAssistant.engine}</span>}
                {latestAssistant.tps && <span style={{ color: "var(--ink)", fontWeight: 600 }}>{latestAssistant.tps} tok/s</span>}
                {latestAssistant.ttftMs && <span>首字 {latestAssistant.ttftMs}ms</span>}
                {latestAssistant.tokens && <span>{latestAssistant.tokens} tok</span>}
              </div>
            </div>
          )}

          <div className="composer-box">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept={ACCEPTED_FILES}
              style={{ display: "none" }}
              aria-label="上传图片或文档附件"
              onChange={(e) => {
                if (e.target.files?.length) {
                  void handleAddFiles(e.target.files);
                }
                e.target.value = "";
              }}
            />

            {(pendingAttachments.length > 0 || attachBusy || attachError) && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {pendingAttachments.length > 0 && (
                  <div className="chat-attach-strip">
                    {pendingAttachments.map((att) => (
                      <div key={att.id} className="chat-attach-chip" title={att.name}>
                        {att.kind === "image" && att.dataUrl ? (
                          <img className="chat-attach-thumb" src={att.dataUrl} alt={att.name} />
                        ) : (
                          <span
                            style={{
                              width: 28,
                              height: 28,
                              borderRadius: 8,
                              background: "var(--surface-panel)",
                              border: "1px solid var(--line)",
                              display: "grid",
                              placeItems: "center",
                              color: "var(--accent)",
                              flexShrink: 0,
                            }}
                          >
                            <IconFileText size={14} />
                          </span>
                        )}
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <div style={{ fontWeight: 500, fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {att.name}
                          </div>
                          <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                            {att.kind === "image"
                              ? fmtBytes(att.sizeBytes)
                              : `${(att.charCount || 0).toLocaleString()} 字${att.truncated ? " · 已截断" : ""}`}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="chat-attach-remove"
                          onClick={() => handleRemoveAttachment(att.id)}
                          aria-label={`移除 ${att.name}`}
                        >
                          <IconX size={12} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
                {attachBusy && (
                  <div style={{ fontSize: 11.5, color: "var(--accent)" }}>正在解析上传的附件…</div>
                )}
                {attachError && (
                  <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{attachError}</div>
                )}
              </div>
            )}

            <textarea
              placeholder={
                isModelLoaded
                  ? `向 ${runtime?.model?.name || "当前模型"} 提问，支持拖入/粘贴图片与 PDF/Word/代码文件（Enter 发送 · Shift+Enter 换行）…`
                  : "先点击下方或右上角选择本地模型，支持拖入图片或文档附件…"
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onPaste={handleComposerPaste}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
            />

            <div className="composer-toolbar">
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ minHeight: 30, padding: "0 10px", gap: 5 }}
                  onClick={() => fileInputRef.current?.click()}
                  disabled={attachBusy}
                  title="上传图片（看图）或 PDF / Word / TXT / 代码文档"
                >
                  <IconPaperclip size={13} />
                  <span>附件</span>
                  {pendingAttachments.length > 0 && (
                    <span className="dock-badge accent">{pendingAttachments.length}</span>
                  )}
                </button>

                {readySlots.length > 1 ? (
                  <div style={{ minWidth: 185, maxWidth: 245 }}>
                    <ApplePillDropdown
                      ariaLabel="切换当前对话并发模型"
                      compact
                      fullWidth
                      value={activeChatSlot?.slot_id || ""}
                      onChange={(val) => setSelectedSlotId(val)}
                      options={readySlots.map((s) => ({
                        value: s.slot_id,
                        label: [s.model?.name || s.served_model_id,
                          readySlots.some(other => other !== s && other.served_model_id === s.served_model_id)
                            ? s.backend_name || s.slot_id : ""].filter(Boolean).join(" · "),
                        subtitle: `${s.engine_label || formatEngineLabel(s.engine_id)}${s.gpu_ids ? ` · GPU ${s.gpu_ids}` : ""}`,
                      }))}
                    />
                  </div>
                ) : (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ minHeight: 30, padding: "0 11px", gap: 6, maxWidth: 230 }}
                    onClick={onOpenLoadModal}
                    title="切换或配置当前本地模型"
                  >
                    <span className={`status-dot ${runtime?.status || "idle"}`} />
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {isModelLoaded && runtime?.model ? runtime.model.name : "选择本地模型"}
                    </span>
                    <IconChevronDown size={12} />
                  </button>
                )}
                {activeChatSlot && readySlots.length > 1 && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ minHeight: 30, padding: "0 9px", fontSize: 11 }}
                    onClick={onOpenLoadModal}
                    title="管理或继续并发挂载模型"
                  >
                    {readySlots.length} 并发
                  </button>
                )}

                <label
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 7,
                    fontSize: 12,
                    fontWeight: 500,
                    color: "var(--ink-secondary)",
                    cursor: "pointer",
                    userSelect: "none",
                  }}
                >
                  <button
                    type="button"
                    role="switch"
                    aria-checked={enableThinking}
                    className={`apple-switch ${enableThinking ? "is-on" : ""}`}
                    onClick={() => setEnableThinking((v) => !v)}
                  >
                    <span className="apple-switch-thumb" />
                  </button>
                  <span>深度思考</span>
                </label>

                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ minHeight: 30, padding: "0 10px", fontSize: 11.5, color: "var(--ink-muted)" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    setInspectorOpen((v) => !v);
                    setSessionsOpen(false);
                  }}
                  title="调节系统提示词、Temperature、Top-P 与 Max Tokens"
                >
                  <IconSliders size={12} />
                  <span>T {temperature.toFixed(1)} · {maxTokens}</span>
                </button>
              </div>

              {streaming ? (
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  style={{ minHeight: 34, padding: "0 14px" }}
                  onClick={() => abortRef.current?.abort()}
                >
                  <IconStop size={12} /> 停止
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  style={{ minHeight: 34, padding: "0 16px" }}
                  onClick={() => void handleSend()}
                  disabled={(!input.trim() && pendingAttachments.length === 0) || attachBusy}
                >
                  <IconSend size={13} /> 发送
                </button>
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
