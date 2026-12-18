import { remainingLabel } from "../lib/loadTiming";
import { factoryName } from "../lib/brand";
import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel } from "../lib/api";
import type {
  CosmicAccountStatus,
  GatewayApiKeyItem,
  GatewayLivePayload,
  GatewayLogEntry,
  LocalModel,
  PluginsPayload,
  RuntimeStatus,
  TunnelStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconArrowUpRight,
  IconBolt,
  IconBot,
  IconCheck,
  IconCloud,
  IconCopy,
  IconGlobe,
  IconLock,
  IconNetwork,
  IconPlay,
  IconPlus,
  IconRefresh,
  IconShield,
  IconStop,
  IconTerminal,
  IconTrash,
  ModelAvatar,
} from "../components/Icons";

gsap.registerPlugin(useGSAP);

interface Props {
  runtime: RuntimeStatus | null;
  plugins: PluginsPayload | null;
  tunnel: TunnelStatus | null;
  account: CosmicAccountStatus | null;
  models: LocalModel[];
  onOpenLoadModal?: () => void;
  onEject?: (slotId?: string) => Promise<void>;
  onSetPrimary?: (slotId: string) => Promise<void>;
  onRefreshAll: () => void;
}

type SnippetTab = "curl" | "python" | "image" | "video" | "speech" | "avatar" | "claude" | "codex";

export const DeveloperView: React.FC<Props> = ({
  runtime,
  plugins,
  tunnel,
  account,
  models,
  onOpenLoadModal,
  onEject,
  onSetPrimary,
  onRefreshAll,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [logs, setLogs] = useState<GatewayLogEntry[]>([]);
  const [live, setLive] = useState<GatewayLivePayload | null>(null);
  const [extraKeys, setExtraKeys] = useState<GatewayApiKeyItem[]>([]);
  const [newKeyName, setNewKeyName] = useState<string>("");
  const [keyBusy, setKeyBusy] = useState<boolean>(false);
  const [apiKey, setApiKey] = useState<string>("");
  const [dashboardPin, setDashboardPin] = useState<string>("");
  const [pinBusy, setPinBusy] = useState<boolean>(false);
  const [snippetTab, setSnippetTab] = useState<SnippetTab>("curl");
  const [copiedId, setCopiedId] = useState<string>("");
  const [toast, setToast] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [tunnelBusy, setTunnelBusy] = useState<boolean>(false);
  const [botBusy, setBotBusy] = useState<boolean>(false);
  const [botUseTunnel, setBotUseTunnel] = useState<boolean>(true);
  const [accountBusy, setAccountBusy] = useState<boolean>(false);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".dev-stagger", {
          y: 10,
          opacity: 0,
          duration: 0.3,
          stagger: 0.045,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef },
  );

  const notify = (text: string, kind: "ok" | "err" = "ok") => {
    setToast({ kind, text });
    window.setTimeout(() => setToast(null), 4200);
  };

  useEffect(() => {
    api.config().then((c) => setApiKey(String(c.api_key || ""))).catch(() => {});
    api.gatewayKeys().then((r) => {
      if (r.primary_key) setApiKey(r.primary_key);
      setExtraKeys(r.keys || []);
    }).catch(() => {});
    const poll = () => {
      api.gatewayLive().then((r) => {
        setLive(r);
        setLogs(r.recent_logs || []);
      }).catch(() => {
        api.gatewayLogs().then((r) => setLogs(r.entries)).catch(() => {});
      });
    };
    poll();
    const t = window.setInterval(poll, 1600);
    return () => window.clearInterval(t);
  }, []);

  useEffect(() => {
    if (tunnel?.api_key) setApiKey(tunnel.api_key);
  }, [tunnel?.api_key]);

  useEffect(() => {
    if (account?.dashboard_pin) {
      setDashboardPin(account.dashboard_pin);
    } else {
      api.getDashboardPin().then((r) => setDashboardPin(r.pin)).catch(() => {});
    }
  }, [account?.dashboard_pin]);

  const handleCreateExtraKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setKeyBusy(true);
    try {
      const res = await api.createGatewayKey(newKeyName.trim());
      setExtraKeys(res.keys || []);
      setNewKeyName("");
      notify(`已生成密钥「${res.key.name}」`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), "err");
    } finally {
      setKeyBusy(false);
    }
  };

  const handleDeleteExtraKey = async (id: string) => {
    try {
      const res = await api.deleteGatewayKey(id);
      setExtraKeys(res.keys || []);
      notify("已删除密钥");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), "err");
    }
  };

  const handleSavePin = async (override?: string) => {
    setPinBusy(true);
    try {
      const res = await api.setDashboardPin(override ?? dashboardPin.trim());
      setDashboardPin(res.pin);
      notify(`远程 PIN 码已更新为 ${res.pin}`);
      onRefreshAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    } finally {
      setPinBusy(false);
    }
  };

  const copyText = (id: string, text: string) => {
    if (!text) return;
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(""), 1500);
  };

  const handleToggleTunnel = async () => {
    setTunnelBusy(true);
    try {
      if (tunnel?.connected || tunnel?.enabled) {
        await api.tunnelStop();
        notify("已关闭内网穿透");
      } else {
        const res = await api.tunnelStart();
        notify(res.connected ? "内网穿透已上线" : res.error || "穿透连接中…", res.error ? "err" : "ok");
      }
      onRefreshAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    } finally {
      setTunnelBusy(false);
    }
  };

  const handleRegenKey = async () => {
    try {
      const res = await api.tunnelRegenerateKey();
      setApiKey(res.api_key);
      notify("已生成新 API Key");
      onRefreshAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    }
  };

  const handleSaveKey = async () => {
    await api.patchConfig({ api_key: apiKey.trim() });
    notify("已保存 API Key");
    onRefreshAll();
  };

  const handleImportCosmicBot = async () => {
    setBotBusy(true);
    try {
      const res = await api.importCosmicBot(botUseTunnel && Boolean(tunnel?.api_url));
      notify(res.message);
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    } finally {
      setBotBusy(false);
    }
  };

  const handleSyncCloudChannel = async () => {
    setAccountBusy(true);
    try {
      await api.accountBindChannel();
      notify("已同步最新穿透地址与模型列表");
      onRefreshAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    } finally {
      setAccountBusy(false);
    }
  };

  const handleLogoutAccount = async () => {
    setAccountBusy(true);
    try {
      await api.accountLogout();
      notify("已解除云端算力绑定");
      onRefreshAll();
    } finally {
      setAccountBusy(false);
    }
  };

  const activeApiUrl = tunnel?.connected && tunnel.api_url ? tunnel.api_url : tunnel?.lan_api_url || "http://127.0.0.1:1234/v1";
  const activeBaseUrl = activeApiUrl.replace(/\/v1$/, "");
  const modelId = runtime?.served_model_id || runtime?.model?.name || models[0]?.name || "cosmic-vllm-model";
  const keyText = apiKey.trim() || "sk-cvllm-local";

  const snippets: Record<SnippetTab, { label: string; code: string }> = {
    curl: {
      label: "cURL",
      code: `curl ${activeApiUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{
    "model": "${modelId}",
    "messages": [{"role": "user", "content": "你好，奇点工厂！"}],
    "stream": true
  }'`,
    },
    python: {
      label: "Python 对话",
      code: `from openai import OpenAI

client = OpenAI(base_url="${activeApiUrl}", api_key="${keyText}")
resp = client.chat.completions.create(
    model="${modelId}",
    messages=[{"role": "user", "content": "你好"}],
)
print(resp.choices[0].message.content)`,
    },
    image: {
      label: "图片生成 API",
      code: `# 文生图 / 图生图 (OpenAI 标准 /v1/images/generations，兼容 FLUX.2 / Z-Image / Qwen-Image)
curl ${activeApiUrl}/images/generations \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{
    "model": "cosmic-image-flux2-klein-4b",
    "prompt": "极简暖白工业设计AI算力工作站，自然窗光，摄影棚级微距质感",
    "size": "1024x1024",
    "response_format": "url"
  }'`,
    },
    speech: {
      label: "语音 TTS / ASR",
      code: `# 1. 文字转语音 / 声音克隆 (OpenAI 标准接口)
curl ${activeApiUrl}/audio/speech \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{"model":"cosmic-speech-kokoro","voice":"zh-female-warm","input":"你好，这是奇点工厂本地语音合成！","response_format":"wav"}' \\
  --output cosmic-speech.wav

# 2. 语音转文字 / 自动 SRT 字幕
curl ${activeApiUrl}/audio/transcriptions \\
  -H "Authorization: Bearer ${keyText}" \\
  -F "model=cosmic-asr-whisper-turbo" \\
  -F "file=@cosmic-speech.wav"`,
    },
    video: {
      label: "视频生成 API",
      code: `# 1. 提交本地文生视频 / 图生视频异步任务 (与 CosmicAPI / OpenAI 协议兼容)
curl ${activeApiUrl}/videos \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{
    "model": "cosmic-video-wan21-1.3b",
    "prompt": "赛博朋克雨夜霓虹街道，电影级航拍推进镜头",
    "size": "832x480",
    "seconds": 3
  }'

# 2. 轮询进度 & 下载 MP4 成片
curl -H "Authorization: Bearer ${keyText}" ${activeApiUrl}/videos/<task_id>
curl -H "Authorization: Bearer ${keyText}" ${activeApiUrl}/videos/<task_id>/content -o output.mp4`,
    },
    avatar: {
      label: "口播数字人 API",
      code: `# 真实神经唇形同步口播数字人 (实时唇形 v1.5 / 单图主播 v2 / 超清影视 v1.6)
curl ${activeApiUrl}/digital-human/generations \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{
    "model": "cosmic-avatar-musetalk",
    "avatar_id": "<your_avatar_id>",
    "text": "大家好，今天带你实测本地私有化部署的奇点工厂全模态工作台！",
    "voice": "zh-female-warm",
    "aspect_ratio": "9:16"
  }'

# 轮询与下载成片 MP4
curl -H "Authorization: Bearer ${keyText}" ${activeApiUrl}/digital-human/<task_id>/content -o koubo.mp4`,
    },
    claude: {
      label: "Claude Code",
      code: `export ANTHROPIC_BASE_URL="${activeBaseUrl}"
export ANTHROPIC_AUTH_TOKEN="${keyText}"
export ANTHROPIC_MODEL="${modelId}"
claude`,
    },
    codex: {
      label: "Codex",
      code: `OPENAI_BASE_URL=${activeApiUrl}
OPENAI_API_KEY=${keyText}
MODEL=${modelId}`,
    },
  };

  const boundChannel = account?.channels?.[0] || account?.account?.channel;

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ gap: 24 }}>
      {/* Clean Page Header */}
      <div className="page-header dev-stagger">
        <h1 className="page-title">API 网关</h1>
        <button type="button" className="btn btn-sm" onClick={onRefreshAll}>
          <IconRefresh size={14} /> 刷新
        </button>
      </div>

      {toast && (
        <div
          className="glass-card"
          style={{
            padding: "11px 16px",
            borderColor: toast.kind === "ok" ? "rgba(63, 115, 84, 0.36)" : "rgba(181, 63, 55, 0.36)",
            background: toast.kind === "ok" ? "var(--ok-soft)" : "var(--danger-soft)",
            color: toast.kind === "ok" ? "var(--ok)" : "var(--danger)",
            fontWeight: 500,
            fontSize: 13,
            display: "flex",
            alignItems: "center",
            gap: 8,
          }}
        >
          {toast.kind === "ok" ? <IconCheck size={15} /> : <IconAlertTriangle size={15} />}
          <span>{toast.text}</span>
        </div>
      )}

      {/* SECTION 1: Running Service & Concurrency */}
      <section className="dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <h2 className="section-title">服务状态</h2>
          <span className={`tag ${tunnel?.connected ? "ok" : ""}`}>
            <span className={`status-dot ${tunnel?.connected ? "ready" : "idle"}`} style={{ width: 6, height: 6 }} />
            {tunnel?.connected ? `穿透在线 · 已转发 ${tunnel.requests_proxied} 次` : "仅本地监听 :1234"}
          </span>
        </div>

        <div className="apple-titanium-card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 14, minWidth: 0 }}>
              <ModelAvatar
                avatarUrl={runtime?.model?.avatar_url}
                vendor={runtime?.model?.vendor}
                name={runtime?.model?.name || factoryName}
                size={48}
              />
              <div style={{ minWidth: 0 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span style={{ fontWeight: 600, fontSize: 15.5, color: "var(--ink)" }}>
                    {runtime?.status === "ready" && runtime.model
                      ? runtime.model.name
                      : runtime?.status === "loading"
                        ? `${remainingLabel(runtime)} · ${runtime.model?.name || ""}`
                        : "尚未加载模型"}
                  </span>
                  <span className={`tag ${runtime?.status === "ready" ? "ok" : runtime?.status === "loading" ? "cyan" : ""}`}>
                    {runtime?.status === "ready"
                      ? runtime.engine_label || formatEngineLabel(runtime.engine_id)
                      : runtime?.status === "loading"
                        ? "加载中"
                        : "待命"}
                  </span>
                  {runtime?.context_length && (
                    <span className="tag">{Math.round(runtime.context_length / 1024)}K 上下文</span>
                  )}
                </div>
              </div>
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              {onOpenLoadModal && (
                <button type="button" className="btn btn-primary" onClick={onOpenLoadModal}>
                  <IconBolt size={14} />
                  {runtime?.status === "ready" ? "并发挂载 / 管理" : "加载模型"}
                </button>
              )}
              {runtime?.status === "ready" && onEject && (
                <button type="button" className="btn btn-danger" onClick={() => void onEject()}>
                  <IconStop size={12} /> 卸载
                </button>
              )}
            </div>
          </div>

          {/* Multi-Model Concurrent Pool Strip */}
          {runtime?.slots && runtime.slots.length > 1 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 4, borderTop: "1px solid var(--line)" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>并发在线模型槽位（按请求 <code className="md-inline-code">model</code> 名称自动路由）</span>
                <span className="tag ok">{runtime.slots.filter((s) => s.status === "ready").length} / {runtime.slots.length} 就绪</span>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {runtime.slots.map((slot) => (
                  <div
                    key={slot.slot_id}
                    className="glass-card-subtle"
                    style={{
                      padding: "8px 11px",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 8,
                      borderColor: slot.is_primary ? "var(--accent-border)" : "var(--line)",
                    }}
                  >
                    <span className={`status-dot ${slot.status}`} style={{ width: 7, height: 7 }} />
                    <span style={{ fontWeight: 600, fontSize: 12.5, color: "var(--ink)" }}>
                      {slot.served_model_id || slot.model?.name}
                    </span>
                    {slot.gpu_ids && <span className="tag indigo" style={{ height: 19, fontSize: 10 }}>GPU {slot.gpu_ids}</span>}
                    {slot.is_primary ? (
                      <span className="tag ok" style={{ height: 19, fontSize: 10 }}>主</span>
                    ) : onSetPrimary ? (
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ minHeight: 22, padding: "0 7px", fontSize: 10.5 }}
                        onClick={() => void onSetPrimary(slot.slot_id)}
                      >
                        设为主
                      </button>
                    ) : null}
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ minHeight: 22, padding: "0 7px", fontSize: 10.5 }}
                      onClick={() => copyText(`slot-${slot.slot_id}`, slot.served_model_id || slot.model?.name || "")}
                    >
                      {copiedId === `slot-${slot.slot_id}` ? <IconCheck size={10} /> : <IconCopy size={10} />}
                    </button>
                    {onEject && (
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        style={{ minHeight: 22, padding: "0 7px", fontSize: 10.5 }}
                        onClick={() => void onEject(slot.slot_id)}
                      >
                        <IconStop size={9} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="grid-4">
            <div className="glass-card-subtle" style={{ padding: "12px 14px" }}>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>实时并发</div>
              <div style={{ fontSize: 22, fontWeight: 600, fontFamily: "var(--font-mono)", color: (live?.stats.active_count || 0) > 0 ? "var(--ok)" : "var(--ink)", marginTop: 4 }}>
                {live?.stats.active_count ?? 0}
              </div>
            </div>
            <div className="glass-card-subtle" style={{ padding: "12px 14px" }}>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>平均速度</div>
              <div style={{ fontSize: 22, fontWeight: 600, fontFamily: "var(--font-mono)", color: "var(--accent)", marginTop: 4 }}>
                {live?.stats.avg_tps ? `${live.stats.avg_tps}` : "--"}
                <span style={{ fontSize: 12, fontWeight: 500, color: "var(--ink-muted)", marginLeft: 4 }}>tok/s</span>
              </div>
            </div>
            <div className="glass-card-subtle" style={{ padding: "12px 14px" }}>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>显存占用</div>
              <div style={{ fontSize: 18, fontWeight: 600, fontFamily: "var(--font-mono)", color: "var(--ink)", marginTop: 6 }}>
                {live?.hardware?.gpus?.length
                  ? `${(live.hardware.gpus.reduce((m, g) => m + g.vram_used_mib, 0) / 1024).toFixed(1)} / ${live.hardware.total_vram_gib.toFixed(0)}G`
                  : "--"}
              </div>
            </div>
            <div className="glass-card-subtle" style={{ padding: "12px 14px" }}>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>累计请求</div>
              <div style={{ fontSize: 22, fontWeight: 600, fontFamily: "var(--font-mono)", color: "var(--ink)", marginTop: 4 }}>
                {live?.stats.total_requests ?? logs.length}
              </div>
            </div>
          </div>

          {(live?.active_tasks?.length || 0) > 0 && (
            <div
              style={{
                padding: "9px 12px",
                borderRadius: 10,
                background: "var(--accent-soft)",
                border: "1px solid var(--accent-border)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 8,
                fontSize: 12,
                fontFamily: "var(--font-mono)",
              }}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 7, color: "var(--ink)" }}>
                <span className="status-dot loading" />
                <strong>{live!.active_tasks[0].source}</strong>
                <span style={{ color: "var(--ink-muted)" }}>{live!.active_tasks[0].model}</span>
              </span>
              <span style={{ color: "var(--accent)", fontWeight: 600 }}>
                {live!.active_tasks[0].tps} tok/s · {live!.active_tasks[0].tokens} tok
              </span>
            </div>
          )}
        </div>
      </section>

      {/* SECTION 2: Tunnel Addresses & Cosmic Bot Import */}
      <section className="dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <h2 className="section-title">远程穿透与接入</h2>
        </div>

        <div className="grid-2">
          {/* Tunnel & PIN Card */}
          <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
              <span style={{ fontWeight: 600, fontSize: 15, display: "inline-flex", alignItems: "center", gap: 8 }}>
                <IconGlobe size={16} />
                连接地址
              </span>
              <button
                type="button"
                className={`btn btn-sm ${tunnel?.connected ? "btn-danger" : "btn-primary"}`}
                onClick={handleToggleTunnel}
                disabled={tunnelBusy}
              >
                {tunnel?.connected ? <IconStop size={11} /> : <IconPlay size={11} />}
                {tunnelBusy ? "处理中…" : tunnel?.connected ? "关闭穿透" : "开启穿透"}
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {[
                {
                  id: "dash-pub",
                  label: "公网控制台",
                  val: tunnel?.connected ? tunnel.dashboard_url : "开启穿透后生成",
                  ready: Boolean(tunnel?.connected && tunnel.dashboard_url),
                  openable: true,
                },
                {
                  id: "api-pub",
                  label: "公网 API 地址",
                  val: tunnel?.connected ? tunnel.api_url : "开启穿透后生成",
                  ready: Boolean(tunnel?.connected && tunnel.api_url),
                  openable: false,
                },
                {
                  id: "lan-url",
                  label: tunnel?.lan_ips?.length ? "局域网直连" : "本机地址",
                  val: tunnel?.lan_dashboard_url || "http://127.0.0.1:1234/",
                  ready: true,
                  openable: true,
                },
              ].map((row) => (
                <div
                  key={row.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    padding: "9px 12px",
                    borderRadius: 10,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>{row.label}</div>
                    <div
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 12,
                        fontWeight: 600,
                        color: row.ready ? "var(--accent)" : "var(--ink-muted)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {row.val}
                    </div>
                  </div>
                  {row.ready && (
                    <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                      {row.openable && (
                        <a href={row.val} target="_blank" rel="noreferrer noopener" className="btn btn-sm" style={{ textDecoration: "none" }}>
                          打开
                        </a>
                      )}
                      <button type="button" className="btn btn-sm" onClick={() => copyText(row.id, row.val)}>
                        {copiedId === row.id ? <IconCheck size={13} /> : <IconCopy size={13} />}
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div
              style={{
                padding: "10px 12px",
                borderRadius: 10,
                background: "var(--surface-pin-banner)",
                border: "1px solid var(--accent-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: 8,
              }}
            >
              <span style={{ fontSize: 12, fontWeight: 600, color: "var(--ink)", display: "inline-flex", alignItems: "center", gap: 6 }}>
                <IconLock size={13} />
                远程 PIN 码
              </span>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <input
                  type="text"
                  inputMode="numeric"
                  maxLength={6}
                  className="input input-num"
                  style={{ width: 104, minHeight: 30, padding: "4px 8px", letterSpacing: "0.2em", textAlign: "center" }}
                  value={dashboardPin}
                  onChange={(e) => setDashboardPin(e.target.value.replace(/[^0-9]/g, "").slice(0, 6))}
                />
                <button type="button" className="btn btn-sm btn-primary" disabled={pinBusy} onClick={() => handleSavePin()}>
                  保存
                </button>
                <button type="button" className="btn btn-sm" disabled={pinBusy} onClick={() => handleSavePin("random")}>
                  随机
                </button>
              </div>
            </div>
          </div>

          {/* Cosmic Bot One-Click Import Card */}
          <div className="glass-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 14 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                <span style={{ fontWeight: 600, fontSize: 15, display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <IconBot size={17} />
                  导入到奇点智能体
                </span>
                <span className="tag">原生集成</span>
              </div>
              <p style={{ margin: 0, fontSize: 13, color: "var(--ink-secondary)", lineHeight: 1.6 }}>
                将当前地址、密钥与本地模型清单一键写入奇点智能体。
              </p>

              <div className="seg-pills" style={{ alignSelf: "flex-start" }}>
                <button
                  type="button"
                  className={`seg-btn ${!botUseTunnel ? "active" : ""}`}
                  onClick={() => setBotUseTunnel(false)}
                >
                  本地直连
                </button>
                <button
                  type="button"
                  className={`seg-btn ${botUseTunnel ? "active" : ""}`}
                  onClick={() => setBotUseTunnel(true)}
                >
                  公网穿透（跨设备）
                </button>
              </div>

              <div className="glass-card-subtle" style={{ padding: "11px 13px", display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span style={{ color: "var(--ink-muted)" }}>可导入模型</span>
                  <strong>{Math.max(models.length, runtime?.served_model_id ? 1 : 0)} 个</strong>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span style={{ color: "var(--ink-muted)" }}>默认模型</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--accent)" }}>
                    {runtime?.served_model_id || models[0]?.name || "待加载"}
                  </span>
                </div>
              </div>
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                style={{ flex: 1 }}
                onClick={handleImportCosmicBot}
                disabled={botBusy}
              >
                <IconBot size={15} />
                {botBusy ? "导入中…" : "一键导入奇点智能体"}
              </button>
              <a
                href="https://cosmicagi.cn/software#download-center"
                target="_blank"
                rel="noreferrer noopener"
                className="btn btn-lg"
                style={{ textDecoration: "none" }}
              >
                下载
                <IconArrowUpRight size={14} />
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 3: Cloud Account Binding & API Keys */}
      <section className="dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <h2 className="section-title">云端通道与密钥</h2>
        </div>

        <div className="grid-2">
          {/* Cloud Channel Card */}
          <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconCloud size={16} />
                云端个人分区
              </span>
              <span className={`tag ${account?.logged_in ? "ok" : ""}`}>
                {account?.logged_in ? "已同步" : "未绑定"}
              </span>
            </div>

            {account?.logged_in ? (
              <>
                <div className="glass-card-subtle" style={{ padding: "11px 13px", display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5 }}>
                  <div>
                    <span style={{ color: "var(--ink-muted)" }}>绑定账号：</span>
                    <strong>{account.account.username}</strong> ({account.account.site === "cn" ? "牛来 API" : "CosmicAPI"})
                  </div>
                  <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    <span style={{ color: "var(--ink-muted)" }}>通道地址：</span>
                    <code style={{ fontFamily: "var(--font-mono)", color: "var(--accent)", fontWeight: 600 }}>
                      {boundChannel?.base_url || activeApiUrl}
                    </code>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, marginTop: "auto" }}>
                  <button type="button" className="btn btn-primary btn-sm" onClick={handleSyncCloudChannel} disabled={accountBusy}>
                    同步模型与密钥
                  </button>
                  <button type="button" className="btn btn-danger btn-sm" onClick={handleLogoutAccount} disabled={accountBusy}>
                    解除绑定
                  </button>
                </div>
              </>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                请在主机端登录后绑定。
              </div>
            )}
          </div>

          {/* API Keys Card */}
          <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconShield size={15} />
                API 密钥管理
              </span>
              <button type="button" className="btn btn-sm" onClick={handleRegenKey}>重置主 Key</button>
            </div>

            <div style={{ display: "flex", gap: 6 }}>
              <input
                type="text"
                className="input input-num"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="主 API Key"
              />
              <button type="button" className="btn btn-sm" onClick={handleSaveKey}>保存</button>
              <button type="button" className="btn btn-sm" onClick={() => copyText("apikey", apiKey)}>
                {copiedId === "apikey" ? <IconCheck size={13} /> : <IconCopy size={13} />}
              </button>
            </div>

            <form onSubmit={handleCreateExtraKey} style={{ display: "flex", gap: 6 }}>
              <input
                type="text"
                className="input"
                style={{ minHeight: 34 }}
                placeholder="新增设备密钥备注（如 MacBook / 手机）"
                value={newKeyName}
                onChange={(e) => setNewKeyName(e.target.value)}
              />
              <button type="submit" className="btn btn-primary btn-sm" disabled={keyBusy}>
                <IconPlus size={13} /> 新增
              </button>
            </form>

            {extraKeys.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {extraKeys.map((item) => (
                  <div
                    key={item.id}
                    className="glass-card-subtle"
                    style={{ padding: "7px 10px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <span style={{ fontSize: 12, fontWeight: 600 }}>{item.name}</span>
                      <span style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", marginLeft: 8 }}>
                        {item.key}
                      </span>
                    </div>
                    <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
                      <button type="button" className="btn btn-sm" onClick={() => copyText(item.id, item.key)}>
                        {copiedId === item.id ? <IconCheck size={12} /> : <IconCopy size={12} />}
                      </button>
                      <button type="button" className="btn btn-sm btn-danger" onClick={() => void handleDeleteExtraKey(item.id)}>
                        <IconTrash size={12} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* SECTION 4: Code Snippets & Live Request Logs */}
      <section className="dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <h2 className="section-title">代码调用与日志</h2>
        </div>

        <div className="grid-2">
          <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
              <div className="seg-pills" style={{ flexWrap: "wrap" }}>
                {(Object.keys(snippets) as SnippetTab[]).map((k) => (
                  <button key={k} type="button" className={`seg-btn ${snippetTab === k ? "active" : ""}`} onClick={() => setSnippetTab(k)}>
                    {snippets[k].label}
                  </button>
                ))}
              </div>
              <button type="button" className="btn btn-sm btn-primary" onClick={() => copyText("snip", snippets[snippetTab].code)}>
                {copiedId === "snip" ? <IconCheck size={13} /> : <IconCopy size={13} />}
                {copiedId === "snip" ? "已复制" : "复制"}
              </button>
            </div>
            <pre className="code-block">{snippets[snippetTab].code}</pre>
          </div>

          <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 600, fontSize: 14, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconTerminal size={15} /> 最近请求
              </span>
              {plugins?.tailscale?.connected && (
                <button type="button" className="btn btn-sm" onClick={() => copyText("ts", plugins.tailscale.openai_url || "")}>
                  <IconNetwork size={12} /> Tailscale
                </button>
              )}
            </div>

            <div className="scroll-area" style={{ maxHeight: 200, display: "flex", flexDirection: "column", gap: 6 }}>
              {logs.length === 0 ? (
                <div style={{ fontSize: 12.5, color: "var(--ink-muted)", padding: "20px 0", textAlign: "center" }}>
                  暂无请求记录
                </div>
              ) : (
                logs.map((entry) => (
                  <div
                    key={entry.id}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      padding: "8px 10px",
                      borderRadius: 9,
                      background: "var(--surface-subtle)",
                      fontSize: 11.5,
                      fontFamily: "var(--font-mono)",
                    }}
                  >
                    <span>
                      <strong style={{ color: entry.status < 400 ? "var(--ok)" : "var(--danger)" }}>{entry.status}</strong>{" "}
                      {entry.source && <span style={{ color: "var(--accent)" }}>[{entry.source}]</span>}{" "}
                      {entry.path}
                    </span>
                    <span style={{ color: "var(--ink-muted)" }}>
                      {entry.tps ? `${entry.tps} t/s · ` : ""}
                      {entry.latency_ms}ms
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
