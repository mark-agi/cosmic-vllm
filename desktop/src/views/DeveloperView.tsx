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
  CosmicLogo,
  IconBolt,
  IconBot,
  IconCheck,
  IconCloud,
  IconCopy,
  IconGlobe,
  IconNetwork,
  IconPlus,
  IconRefresh,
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
  onEject?: () => Promise<void>;
  onRefreshAll: () => void;
}

type SnippetTab = "curl" | "python" | "claude" | "codex";

export const DeveloperView: React.FC<Props> = ({
  runtime,
  plugins,
  tunnel,
  account,
  models,
  onOpenLoadModal,
  onEject,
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
  // CosmicAPI Login + Cloud Binding state
  const [site, setSite] = useState<"global" | "cn">(() =>
    account?.account?.site === "global" ? "global" : "cn",
  );
  const [username, setUsername] = useState<string>("");
  const [userToken, setUserToken] = useState<string>("");
  const [accountBusy, setAccountBusy] = useState<boolean>(false);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".dev-stagger", {
          y: 14,
          opacity: 0,
          duration: 0.4,
          stagger: 0.06,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
        gsap.to(".tunnel-pulse-dot", {
          x: 150,
          duration: 2.2,
          repeat: -1,
          ease: "power1.inOut",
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

  const handleCreateExtraKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setKeyBusy(true);
    try {
      const res = await api.createGatewayKey(newKeyName.trim());
      setExtraKeys(res.keys || []);
      setNewKeyName("");
      notify(`已生成新密钥「${res.key.name}」，可单独分发给客户端或团队成员`);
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
      notify("已删除该子密钥");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), "err");
    }
  };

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

  const handleSavePin = async (override?: string) => {
    setPinBusy(true);
    try {
      const res = await api.setDashboardPin(override ?? dashboardPin.trim());
      setDashboardPin(res.pin);
      notify(`远程控制台数字密码已更新为 ${res.pin}（旧远程会话已自动失效）`);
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
        notify("已关闭内置内网穿透");
      } else {
        const res = await api.tunnelStart();
        if (res.connected) {
          notify("内置免登录穿透已打通！Dashboard 与 API 已生成公网 HTTPS 地址");
        } else {
          notify(res.error || "穿透连接中，请稍候...", res.error ? "err" : "ok");
        }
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
      notify("已生成新的独立 API Key");
      onRefreshAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    }
  };

  const handleSaveKey = async () => {
    await api.patchConfig({ api_key: apiKey.trim() });
    notify("已保存 API 网关密钥");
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

  const handleOAuthLogin = async () => {
    setAccountBusy(true);
    try {
      const res = await api.accountOAuthStart(site);
      window.open(res.auth_url, "_blank", "noopener,noreferrer");
      notify("已打开 CosmicAPI 官方授权页面，完成登录后将自动绑定本机算力！");
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), "err");
    } finally {
      setAccountBusy(false);
    }
  };

  const handleTokenLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAccountBusy(true);
    try {
      const res = await api.accountLoginToken({ site, username, api_token: userToken });
      notify(`已登录 CosmicAPI（${res.account?.username}），并自动打通穿透与绑定个人算力 Channel！`);
      setUserToken("");
      onRefreshAll();
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), "err");
    } finally {
      setAccountBusy(false);
    }
  };

  const handleSyncCloudChannel = async () => {
    setAccountBusy(true);
    try {
      await api.accountBindChannel();
      notify("已将最新穿透 URL、API Key 与模型列表同步至你的 CosmicAPI 个人模型分区！");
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
      notify("已退出 CosmicAPI 账号并解除云端算力绑定");
      onRefreshAll();
    } finally {
      setAccountBusy(false);
    }
  };

  const activeApiUrl = tunnel?.connected && tunnel.api_url ? tunnel.api_url : tunnel?.lan_api_url || "http://127.0.0.1:1234/v1";
  const activeBaseUrl = activeApiUrl.replace(/\/v1$/, "");
  const modelId = runtime?.served_model_id || runtime?.model?.name || models[0]?.name || "cosmicvllm-model";
  const keyText = apiKey.trim() || "sk-cvllm-local";

  const snippets: Record<SnippetTab, { label: string; code: string }> = {
    curl: {
      label: "cURL (OpenAI)",
      code: `curl ${activeApiUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyText}" \\
  -d '{
    "model": "${modelId}",
    "messages": [{"role": "user", "content": "你好，CosmicVLLM！"}],
    "stream": true
  }'`,
    },
    python: {
      label: "Python SDK",
      code: `from openai import OpenAI

client = OpenAI(base_url="${activeApiUrl}", api_key="${keyText}")
resp = client.chat.completions.create(
    model="${modelId}",
    messages=[{"role": "user", "content": "用三句话总结本地算力穿透的优势"}],
)
print(resp.choices[0].message.content)`,
    },
    claude: {
      label: "Claude Code",
      code: `export ANTHROPIC_BASE_URL="${activeBaseUrl}"
export ANTHROPIC_AUTH_TOKEN="${keyText}"
export ANTHROPIC_MODEL="${modelId}"
claude`,
    },
    codex: {
      label: "Codex / OpenCode",
      code: `OPENAI_BASE_URL=${activeApiUrl}
OPENAI_API_KEY=${keyText}
MODEL=${modelId}`,
    },
  };

  const boundChannel = account?.channels?.[0] || account?.account?.channel;

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header dev-stagger">
        <div>
          <p className="page-eyebrow">GATEWAY · ZERO-LOGIN TUNNEL · CLOUD COMPUTE BINDING</p>
          <h1 className="page-title">API 网关、免登录穿透与 Cosmic 生态直连</h1>
          <p className="page-sub">
            内置一键穿透整台电脑的 Dashboard 与 API，一键导入本机 Cosmic Bot，登录 CosmicAPI 账号即可将本机算力自动绑定至你的专属云端模型分区。
          </p>
        </div>
        <button type="button" className="btn" onClick={onRefreshAll}>
          <IconRefresh size={14} /> 刷新状态
        </button>
      </div>

      {toast && (
        <div
          className="glass-card"
          style={{
            padding: "11px 16px",
            borderColor: toast.kind === "ok" ? "rgba(5,150,105,0.4)" : "rgba(220,38,38,0.4)",
            background: toast.kind === "ok" ? "var(--ok-soft)" : "var(--danger-soft)",
            color: toast.kind === "ok" ? "var(--ok)" : "var(--danger)",
            fontWeight: 700,
            fontSize: 13,
          }}
        >
          {toast.kind === "ok" ? "✅ " : "⚠️ "}
          {toast.text}
        </div>
      )}

      {/* NEW v2.5.0 Live Compute, Quick Model Switcher & Concurrency Command Center */}
      <div className="glass-card hud-card dev-stagger" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0, flex: "1 1 320px" }}>
            <ModelAvatar
              avatarUrl={runtime?.model?.avatar_url}
              vendor={runtime?.model?.vendor}
              name={runtime?.model?.name || "CosmicVLLM"}
              size={46}
            />
            <div style={{ minWidth: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span style={{ fontWeight: 800, fontSize: 15, color: "var(--ink)" }}>
                  {runtime?.status === "ready" && runtime.model
                    ? runtime.model.name
                    : runtime?.status === "loading"
                      ? `正在加载 ${runtime.model?.name || "模型"} (${runtime.load_progress_pct ?? 10}%)`
                      : "当前未挂载推理模型"}
                </span>
                <span className={`tag ${runtime?.status === "ready" ? "ok" : runtime?.status === "loading" ? "cyan" : "warn"}`}>
                  {runtime?.status === "ready"
                    ? `● 运行中 · ${runtime.engine_label || formatEngineLabel(runtime.engine_id)}`
                    : runtime?.status === "loading"
                      ? "加载中"
                      : "空闲待命"}
                </span>
                {runtime?.context_length && (
                  <span className="tag">{Math.round(runtime.context_length / 1024)}K 上下文</span>
                )}
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 4 }}>
                {runtime?.status === "loading"
                  ? runtime.load_stage || "正在将权重写入显存与内存…"
                  : runtime?.plan_summary || "在网关页即可直接切换/加载模型，实时监控每一笔远程与本地并发调用"}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {onOpenLoadModal && (
              <button type="button" className="btn btn-primary" onClick={onOpenLoadModal}>
                <IconBolt size={14} />
                {runtime?.status === "ready" ? "查看 / 切换模型" : runtime?.status === "loading" ? "查看加载进度" : "加载模型"}
              </button>
            )}
            {runtime?.status === "ready" && onEject && (
              <button type="button" className="btn btn-danger" onClick={() => void onEject()}>
                <IconStop size={13} /> 卸载释放显存
              </button>
            )}
          </div>
        </div>

        {runtime?.status === "loading" && (
          <div className="progress-track" style={{ height: 7 }}>
            <div
              className="progress-fill"
              style={{
                width: `${Math.max(8, Math.min(100, runtime.load_progress_pct ?? 10))}%`,
                background: "linear-gradient(90deg, #0ea5e9, #6366f1)",
                transition: "width 0.35s ease",
              }}
            />
          </div>
        )}

        {/* 4 Live Concurrency & Hardware Telemetry Tiles */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 10 }}>
          <div className="glass-card-subtle" style={{ padding: "10px 12px" }}>
            <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>实时并发任务</div>
            <div style={{ fontSize: 20, fontWeight: 900, fontFamily: "var(--font-mono)", color: (live?.stats.active_count || 0) > 0 ? "var(--ok)" : "var(--ink)", marginTop: 2 }}>
              {live?.stats.active_count ?? 0}
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", marginLeft: 5 }}>进行中</span>
            </div>
          </div>
          <div className="glass-card-subtle" style={{ padding: "10px 12px" }}>
            <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>近期平均速度</div>
            <div style={{ fontSize: 20, fontWeight: 900, fontFamily: "var(--font-mono)", color: "var(--cyan-500)", marginTop: 2 }}>
              {live?.stats.avg_tps ? `${live.stats.avg_tps}` : "--"}
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", marginLeft: 4 }}>tok/s</span>
            </div>
          </div>
          <div className="glass-card-subtle" style={{ padding: "10px 12px" }}>
            <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>GPU 显存与负载</div>
            <div style={{ fontSize: 15, fontWeight: 800, fontFamily: "var(--font-mono)", color: "var(--ink)", marginTop: 5 }}>
              {live?.hardware?.gpus?.[0]
                ? `${(live.hardware.gpus[0].vram_used_mib / 1024).toFixed(1)}/${(live.hardware.gpus[0].vram_total_mib / 1024).toFixed(0)}G · ${live.hardware.gpus[0].utilization_pct}%`
                : "--"}
            </div>
          </div>
          <div className="glass-card-subtle" style={{ padding: "10px 12px" }}>
            <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>累计请求 / 异常</div>
            <div style={{ fontSize: 18, fontWeight: 800, fontFamily: "var(--font-mono)", color: "var(--ink)", marginTop: 3 }}>
              {live?.stats.total_requests ?? logs.length}
              <span style={{ fontSize: 12, color: (live?.stats.error_count || 0) > 0 ? "var(--danger)" : "var(--ok)", marginLeft: 6 }}>
                ({live?.stats.error_count ?? 0} 异常)
              </span>
            </div>
          </div>
        </div>

        {/* Live In-Flight Active Tasks Monitor */}
        {(live?.active_tasks?.length || 0) > 0 && (
          <div
            style={{
              padding: "10px 12px",
              borderRadius: 12,
              background: "rgba(14,165,233,0.08)",
              border: "1px solid rgba(14,165,233,0.26)",
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div style={{ fontSize: 12, fontWeight: 800, color: "var(--cyan-500)" }}>
              ⚡ 正在执行的并发任务 ({live!.active_tasks.length})
            </div>
            {live!.active_tasks.map((task) => (
              <div
                key={task.id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 8,
                  padding: "7px 10px",
                  borderRadius: 9,
                  background: "var(--glass-input)",
                  fontSize: 12,
                  fontFamily: "var(--font-mono)",
                }}
              >
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span className="status-dot loading" />
                  <strong>{task.source}</strong>
                  <span style={{ color: "var(--ink-muted)" }}>{task.model}</span>
                  <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>
                    {task.status === "prefill" ? "首字预填充中" : "高速生成中"}
                  </span>
                </span>
                <span style={{ color: "var(--ink-secondary)" }}>
                  {task.tokens} tok · {task.tps > 0 ? `${task.tps} tok/s · ` : ""}
                  {task.ttft_ms ? `首字 ${task.ttft_ms}ms · ` : ""}
                  已耗时 {(task.elapsed_ms / 1000).toFixed(1)}s
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Futuristic Interactive Architecture Pipeline Visual */}
      <div className="glass-card hud-card dev-stagger" style={{ padding: "16px 22px" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 20 }}>🛰️</span>
            <div>
              <div style={{ fontWeight: 800, fontSize: 14 }}>全链路零配置算力穿透拓扑</div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                无需公网 IP · 无需安装第三方穿透软件 · 手机 / Mac / Cosmic Bot 随地直连本机显卡
              </div>
            </div>
          </div>
          <span className={`tag ${tunnel?.connected ? "ok" : "cyan"}`}>
            {tunnel?.connected ? `🟢 隧道在线 · 已转发 ${tunnel.requests_proxied} 次请求` : "⚪ 隧道待开启"}
          </span>
        </div>

        <svg viewBox="0 0 920 88" width="100%" height="84" style={{ marginTop: 10, display: "block" }} aria-hidden="true">
          <defs>
            <linearGradient id="pipeGrad" gradientUnits="userSpaceOnUse" x1="175" y1="44" x2="725" y2="44">
              <stop offset="0%" stopColor="#0ea5e9" />
              <stop offset="50%" stopColor="#6366f1" />
              <stop offset="100%" stopColor="#10b981" />
            </linearGradient>
          </defs>
          <line x1="175" y1="44" x2="355" y2="44" stroke="url(#pipeGrad)" strokeWidth="2.5" strokeDasharray="6 6" />
          <line x1="545" y1="44" x2="725" y2="44" stroke="url(#pipeGrad)" strokeWidth="2.5" strokeDasharray="6 6" />
          <circle className="tunnel-pulse-dot" cx="185" cy="44" r="5" fill="#0ea5e9" />
          <circle className="tunnel-pulse-dot" cx="555" cy="44" r="5" fill="#10b981" />

          <g transform="translate(8,14)">
            <rect width="170" height="60" rx="14" fill="var(--surface-svg-card)" stroke="#bae6fd" strokeWidth="1.5" />
            <text x="18" y="28" fill="var(--ink)" fontSize="13" fontWeight="800">💻 本机 GPU 算力</text>
            <text x="18" y="47" fill="var(--ink-muted)" fontSize="11" fontFamily="monospace">127.0.0.1:1234</text>
          </g>
          <g transform="translate(355,14)">
            <rect width="190" height="60" rx="14" fill="var(--surface-svg-card)" stroke={tunnel?.connected ? "#34d399" : "#bae6fd"} strokeWidth="1.8" />
            <text x="18" y="28" fill="var(--cyan-600)" fontSize="13" fontWeight="800">🌐 内置免登录穿透</text>
            <text x="18" y="47" fill="var(--ink-muted)" fontSize="11">Dashboard + API 全穿透</text>
          </g>
          <g transform="translate(725,14)">
            <rect width="187" height="60" rx="14" fill="var(--surface-svg-card)" stroke="#c7d2fe" strokeWidth="1.5" />
            <text x="18" y="28" fill="var(--indigo-500)" fontSize="13" fontWeight="800">📱 多端自由直连</text>
            <text x="18" y="47" fill="var(--ink-muted)" fontSize="11">Cosmic Bot · 手机 · Mac</text>
          </g>
        </svg>
      </div>

      {/* Top 2 Flagship Feature Cards: Built-In Zero-Login Tunnel + One-Click Cosmic Bot Import */}
      <div className="grid-2 dev-stagger">
        {/* Built-In Zero-Login Reverse Tunnel */}
        <div className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
              <IconGlobe size={18} />
              <span style={{ fontWeight: 800, fontSize: 15 }}>内置免登录内网穿透</span>
            </div>
            <button
              type="button"
              className={`btn ${tunnel?.connected ? "btn-danger" : "btn-primary"}`}
              onClick={handleToggleTunnel}
              disabled={tunnelBusy}
            >
              {tunnelBusy ? "处理中..." : tunnel?.connected ? "⏹ 关闭穿透" : "🚀 一键开启免登录穿透"}
            </button>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {[
              {
                id: "dash-pub",
                label: "🌐 公网完整控制台（手机/Mac 浏览器直接打开控制本机）",
                val: tunnel?.connected ? tunnel.dashboard_url : "开启穿透后自动生成专属 HTTPS 控制台地址",
                ready: Boolean(tunnel?.connected && tunnel.dashboard_url),
                openable: true,
              },
              {
                id: "api-pub",
                label: "⚡ 公网穿透 API Base URL（OpenAI / Anthropic 双协议）",
                val: tunnel?.connected ? tunnel.api_url : "开启穿透后自动生成专属 HTTPS API 地址",
                ready: Boolean(tunnel?.connected && tunnel.api_url),
                openable: false,
              },
              {
                id: "lan-url",
                label: "🏠 局域网免登录直连（同 Wi-Fi / 公司内网设备直接打开）",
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
                  borderRadius: 12,
                  background: "var(--glass-input)",
                  border: `1px solid ${row.ready ? "rgba(14,165,233,0.22)" : "var(--line)"}`,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>{row.label}</div>
                  <div
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 12,
                      fontWeight: 700,
                      color: row.ready ? "var(--cyan-600)" : "var(--ink-muted)",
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

          <div style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 2 }}>
            <input
              type="text"
              className="input input-num"
              placeholder="独立 API Key（开启穿透时自动生成）"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
            <button type="button" className="btn btn-sm" onClick={handleSaveKey}>保存</button>
            <button type="button" className="btn btn-sm" onClick={handleRegenKey}>重置 Key</button>
            <button type="button" className="btn btn-sm" onClick={() => copyText("apikey", apiKey)}>
              {copiedId === "apikey" ? <IconCheck size={13} /> : <IconCopy size={13} />}
            </button>
          </div>

          {/* 4-6 Digit Remote Dashboard PIN Control */}
          <div
            style={{
              padding: "10px 12px",
              borderRadius: 12,
              background: "var(--surface-pin-banner)",
              border: "1px solid var(--glass-outline-strong)",
              display: "flex",
              flexDirection: "column",
              gap: 7,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--cyan-600)" }}>
                🔐 远程控制台数字密码（4–6 位 PIN · 手机/Mac 打开穿透链接秒登）
              </span>
              <span className="tag ok" style={{ height: 20, fontSize: 10.5 }}>
                已强绑 {account?.account?.username || "Cosmic"}
              </span>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input
                type="text"
                inputMode="numeric"
                maxLength={6}
                className="input input-num"
                style={{ maxWidth: 140, letterSpacing: "0.22em", textAlign: "center" }}
                placeholder="4-6位数字"
                value={dashboardPin}
                onChange={(e) => setDashboardPin(e.target.value.replace(/[^0-9]/g, "").slice(0, 6))}
              />
              <button type="button" className="btn btn-sm btn-primary" disabled={pinBusy} onClick={() => handleSavePin()}>
                保存密码
              </button>
              <button type="button" className="btn btn-sm" disabled={pinBusy} onClick={() => handleSavePin("random")}>
                随机生成
              </button>
              <button type="button" className="btn btn-sm" onClick={() => copyText("dash-pin", dashboardPin)}>
                {copiedId === "dash-pin" ? <IconCheck size={13} /> : <IconCopy size={13} />}
              </button>
            </div>
          </div>
        </div>

        {/* One-Click Import to Local Cosmic Bot */}
        <div className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 14 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, marginBottom: 8 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
                <IconBot size={19} />
                <span style={{ fontWeight: 800, fontSize: 15 }}>一键导入本机 Cosmic Bot</span>
              </div>
              <span className="tag indigo">本地原生集成</span>
            </div>
            <p style={{ margin: "0 0 12px", fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.65 }}>
              自动将本机 CosmicVLLM 的网关地址、API Key 与已下载模型清单写入本机 Cosmic Bot 配置目录（<code style={{ fontFamily: "var(--font-mono)" }}>~/.cosmic-bots/providers/cosmicvllm.json</code>），点一下即可在 Cosmic Bot 里直接调用你的本地大模型！
            </p>

            <div className="seg-pills" style={{ marginBottom: 12 }}>
              <button
                type="button"
                className={`seg-btn ${!botUseTunnel ? "active" : ""}`}
                onClick={() => setBotUseTunnel(false)}
              >
                写入本地直连 (127.0.0.1)
              </button>
              <button
                type="button"
                className={`seg-btn ${botUseTunnel ? "active" : ""}`}
                onClick={() => setBotUseTunnel(true)}
              >
                写入公网穿透 URL（跨设备通用）
              </button>
            </div>

            <div style={{ padding: "10px 12px", borderRadius: 12, background: "var(--glass-input)", border: "1px solid var(--line)", fontSize: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                <span style={{ color: "var(--ink-muted)" }}>将导入模型数量</span>
                <strong>{Math.max(models.length, runtime?.served_model_id ? 1 : 0)} 个模型</strong>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span style={{ color: "var(--ink-muted)" }}>当前活跃模型</span>
                <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700, color: "var(--cyan-600)" }}>
                  {runtime?.served_model_id || models[0]?.name || "待加载"}
                </span>
              </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-primary btn-lg"
              style={{ flex: 1 }}
              onClick={handleImportCosmicBot}
              disabled={botBusy}
            >
              <IconBot size={16} />
              {botBusy ? "正在写入本机 Cosmic Bot..." : "一键导入本机 Cosmic Bot"}
            </button>
            <a
              href="https://cosmicagi.cn/software#download-center"
              target="_blank"
              rel="noreferrer noopener"
              className="btn btn-lg"
              style={{ textDecoration: "none" }}
            >
              下载 Cosmic Bot ↗
            </a>
          </div>
        </div>
      </div>

      {/* Flagship Cloud Compute Binding: Login CosmicAPI Account -> Bind Private Model Channel */}
      <div className="glass-card hud-card dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 12,
                display: "grid",
                placeItems: "center",
                background: "var(--surface-orb)",
                border: "1px solid var(--glass-outline-strong)",
              }}
            >
              <CosmicLogo size={16} />
            </div>
            <div>
              <div style={{ fontWeight: 800, fontSize: 15.5, display: "flex", alignItems: "center", gap: 8 }}>
                登录 CosmicAPI 账号 · 自动绑定云端个人算力分区 (Channel)
                <span className={`tag ${account?.logged_in ? "ok" : "cyan"}`}>
                  {account?.logged_in ? "☁️ 已绑定云端账号" : "跨设备自动直连"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                登录后自动把本机穿透 URL、API Key 与模型列表绑定到你的 CosmicAPI 私人 Channel；手机、Mac 或远程 Cosmic Bot 登录同一账号即可直接调用本机算力，全程全自动！
              </div>
            </div>
          </div>

          {account?.logged_in && (
            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" className="btn btn-primary btn-sm" onClick={handleSyncCloudChannel} disabled={accountBusy}>
                <IconCloud size={14} /> 同步最新模型与密钥
              </button>
              <button type="button" className="btn btn-danger btn-sm" onClick={handleLogoutAccount} disabled={accountBusy}>
                解绑并退出
              </button>
            </div>
          )}
        </div>

        {account?.logged_in ? (
          <div className="grid-2">
            <div style={{ padding: "14px 16px", borderRadius: 15, background: "var(--surface-elevated)", border: "1px solid rgba(5,150,105,0.28)" }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
                <span style={{ fontWeight: 800, fontSize: 13.5 }}>
                  ☁️ {boundChannel?.channel_name || `${account.account.username} · 私人算力 Channel`}
                </span>
                <span className={`tag ${boundChannel?.online ? "ok" : "warn"}`}>
                  {boundChannel?.online ? "云端路由在线" : "等待开启穿透"}
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
                <div>
                  <span style={{ color: "var(--ink-muted)" }}>绑定账号：</span>
                  <strong>{account.account.username}</strong> ({account.account.site === "cn" ? "中国广州站" : "东京国际站"})
                </div>
                <div>
                  <span style={{ color: "var(--ink-muted)" }}>Channel 穿透 URL：</span>
                  <code style={{ fontFamily: "var(--font-mono)", color: "var(--cyan-600)", fontWeight: 700 }}>
                    {boundChannel?.base_url || activeApiUrl}
                  </code>
                </div>
                <div>
                  <span style={{ color: "var(--ink-muted)" }}>Channel API Key：</span>
                  <code style={{ fontFamily: "var(--font-mono)" }}>{boundChannel?.api_key || keyText}</code>
                </div>
              </div>
            </div>

            <div style={{ padding: "14px 16px", borderRadius: 15, background: "var(--surface-elevated)", border: "1px solid var(--line)" }}>
              <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>
                已同步至个人模型分区的模型列表 ({(boundChannel?.models || []).length})
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {(boundChannel?.models?.length ? boundChannel.models : models.map((m) => m.name)).slice(0, 12).map((m) => (
                  <span key={m} className="tag cyan">{m}</span>
                ))}
                {!boundChannel?.models?.length && models.length === 0 && (
                  <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>下载或加载本地模型后将自动同步至云端分区</span>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="grid-2" style={{ alignItems: "center" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="seg-pills" style={{ alignSelf: "flex-start" }}>
                <button type="button" className={`seg-btn ${site === "global" ? "active" : ""}`} onClick={() => setSite("global")}>
                  🌐 东京国际站 (cosmicapi.cn)
                </button>
                <button type="button" className={`seg-btn ${site === "cn" ? "active" : ""}`} onClick={() => setSite("cn")}>
                  🇨🇳 中国广州站 (牛来API)
                </button>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                onClick={handleOAuthLogin}
                disabled={accountBusy}
                style={{ alignSelf: "flex-start" }}
              >
                <IconCloud size={16} /> 一键打开 CosmicAPI 授权登录并自动绑定算力
              </button>
            </div>

            <form
              onSubmit={handleTokenLogin}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 8,
                padding: "13px 15px",
                borderRadius: 15,
                background: "var(--glass-input)",
                border: "1px solid var(--line)",
              }}
            >
              <div style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>或输入账号 / API Token 快速绑定</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr auto", gap: 8 }}>
                <input
                  type="text"
                  className="input"
                  placeholder="CosmicAPI 用户名 / 邮箱"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                />
                <input
                  type="password"
                  className="input"
                  placeholder="sk-... (可选验证 Token)"
                  value={userToken}
                  onChange={(e) => setUserToken(e.target.value)}
                />
                <button type="submit" className="btn btn-primary" disabled={accountBusy || (!username.trim() && !userToken.trim())}>
                  登录绑定
                </button>
              </div>
            </form>
          </div>
        )}
      </div>

      {/* Multi-API-Key Manager */}
      <div className="glass-card dev-stagger" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <div style={{ fontWeight: 800, fontSize: 14.5 }}>🔑 多密钥权限管理（支持为不同设备/团队分配独立 API Key）</div>
            <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
              所有子密钥均可用于本地、局域网与公网穿透 `/v1` 接口，随时一键新增或吊销。
            </div>
          </div>
          <form onSubmit={handleCreateExtraKey} style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <input
              type="text"
              className="input"
              style={{ width: 200, height: 34 }}
              placeholder="备注名，如 Cosmic Bot / 手机"
              value={newKeyName}
              onChange={(e) => setNewKeyName(e.target.value)}
            />
            <button type="submit" className="btn btn-primary btn-sm" disabled={keyBusy}>
              <IconPlus size={13} /> 新增密钥
            </button>
          </form>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(290px, 1fr))", gap: 8 }}>
          <div className="glass-card-subtle" style={{ padding: "9px 12px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 12, fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
                主密钥 <span className="tag ok" style={{ height: 18, fontSize: 10 }}>默认</span>
              </div>
              <div style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", overflow: "hidden", textOverflow: "ellipsis" }}>
                {apiKey || "未设置"}
              </div>
            </div>
            <button type="button" className="btn btn-sm" onClick={() => copyText("k-primary", apiKey)}>
              {copiedId === "k-primary" ? <IconCheck size={12} /> : <IconCopy size={12} />}
            </button>
          </div>

          {extraKeys.map((item) => (
            <div key={item.id} className="glass-card-subtle" style={{ padding: "9px 12px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <div style={{ minWidth: 0 }}>
                <div style={{ fontSize: 12, fontWeight: 700 }}>{item.name}</div>
                <div style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", overflow: "hidden", textOverflow: "ellipsis" }}>
                  {item.key}
                </div>
              </div>
              <div style={{ display: "flex", gap: 4 }}>
                <button type="button" className="btn btn-sm" onClick={() => copyText(item.id, item.key)}>
                  {copiedId === item.id ? <IconCheck size={12} /> : <IconCopy size={12} />}
                </button>
                <button type="button" className="btn btn-sm btn-danger" title="吊销删除" onClick={() => void handleDeleteExtraKey(item.id)}>
                  <IconTrash size={12} />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Bottom Row: Code Snippets + Gateway Logs & Optional Tailscale */}
      <div className="grid-2 dev-stagger">
        <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div className="seg-pills">
              {(Object.keys(snippets) as SnippetTab[]).map((k) => (
                <button key={k} type="button" className={`seg-btn ${snippetTab === k ? "active" : ""}`} onClick={() => setSnippetTab(k)}>
                  {snippets[k].label}
                </button>
              ))}
            </div>
            <button type="button" className="btn btn-sm btn-primary" onClick={() => copyText("snip", snippets[snippetTab].code)}>
              {copiedId === "snip" ? <IconCheck size={13} /> : <IconCopy size={13} />}
              {copiedId === "snip" ? "已复制" : "复制代码"}
            </button>
          </div>
          <pre className="code-block">{snippets[snippetTab].code}</pre>
        </div>

        <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontWeight: 800, fontSize: 14, display: "flex", alignItems: "center", gap: 8 }}>
              <IconTerminal size={16} /> 实时网关调用记录与诊断
            </div>
            <span className={`tag ${runtime?.status === "ready" ? "ok" : "cyan"}`}>
              {runtime?.status === "ready" ? `就绪 · ${formatEngineLabel(runtime.engine_id)}` : "网关监听 :1234"}
            </span>
          </div>

          <div className="scroll-area" style={{ maxHeight: 210, display: "flex", flexDirection: "column", gap: 6 }}>
            {logs.length === 0 ? (
              <div style={{ fontSize: 12.5, color: "var(--ink-muted)", padding: "16px 0", textAlign: "center" }}>
                暂无 API 请求记录 · 开启对话或通过 Cosmic Bot / 穿透地址调用后实时展示速度与状态
              </div>
            ) : (
              logs.map((entry) => (
                <div
                  key={entry.id}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 3,
                    padding: "8px 10px",
                    borderRadius: 10,
                    background: "var(--glass-input)",
                    border: entry.status >= 400 ? "1px solid rgba(220,38,38,0.28)" : undefined,
                    fontSize: 11.5,
                    fontFamily: "var(--font-mono)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <span>
                      <strong style={{ color: entry.status < 400 ? "var(--ok)" : "var(--danger)" }}>{entry.status}</strong>{" "}
                      {entry.source && <span style={{ color: "var(--cyan-500)" }}>[{entry.source}]</span>}{" "}
                      {entry.path}
                    </span>
                    <span style={{ color: "var(--ink-muted)" }}>
                      {entry.tps ? `${entry.tps} t/s · ` : ""}
                      {entry.completion_tokens ? `${entry.completion_tokens} tok · ` : ""}
                      {entry.latency_ms}ms
                    </span>
                  </div>
                  {entry.error && (
                    <div style={{ color: "var(--danger)", fontSize: 11, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
                      错误原因：{entry.error}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>

          {plugins?.tailscale?.connected && (
            <div
              style={{
                marginTop: "auto",
                padding: "9px 12px",
                borderRadius: 12,
                background: "var(--ok-soft)",
                border: "1px solid rgba(5,150,105,0.22)",
                fontSize: 12,
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
              }}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--ok)", fontWeight: 700 }}>
                <IconNetwork size={14} /> Tailscale 可选内网：{plugins.tailscale.openai_url}
              </span>
              <button type="button" className="btn btn-sm" onClick={() => copyText("ts", plugins.tailscale.openai_url || "")}>
                复制
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
