import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, getApiBase } from "../lib/api";
import type { FinetuneStatus, RuntimeStatus } from "../types";
import { CosmicLogo, IconDownload, IconPlay, IconRefresh, IconStop } from "../components/Icons";

interface Props {
  runtime: RuntimeStatus | null;
  onEject: () => Promise<void>;
}

const CAPABILITIES = [
  { icon: "📂", title: "零代码数据集管理", desc: "支持 SFT / DPO / GRPO 数据集配置、样本预览与自动切分验证。", badge: "Dataset" },
  { icon: "🧬", title: "LoRA / QLoRA / 全参微调", desc: "兼容 Qwen3 / DeepSeek / Llama 等百款大模型，消费级显存稳跑低显存微调。", badge: "Training" },
  { icon: "📊", title: "实时 Loss 曲线与断点续训", desc: "内置训练可视化看板，随时保存检查点并评估训练效果。", badge: "Monitor" },
  { icon: "🚀", title: "一键导出送入本地推理", desc: "微调完毕自动合并 LoRA 权重并导出模型目录，直接在 CosmicVLLM 测速对话。", badge: "Export" },
];

export const FinetuneView: React.FC<Props> = ({ runtime, onEject }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [status, setStatus] = useState<FinetuneStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [iframeTick, setIframeTick] = useState(0);

  const fetchStatus = useCallback(() => {
    api
      .finetuneStatus()
      .then((res) => setStatus(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    const fast = status?.installing || status?.status === "starting";
    const t = window.setInterval(fetchStatus, fast ? 1600 : 5000);
    return () => window.clearInterval(t);
  }, [status?.installing, status?.status, fetchStatus]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".ft-card", {
          y: 12,
          opacity: 0,
          duration: 0.34,
          stagger: 0.05,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef },
  );

  const handleInstall = async () => {
    setBusy(true);
    setErr("");
    try {
      const res = await api.finetuneInstall();
      setStatus(res.status);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStart = async () => {
    setBusy(true);
    setErr("");
    try {
      const st = await api.finetuneStart(7860);
      setStatus(st);
      setIframeTick((x) => x + 1);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErr("");
    try {
      const st = await api.finetuneStop();
      setStatus(st);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const webuiUrl = `${getApiBase()}/finetune-ui/`;
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);
  const logs = (status?.installing ? status.install_logs : status?.runtime_logs) || status?.install_logs || [];

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Top Toolbar */}
      <div className="glass-card hud-card" style={{ padding: "14px 18px", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div
            style={{
              width: 38,
              height: 38,
              borderRadius: 12,
              background: "var(--surface-orb)",
              border: "1px solid var(--glass-outline-strong)",
              display: "grid",
              placeItems: "center",
              color: "var(--ink)",
            }}
          >
            <CosmicLogo size={18} />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span style={{ fontWeight: 850, fontSize: 17 }}>LLaMA-Factory 模型微调工作台</span>
              <span
                className={`tag ${
                  status?.running ? "ok" : status?.installing || status?.status === "starting" ? "cyan" : status?.installed ? "indigo" : ""
                }`}
              >
                {status?.running
                  ? "● WebUI 运行中"
                  : status?.installing
                    ? `安装中 ${status.install_progress}%`
                    : status?.status === "starting"
                      ? "正在启动 WebUI..."
                      : status?.installed
                        ? "已安装就绪"
                        : "待初始化环境"}
              </span>
            </div>
            <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
              原生内嵌完整 LLaMA-Factory 图形微调界面（功能 100% 一致）· 自动适配公网穿透远程微调
            </div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          {!status?.installed && (
            <button type="button" className="btn btn-primary" disabled={busy || status?.installing} onClick={handleInstall}>
              <IconDownload size={14} />
              {status?.installing ? `正在安装 ${status.install_progress}%...` : "一键安装 LLaMA-Factory"}
            </button>
          )}
          {status?.installed && !status.running && (
            <button type="button" className="btn btn-primary" disabled={busy || status.status === "starting"} onClick={handleStart}>
              <IconPlay size={14} />
              {status.status === "starting" ? "正在启动微调界面..." : "启动微调 WebUI"}
            </button>
          )}
          {status?.running && (
            <>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <IconStop size={14} />
                停止微调释放显存
              </button>
              <a href={webuiUrl} target="_blank" rel="noopener noreferrer" className="btn">
                新标签页全屏打开 ↗
              </a>
            </>
          )}
          <button type="button" className="btn" onClick={fetchStatus} title="刷新状态">
            <IconRefresh size={14} />
          </button>
        </div>
      </div>

      {/* VRAM Warning if Inference Model Currently Occupies GPU */}
      {isModelLoaded && runtime?.model && (
        <div
          className="glass-card"
          style={{
            padding: "11px 15px",
            borderColor: "rgba(217,119,6,0.35)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <span style={{ fontSize: 12.5, color: "var(--warn)", fontWeight: 600 }}>
            ⚠️ 当前推理模型「{runtime.model.name}」正在占用显存，开始训练微调前建议先卸载以腾出完整 VRAM。
          </span>
          <button type="button" className="btn btn-danger btn-sm" onClick={() => void onEject()}>
            <IconStop size={12} />
            卸载推理模型释放显存
          </button>
        </div>
      )}

      {(err || status?.error) && (
        <div className="tag danger" style={{ alignSelf: "flex-start" }}>
          ⚠️ {err || status?.error}
        </div>
      )}

      {/* Embedded Live LLaMA-Factory Gradio WebUI (Both Local & Tunneled!) */}
      {status?.running ? (
        <div
          className="glass-card"
          style={{
            padding: 0,
            overflow: "hidden",
            flex: 1,
            minHeight: "min(76dvh, 780px)",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <iframe
            key={iframeTick}
            src={webuiUrl}
            title="LLaMA-Factory WebUI"
            style={{ width: "100%", height: "100%", minHeight: "min(76dvh, 780px)", border: "none", background: "#0b1120" }}
          />
        </div>
      ) : (
        <>
          {logs.length > 0 && (
            <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 13, fontWeight: 800 }}>📜 安装与运行实时日志</span>
                {status?.installing && <span className="tag cyan">{status.install_progress}%</span>}
              </div>
              <pre className="code-block scroll-area" style={{ maxHeight: 220, fontSize: 11.5 }}>
                {logs.join("\n")}
              </pre>
            </section>
          )}

          <div className="grid-4">
            {CAPABILITIES.map((m) => (
              <article key={m.title} className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 26 }}>{m.icon}</span>
                  <span className="tag cyan">{m.badge}</span>
                </div>
                <div style={{ fontWeight: 800, fontSize: 15, color: "var(--ink)" }}>{m.title}</div>
                <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.6 }}>{m.desc}</p>
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
