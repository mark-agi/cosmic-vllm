import React, { useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel } from "../lib/api";
import type { HardwareSnapshot, LocalModel, RuntimeStatus } from "../types";
import { IconFolder, IconLock, IconModels, IconPlay, IconRefresh, IconSearch, IconStop, IconTrash, ModelAvatar } from "../components/Icons";

interface Props {
  models: LocalModel[];
  modelDirs: string[];
  hardware: HardwareSnapshot | null;
  runtime: RuntimeStatus | null;
  onRefresh: () => void;
  onLoadModelClick: (modelId: string) => void;
  onEject: () => void;
}

function fmtCtx(ctx?: number): string {
  if (!ctx || ctx <= 0) return "64K";
  return ctx >= 1024 ? `${Math.round(ctx / 1024)}K` : String(ctx);
}

export const ModelsView: React.FC<Props> = ({
  models,
  modelDirs,
  hardware,
  runtime,
  onRefresh,
  onLoadModelClick,
  onEject,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [query, setQuery] = useState("");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState("");

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.fromTo(
          ".model-card-anim",
          { y: 12, opacity: 0 },
          { y: 0, opacity: 1, duration: 0.28, stagger: 0.03, ease: "power2.out", overwrite: "auto", clearProps: "transform,opacity" },
        );
      });
    },
    { scope: rootRef, dependencies: [models.length] },
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        m.quant.toLowerCase().includes(q) ||
        m.params.toLowerCase().includes(q) ||
        m.format.toLowerCase().includes(q),
    );
  }, [models, query]);

  const handleDelete = async (m: LocalModel) => {
    if (!window.confirm(`确定删除本地模型「${m.name}」吗？此操作将直接删除磁盘文件且不可恢复。`)) return;
    setDeletingId(m.id);
    setError("");
    try {
      await api.deleteModel(m.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeletingId(null);
    }
  };

  const totalSizeGib = models.reduce((acc, m) => acc + (m.size_gib || 0), 0);

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">LOCAL MODEL VAULT</p>
          <h1 className="page-title">本地模型库</h1>
          <p className="page-sub">
            共 {models.length} 个本地模型 · 总计 {totalSizeGib.toFixed(1)} GiB
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          {hardware && (
            <span className="tag cyan" style={{ height: 32, padding: "0 12px" }}>
              显存 {hardware.total_vram_gib.toFixed(0)}G · 内存 {hardware.ram.total_gib.toFixed(0)}G · 联合池{" "}
              {hardware.unified_budget_gib.toFixed(0)}G
            </span>
          )}
          <button type="button" className="btn" onClick={onRefresh}>
            <IconRefresh size={15} />
            重新扫描
          </button>
        </div>
      </div>

      {/* Search & Scan Dirs Strip */}
      <div className="glass-card" style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ position: "relative", flex: "1 1 280px", minWidth: 220 }}>
            <span
              style={{
                position: "absolute",
                left: 12,
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--ink-muted)",
                display: "grid",
                placeItems: "center",
              }}
            >
              <IconSearch size={15} />
            </span>
            <input
              type="search"
              className="input"
              style={{ paddingLeft: 36 }}
              placeholder="按模型名称、参数规模、量化格式 (Q4 / Q8 / FP16) 筛选..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span style={{ fontSize: 12, color: "var(--ink-muted)", display: "inline-flex", alignItems: "center", gap: 5 }}>
              <IconFolder size={14} /> 扫描目录:
            </span>
            {modelDirs.map((dir) => (
              <span
                key={dir}
                className="tag"
                style={{ fontFamily: "var(--font-mono)", fontSize: 11, maxWidth: 320, overflow: "hidden", textOverflow: "ellipsis" }}
                title={dir}
              >
                {dir}
              </span>
            ))}
          </div>
        </div>
        {error && <div className="tag danger" style={{ alignSelf: "flex-start" }}>{error}</div>}
      </div>

      {/* Model Cards Grid */}
      {filtered.length === 0 ? (
        <div
          className="glass-card"
          style={{
            padding: "48px 24px",
            textAlign: "center",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 10,
          }}
        >
          <div
            style={{
              width: 48,
              height: 48,
              borderRadius: 12,
              background: "var(--surface-subtle)",
              border: "1px solid var(--line)",
              color: "var(--ink-muted)",
              display: "grid",
              placeItems: "center",
            }}
          >
            <IconModels size={22} />
          </div>
          <div style={{ fontSize: 16, fontWeight: 600, color: "var(--ink)" }}>
            {models.length === 0 ? "本地暂未检测到模型文件" : "没有匹配当前关键词的模型"}
          </div>
          <p style={{ margin: 0, fontSize: 13, color: "var(--ink-muted)", maxWidth: 460 }}>
            {models.length === 0
              ? "前往左侧「广场」即可从 ModelScope 魔搭、GitHub 或 HuggingFace 一键高速拉取模型到本地目录。"
              : "尝试清空搜索框或更换关键词重新检索。"}
          </p>
        </div>
      ) : (
        <div className="grid-3">
          {filtered.map((m) => {
            const isLoaded = runtime?.status === "ready" && runtime.model?.id === m.id;
            const isLoadingThis = runtime?.status === "loading" && runtime.model?.id === m.id;
            const fitClass =
              m.fit.fit === "full_vram" || m.fit.fit === "vram_full"
                ? "ok"
                : m.fit.fit === "hybrid_ok" || m.fit.fit === "unified_pool"
                  ? "cyan"
                  : m.fit.fit === "overflow" || m.fit.fit === "tight"
                    ? "warn"
                    : "";

            return (
              <article
                key={m.id}
                className={`glass-card interactive model-card-anim ${isLoaded ? "hud-card" : ""}`}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                  borderColor: isLoaded ? "var(--accent)" : undefined,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                  <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0, flex: 1 }}>
                    <ModelAvatar avatarUrl={m.avatar_url} vendor={m.vendor} name={m.name} size={54} />
                    <div style={{ minWidth: 0 }}>
                      <div
                        style={{
                          fontWeight: 800,
                          fontSize: 14.5,
                          color: "var(--ink)",
                          wordBreak: "break-word",
                          lineHeight: 1.35,
                        }}
                      >
                        {m.name}
                      </div>
                      <div
                        style={{
                          marginTop: 3,
                          fontSize: 11.5,
                          fontFamily: "var(--font-mono)",
                          color: "var(--ink-muted)",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={m.display_path || m.path}
                      >
                        {m.repo_id || m.folder || m.display_path || m.path}
                      </div>
                    </div>
                  </div>
                  <span className={`tag ${fitClass}`}>{m.fit.badge}</span>
                </div>

                {/* Objective Spec Strip — Zero noisy marketing tags */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
                    gap: 8,
                    padding: "10px 12px",
                    borderRadius: 13,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                  }}
                >
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>体积</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {m.size_gib.toFixed(1)}G
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>量化</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>{m.quant}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>最大上下文</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {fmtCtx(m.max_context)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>架构</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {m.is_moe ? "MoE" : "稠密"}
                    </div>
                  </div>
                </div>

                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span className="tag">{m.format.toUpperCase()}</span>
                  {m.params && <span className="tag">{m.params}</span>}
                  {m.block_count && (
                    <span className="tag indigo">
                      {m.block_count} 层{m.expert_count ? ` · ${m.expert_count} 专家` : ""}
                    </span>
                  )}
                  {m.shards > 1 && (
                    <span className={`tag ${m.complete_shards === false ? "warn" : ""}`}>
                      {m.shards} 分片{m.complete_shards === false ? " (不完整)" : ""}
                    </span>
                  )}
                  {isLoaded && runtime?.engine_id && (
                    <span className="tag ok">
                      <IconLock size={11} />
                      已锁定 · {formatEngineLabel(runtime.engine_id)}
                    </span>
                  )}
                </div>

                {isLoadingThis && (
                  <div
                    className="glass-card-subtle"
                    style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 6 }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontWeight: 700, color: "var(--cyan-500)" }}>
                      <span>{runtime?.load_stage || "正在写入显存与内存…"}</span>
                      <span style={{ fontFamily: "var(--font-mono)" }}>{runtime?.load_progress_pct ?? 10}%</span>
                    </div>
                    <div className="progress-track">
                      <div
                        className="progress-fill"
                        style={{
                          width: `${Math.max(8, Math.min(100, runtime?.load_progress_pct ?? 10))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                  {isLoaded ? (
                    <button type="button" className="btn btn-danger" style={{ flex: 1 }} onClick={onEject}>
                      <IconStop size={14} />
                      卸载模型并解锁模式
                    </button>
                  ) : isLoadingThis ? (
                    <button type="button" className="btn btn-primary" style={{ flex: 1 }} onClick={() => onLoadModelClick(m.id)}>
                      查看加载进度 ({runtime?.load_progress_pct ?? 10}%)
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      disabled={m.complete_shards === false}
                      onClick={() => onLoadModelClick(m.id)}
                    >
                      <IconPlay size={14} />
                      选择模式并加载
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn"
                    title="删除磁盘文件"
                    disabled={isLoaded || deletingId === m.id}
                    onClick={() => handleDelete(m)}
                    style={{ width: 38, padding: 0 }}
                  >
                    <IconTrash size={15} />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
};
