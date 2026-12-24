import { gatewayAddresses } from "../lib/gatewayAddress";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, getApiBase } from "../lib/api";
import type {
  AppEdition,
  MediaStudioStatus,
  MediaTaskItem,
  TunnelStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconAvatar,
  IconBolt,
  IconCheck,
  IconCopy,
  IconDownload,
  IconFileText,
  IconImage,
  IconMic,
  IconPlay,
  IconPlus,
  IconRefresh,
  IconSparkle,
  IconStop,
  IconTrash,
  IconVideo,
} from "../components/Icons";
import { ApplePillDropdown } from "../components/ApplePillDropdown";

export type MediaStudioSubTab = "image" | "video" | "speech" | "avatar" | "engines";

interface Props {
  edition: AppEdition;
  tunnel: TunnelStatus | null;
  initialSubTab?: MediaStudioSubTab;
  onNavigateDeveloper?: () => void;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取本地文件失败"));
    reader.readAsDataURL(file);
  });
}

export const MediaStudioView: React.FC<Props> = ({ edition, tunnel, initialSubTab = "image", onNavigateDeveloper }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [subTab, setSubTab] = useState<MediaStudioSubTab>(initialSubTab);
  const [status, setStatus] = useState<MediaStudioStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{ ok: boolean; msg: string } | null>(null);
  const [copiedId, setCopiedId] = useState("");

  useEffect(() => {
    setSubTab(initialSubTab);
  }, [initialSubTab]);

  // --- Image T2I / I2I state ---
  const [imgMode, setImgMode] = useState<"t2i" | "i2i">("t2i");
  const [imgModel, setImgModel] = useState("cosmic-image-flux2-klein-4b");
  const [imgPrompt, setImgPrompt] = useState("极简暖白工业设计风格的高性能本地 AI 算力工作站，自然柔和窗光，摄影棚级微距产品摄影");
  const [imgNeg, setImgNeg] = useState("低分辨率，模糊，畸变，水印");
  const [imgSize, setImgSize] = useState("1024x1024");
  const [imgSteps, setImgSteps] = useState(8);
  const [imgGuidance, setImgGuidance] = useState(3.5);
  const [imgAutoEject, setImgAutoEject] = useState(true);
  const [imgRefDataUrl, setImgRefDataUrl] = useState("");
  const [imgRefName, setImgRefName] = useState("");

  // --- Video T2V / I2V state ---
  const [vidMode, setVidMode] = useState<"t2v" | "i2v">("t2v");
  const [vidModel, setVidModel] = useState("");
  const [vidPrompt, setVidPrompt] = useState("赛博朋克雨夜霓虹都市街道，车灯光轨在湿润路面反射，电影级广角缓慢推进镜头");
  const [vidNeg, setVidNeg] = useState("模糊，低画质，变形，文字水印");
  const [vidSize, setVidSize] = useState("832x480");
  const [vidSeconds, setVidSeconds] = useState("3");
  const [vidSteps, setVidSteps] = useState(24);
  const [vidAutoEject, setVidAutoEject] = useState(true);
  const [vidImageDataUrl, setVidImageDataUrl] = useState("");
  const [vidImageName, setVidImageName] = useState("");

  // --- Speech TTS / Clone / ASR state ---
  const [ttsModel, setTtsModel] = useState("cosmic-speech-kokoro");
  const [ttsVoice, setTtsVoice] = useState("zh-female-warm");
  const [ttsSpeed, setTtsSpeed] = useState(1.0);
  const [ttsFormat, setTtsFormat] = useState<"wav" | "mp3">("wav");
  const [ttsText, setTtsText] = useState("你好，欢迎使用奇点工厂全模态本地工作台，图片、视频、语音与口播数字人全部本地一键部署并导出标准 API！");
  const [ttsResult, setTtsResult] = useState<{ blobUrl: string; engine: string; duration: string; mime: string } | null>(null);
  const [voiceName, setVoiceName] = useState("");
  const [voiceRefText, setVoiceRefText] = useState("");
  const [asrLang, setAsrLang] = useState("zh");
  const [asrFormat, setAsrFormat] = useState<"json" | "srt">("json");
  const [asrResult, setAsrResult] = useState("");

  // --- Real Neural Digital Human state (Zero fake built-in slideshow!) ---
  const [dhModel, setDhModel] = useState("cosmic-avatar-musetalk");
  const [dhAvatarId, setDhAvatarId] = useState("");
  const [dhInputMode, setDhInputMode] = useState<"text" | "audio">("text");
  const [dhText, setDhText] = useState("大家好！今天带你实测本地私有化部署的奇点工厂全模态工作台，全系列开源模型一键跑通！");
  const [dhVoice, setDhVoice] = useState("zh-female-warm");
  const [dhTtsModel, setDhTtsModel] = useState("cosmic-speech-kokoro");
  const [dhAudioDataUrl, setDhAudioDataUrl] = useState("");
  const [dhAudioName, setDhAudioName] = useState("");
  const [dhAspect, setDhAspect] = useState<"9:16" | "16:9" | "1:1">("9:16");
  const [dhResolution, setDhResolution] = useState<"480p" | "720p" | "1080p">("720p");
  const [dhAutoEject, setDhAutoEject] = useState(true);
  const [newAvatarName, setNewAvatarName] = useState("");

  const notify = (msg: string, ok = true) => {
    setToast({ ok, msg });
    window.setTimeout(() => setToast(null), 4600);
  };

  const fetchStatus = useCallback(() => {
    api
      .mediaStatus(edition)
      .then((res) => setStatus(res))
      .catch(() => {});
  }, [edition]);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    const active =
      status?.engines.some((e) => e.installing) ||
      status?.models.some((m) => m.downloading) ||
      status?.tasks.some((t) => t.status === "queued" || t.status === "in_progress");
    const timer = window.setInterval(() => {
      if (!document.hidden) void fetchStatus();
    }, active ? 2200 : 8000);
    return () => window.clearInterval(timer);
  }, [status, fetchStatus]);

  useEffect(() => {
    if (!dhAvatarId && status?.avatars && status.avatars.length > 0) {
      setDhAvatarId(status.avatars[0].id);
    }
  }, [dhAvatarId, status?.avatars]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".ms-card", {
          y: 8,
          opacity: 0,
          duration: 0.24,
          stagger: 0.035,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [subTab] },
  );

  const apiBase = getApiBase();
  const publicApiUrl = gatewayAddresses(tunnel).api;

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(""), 1800);
      notify("已复制到剪贴板");
    } catch {
      notify("复制失败，请手动复制", false);
    }
  };

  const imageModels = useMemo(() => (status?.models || []).filter((m) => m.engine_id === "image"), [status]);
  const videoModels = useMemo(() => (status?.models || []).filter(
    (m) => m.engine_id === "video" && m.modes?.includes(vidMode),
  ), [status, vidMode]);
  const videoModel = videoModels.find((m) => m.id === vidModel) ?? videoModels.find((m) => m.downloaded) ?? videoModels[0];
  const align32 = videoModel?.id === "cosmic-video-wan22-5b" || videoModel?.id === "cosmic-video-ltx";
  const videoSize = align32 && vidSize === "1280x720" ? "1280x704" : vidSize;
  const videoSeconds = Number(vidSeconds);
  const validDuration = Number.isInteger(videoSeconds) && videoSeconds >= 1 && videoSeconds <= 10;
  const videoFps = validDuration ? Math.min(16, Math.floor(120 / videoSeconds)) : null;
  const videoBlocker = !videoModel ? "暂无兼容模型"
    : !videoModel.downloaded ? "请先下载所选模型"
    : !status?.engines.some((e) => e.id === "video" && e.installed) ? "请先部署视频引擎"
    : !validDuration ? "请输入 1 至 10 的整数秒数"
    : vidMode === "i2v" && !vidImageDataUrl ? "请先上传首帧参考图" : "";
  const speechModels = useMemo(() => (status?.models || []).filter((m) => m.engine_id === "speech" && m.capability === "tts"), [status]);
  const avatarModels = useMemo(() => (status?.models || []).filter((m) => m.engine_id === "digital_human"), [status]);
  const imageTasks = useMemo(() => (status?.tasks || []).filter((t) => t.kind === "image"), [status]);
  const videoTasks = useMemo(() => (status?.tasks || []).filter((t) => t.kind === "video"), [status]);
  const dhTasks = useMemo(() => (status?.tasks || []).filter((t) => t.kind === "digital_human"), [status]);

  const handleInstallEngine = async (engineId: string) => {
    setBusy(true);
    try {
      const res = await api.mediaInstallEngine(engineId, edition);
      setStatus(res.status);
      notify("已启动独立隔离运行环境初始化");
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), false);
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadModel = async (modelId: string) => {
    setBusy(true);
    try {
      const res = await api.mediaDownloadModel(modelId, edition);
      setStatus(res.status);
      notify("已开始后台拉取模型权重，完成后自动入库并注册 /v1/models");
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), false);
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteModel = async (modelId: string, name: string) => {
    if (!window.confirm(`确定删除本地权重「${name}」吗？`)) return;
    setBusy(true);
    try {
      const res = await api.mediaDeleteModel(modelId, edition);
      setStatus(res.status);
      notify("已清理本地模型权重");
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), false);
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitImage = async () => {
    if (!imgPrompt.trim()) {
      notify("请输入图片提示词", false);
      return;
    }
    setBusy(true);
    try {
      await api.mediaCreateImage({
        prompt: imgPrompt.trim(),
        model: imgModel,
        negative_prompt: imgNeg.trim(),
        image_base64: imgMode === "i2i" ? imgRefDataUrl : "",
        size: imgSize,
        steps: imgSteps,
        guidance_scale: imgGuidance,
        auto_eject_llm: imgAutoEject,
      });
      fetchStatus();
      notify("图像生成任务已入队，完成后自动展示并开放 /v1/images API");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitVideo = async () => {
    if (!videoModel || videoBlocker) return;
    if (!vidPrompt.trim()) {
      notify("请输入视频提示词", false);
      return;
    }
    setBusy(true);
    try {
      await api.mediaCreateVideo({
        prompt: vidPrompt.trim(),
        model: videoModel.id,
        negative_prompt: vidNeg.trim(),
        image_base64: vidMode === "i2v" ? vidImageDataUrl : "",
        size: videoSize,
        seconds: videoSeconds,
        steps: vidSteps,
        auto_eject_llm: vidAutoEject,
      });
      fetchStatus();
      notify("视频生成任务已入队，实时进度刷新中");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const handleSynthesize = async () => {
    if (!ttsText.trim()) {
      notify("请输入要合成的文字", false);
      return;
    }
    setBusy(true);
    try {
      if (ttsResult?.blobUrl) URL.revokeObjectURL(ttsResult.blobUrl);
      const res = await api.mediaSynthesizeSpeech({
        input: ttsText.trim(),
        model: ttsModel,
        voice: ttsVoice,
        response_format: ttsFormat,
        speed: ttsSpeed,
      });
      setTtsResult(res);
      notify(`语音合成完成（${res.duration}s）`);
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), false);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadVoice = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    setBusy(true);
    try {
      const dataUrl = await fileToDataUrl(f);
      const res = await api.mediaAddVoice({
        name: voiceName.trim() || f.name.replace(/\.[^.]+$/, ""),
        data_url: dataUrl,
        filename: f.name,
        ref_text: voiceRefText.trim(),
      });
      setVoiceName("");
      setVoiceRefText("");
      setTtsVoice(res.voice.id);
      setDhVoice(res.voice.id);
      fetchStatus();
      notify(`已保存克隆音色「${res.voice.name}」`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadAsr = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    setBusy(true);
    try {
      const dataUrl = await fileToDataUrl(f);
      const res = await api.mediaTranscribeAudio({
        audio_base64: dataUrl,
        filename: f.name,
        language: asrLang,
        response_format: asrFormat,
      });
      setAsrResult(asrFormat === "srt" && res.srt ? res.srt : res.text || "");
      notify("语音识别转写完成");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadAvatar = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    setBusy(true);
    try {
      const dataUrl = await fileToDataUrl(f);
      const res = await api.mediaAddAvatar({
        name: newAvatarName.trim() || f.name.replace(/\.[^.]+$/, ""),
        data_url: dataUrl,
        filename: f.name,
        default_voice: dhVoice,
      });
      setNewAvatarName("");
      setDhAvatarId(res.avatar.id);
      fetchStatus();
      notify(`已保存主播形象「${res.avatar.name}」`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitDigitalHuman = async () => {
    if (!dhAvatarId) {
      notify("请先上传或选择一个数字人主播形象", false);
      return;
    }
    if (dhInputMode === "text" && !dhText.trim()) {
      notify("请输入口播台词", false);
      return;
    }
    if (dhInputMode === "audio" && !dhAudioDataUrl) {
      notify("请上传驱动音频文件", false);
      return;
    }
    setBusy(true);
    try {
      await api.mediaCreateDigitalHuman({
        model: dhModel,
        avatar_id: dhAvatarId,
        text: dhInputMode === "text" ? dhText.trim() : "",
        voice: dhVoice,
        tts_model: dhTtsModel,
        audio_base64: dhInputMode === "audio" ? dhAudioDataUrl : "",
        aspect_ratio: dhAspect,
        resolution: dhResolution,
        auto_eject_llm: dhAutoEject,
      });
      fetchStatus();
      notify("神经口播数字人任务已提交，完成后可直接预览和通过 API 下载 MP4");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), false);
    } finally {
      setBusy(false);
    }
  };

  const renderTaskList = (items: MediaTaskItem[], emptyHint: string) => {
    if (items.length === 0) {
      return (
        <div
          style={{
            padding: "28px 16px",
            borderRadius: 11,
            border: "1px dashed var(--line)",
            textAlign: "center",
            color: "var(--ink-muted)",
            fontSize: 12.5,
          }}
        >
          {emptyHint}
        </div>
      );
    }
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {items.map((t) => {
          const mediaUrl = `${apiBase}${t.content_url}`;
          const isImg = t.kind === "image";
          const ext = isImg ? "png" : "mp4";
          return (
            <div
              key={t.id}
              style={{
                padding: 14,
                borderRadius: 12,
                border: "1px solid var(--line)",
                background: "var(--surface-subtle)",
                display: "flex",
                flexDirection: "column",
                gap: 10,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10, flexWrap: "wrap" }}>
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                    <span className={`tag ${t.status === "completed" ? "ok" : t.status === "failed" ? "danger" : "cyan"}`}>
                      {t.status === "completed" ? (isImg ? "已出图" : "已出片") : t.status === "failed" ? "失败" : `${t.progress}%`}
                    </span>
                    <span style={{ fontWeight: 600, fontSize: 13, color: "var(--ink)" }}>{t.model_name}</span>
                    {t.size && <span className="tag">{t.size}</span>}
                    {t.size_bytes > 0 && <span className="tag">{fmtBytes(t.size_bytes)}</span>}
                  </div>
                  {t.prompt && (
                    <p style={{ margin: "6px 0 0", fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                      {t.prompt.slice(0, 120)}{t.prompt.length > 120 ? "…" : ""}
                    </p>
                  )}
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  {(t.status === "queued" || t.status === "in_progress") && (
                    <button type="button" className="btn btn-sm btn-danger" onClick={() => void api.mediaCancelTask(t.id).then(fetchStatus)}>
                      <IconStop size={11} /> 取消
                    </button>
                  )}
                  {t.status === "completed" && (
                    <a href={mediaUrl} download={`${t.id}.${ext}`} className="btn btn-sm btn-primary" style={{ textDecoration: "none" }}>
                      <IconDownload size={12} /> 下载 {ext.toUpperCase()}
                    </a>
                  )}
                  <button
                    type="button"
                    className="btn btn-sm"
                    title="复制该作品 API 地址"
                    onClick={() => void copyText(t.id, `${publicApiUrl.replace(/\/v1$/, "")}${t.content_url}`)}
                  >
                    {copiedId === t.id ? <IconCheck size={12} /> : <IconCopy size={12} />}
                  </button>
                  <button type="button" className="btn btn-sm" title="删除记录" onClick={() => void api.mediaDeleteTask(t.id).then(fetchStatus)}>
                    <IconTrash size={12} />
                  </button>
                </div>
              </div>

              {(t.status === "queued" || t.status === "in_progress") && (
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  <div style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>{t.stage || "处理中…"}</div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.max(4, t.progress)}%` }} />
                  </div>
                </div>
              )}

              {t.error && (
                <div style={{ fontSize: 12, color: "var(--danger)", lineHeight: 1.5 }}>
                  <IconAlertTriangle size={12} /> {t.error}
                </div>
              )}

              {t.status === "completed" && (
                isImg ? (
                  <img
                    src={mediaUrl}
                    alt={t.prompt}
                    style={{ width: "100%", maxHeight: 380, objectFit: "contain", borderRadius: 10, background: "#121210", border: "1px solid var(--line)" }}
                  />
                ) : (
                  <video
                    src={mediaUrl}
                    controls
                    playsInline
                    style={{ width: "100%", maxHeight: 340, borderRadius: 10, background: "#121210", border: "1px solid var(--line)" }}
                  />
                )
              )}
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header — Pure, Quiet, Single Serif Title */}
      <div className="page-header">
        <h1 className="page-title">多模态工坊</h1>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          {onNavigateDeveloper && (
            <button type="button" className="btn btn-sm" onClick={onNavigateDeveloper}>
              API 网关
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={fetchStatus} title="刷新状态">
            <IconRefresh size={14} />
          </button>
        </div>
      </div>

      {/* 5 Clean Frosted Segmented Tabs */}
      <div>
        <div className="seg-pills" style={{ flexWrap: "wrap", maxWidth: "100%" }}>
          {(
            [
              { id: "image", label: "图片生成", icon: IconImage },
              { id: "video", label: "视频生成", icon: IconVideo },
              { id: "speech", label: "语音与克隆", icon: IconMic },
              { id: "avatar", label: "口播数字人", icon: IconAvatar },
              { id: "engines", label: "引擎与模型部署", icon: IconBolt },
            ] as { id: MediaStudioSubTab; label: string; icon: React.FC<{ size?: number }> }[]
          ).map((t) => {
            const Icon = t.icon;
            const active = subTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                className={`seg-btn ${active ? "active" : ""}`}
                style={{ display: "inline-flex", alignItems: "center", gap: 6, height: 34, padding: "0 15px" }}
                onClick={() => setSubTab(t.id)}
              >
                <Icon size={14} />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {toast && (
        <div className={`tag ${toast.ok ? "ok" : "danger"}`} style={{ alignSelf: "flex-start" }}>
          {toast.ok ? <IconCheck size={13} /> : <IconAlertTriangle size={13} />}
          {toast.msg}
        </div>
      )}

      {/* ==================== TAB 1: IMAGE GENERATION ==================== */}
      {subTab === "image" && (
        <div className="grid-2" style={{ alignItems: "start" }}>
          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconImage size={15} />
                图片生成
              </span>
              <span className="tag ok">/v1/images/generations</span>
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" className={`btn btn-sm ${imgMode === "t2i" ? "btn-primary" : ""}`} onClick={() => setImgMode("t2i")}>
                文生图 (T2I)
              </button>
              <button type="button" className={`btn btn-sm ${imgMode === "i2i" ? "btn-primary" : ""}`} onClick={() => setImgMode("i2i")}>
                图生图编辑 (I2I)
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              <span>本地图片模型</span>
              <ApplePillDropdown
                ariaLabel="本地图片模型"
                fullWidth
                value={imgModel}
                onChange={setImgModel}
                options={imageModels.map((m) => ({
                  value: m.id,
                  label: m.name,
                  subtitle: `${m.fit_note} · ${m.downloaded ? "已下载" : "待下载"}`,
                }))}
              />
            </div>

            {imgMode === "i2i" && (
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <label className="btn" style={{ cursor: "pointer" }}>
                  <IconPlus size={13} /> 上传参考底图
                  <input
                    type="file"
                    accept="image/*"
                    style={{ display: "none" }}
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (!f) return;
                      setImgRefDataUrl(await fileToDataUrl(f));
                      setImgRefName(f.name);
                      setImgMode("i2i");
                    }}
                  />
                </label>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{imgRefName || "请选择参考图片"}</span>
              </div>
            )}

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              画面描述提示词 (Prompt)
              <textarea
                className="input"
                rows={4}
                value={imgPrompt}
                onChange={(e) => setImgPrompt(e.target.value)}
                style={{ resize: "vertical", lineHeight: 1.6 }}
              />
            </label>

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
              反向提示词（可选）
              <input className="input" value={imgNeg} onChange={(e) => setImgNeg(e.target.value)} />
            </label>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>图片尺寸</span>
                <ApplePillDropdown
                  ariaLabel="图片尺寸"
                  fullWidth
                  value={imgSize}
                  onChange={setImgSize}
                  options={[
                    { value: "1024x1024", label: "1024×1024 (1:1)" },
                    { value: "1280x720", label: "1280×720 (16:9 横图)" },
                    { value: "768x1344", label: "768×1344 (9:16 竖图)" },
                    { value: "768x1024", label: "768×1024 (3:4 封面)" },
                    { value: "512x512", label: "512×512 (快速草稿)" },
                  ]}
                />
              </div>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                采样步数
                <input type="number" className="input" min={1} max={50} value={imgSteps} onChange={(e) => setImgSteps(Number(e.target.value))} />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                引导系数 (CFG)
                <input type="number" step={0.5} className="input" min={1} max={15} value={imgGuidance} onChange={(e) => setImgGuidance(Number(e.target.value))} />
              </label>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, cursor: "pointer" }}>
              <input type="checkbox" checked={imgAutoEject} onChange={(e) => setImgAutoEject(e.target.checked)} style={{ accentColor: "var(--accent)" }} />
              <span>生图前自动卸载文本大模型释放完整{edition === "macos" ? "统一内存" : "显存"}</span>
            </label>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="btn btn-primary" style={{ flex: 1 }} disabled={busy} onClick={handleSubmitImage}>
                <IconSparkle size={14} />
                生成本地高清图片
              </button>
              <button type="button" className="btn" onClick={() => setSubTab("engines")}>
                部署图像引擎与模型
              </button>
            </div>
          </section>

          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 600, fontSize: 14.5 }}>生成画廊</span>
              <span className="tag">{imageTasks.length}</span>
            </div>
            {renderTaskList(
              imageTasks,
              "暂无图片记录，初始化引擎并下载模型后即可生成。",
            )}
          </section>
        </div>
      )}

      {/* ==================== TAB 2: VIDEO GENERATION ==================== */}
      {subTab === "video" && (
        <div className="grid-2" style={{ alignItems: "start" }}>
          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconVideo size={15} />
                视频生成
              </span>
              <span className="tag ok">/v1/videos</span>
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" className={`btn btn-sm ${vidMode === "t2v" ? "btn-primary" : ""}`} onClick={() => setVidMode("t2v")}>
                文生视频 (T2V)
              </button>
              <button type="button" className={`btn btn-sm ${vidMode === "i2v" ? "btn-primary" : ""}`} onClick={() => setVidMode("i2v")}>
                图生视频 (I2V)
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              <span>本地视频模型</span>
              <ApplePillDropdown
                ariaLabel="本地视频模型"
                fullWidth
                value={videoModel?.id ?? ""}
                onChange={setVidModel}
                options={videoModels.map((m) => ({
                  value: m.id,
                  label: m.name,
                  subtitle: `${m.fit_note} · ${m.downloaded ? "已下载" : "待下载"}`,
                }))}
              />
            </div>

            {vidMode === "i2v" && (
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <label className="btn" style={{ cursor: "pointer" }}>
                  <IconPlus size={13} /> 上传首帧参考图
                  <input
                    type="file"
                    accept="image/*"
                    style={{ display: "none" }}
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (!f) return;
                      setVidImageDataUrl(await fileToDataUrl(f));
                      setVidImageName(f.name);
                      setVidMode("i2v");
                    }}
                  />
                </label>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{vidImageName || "首帧将居中裁剪，保持原图比例"}</span>
              </div>
            )}

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              画面提示词 (Prompt)
              <textarea
                className="input"
                rows={4}
                value={vidPrompt}
                onChange={(e) => setVidPrompt(e.target.value)}
                style={{ resize: "vertical", lineHeight: 1.6 }}
              />
            </label>

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
              反向提示词（可选）
              <input className="input" value={vidNeg} onChange={(e) => setVidNeg(e.target.value)} />
            </label>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>分辨率</span>
                <ApplePillDropdown
                  ariaLabel="视频分辨率"
                  fullWidth
                  value={videoSize}
                  onChange={setVidSize}
                  options={[
                    { value: "832x480", label: "832×480 (轻量)" },
                    { value: "480x832", label: "480×832 (竖屏)" },
                    { value: "1280x704", label: "1280×704" },
                    ...(!align32 ? [{ value: "1280x720", label: "1280×720 (HD)" }] : []),
                    { value: "768x512", label: "768×512 (LTX 极速)" },
                  ]}
                />
              </div>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                时长（秒）{videoFps ? `· ${videoFps} 帧/秒` : ""}
                <input type="number" className="input" min={1} max={10} value={vidSeconds}
                  onChange={(e) => setVidSeconds(e.target.value)} />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                采样步数
                <input type="number" className="input" min={4} max={60} value={vidSteps} onChange={(e) => setVidSteps(Number(e.target.value))} />
              </label>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, cursor: "pointer" }}>
              <input type="checkbox" checked={vidAutoEject} onChange={(e) => setVidAutoEject(e.target.checked)} style={{ accentColor: "var(--accent)" }} />
              <span>生成前自动卸载文本大模型以腾出完整{edition === "macos" ? "统一内存" : "显存"}</span>
            </label>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="btn btn-primary" style={{ flex: 1 }} disabled={busy || Boolean(videoBlocker)} onClick={handleSubmitVideo}>
                <IconSparkle size={14} />
                {videoBlocker || "提交本地视频生成任务"}
              </button>
              <button type="button" className="btn" onClick={() => setSubTab("engines")}>
                部署视频引擎与模型
              </button>
            </div>
          </section>

          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 600, fontSize: 14.5 }}>视频成片</span>
              <span className="tag">{videoTasks.length}</span>
            </div>
            {renderTaskList(
              videoTasks,
              "暂无视频任务，初始化引擎后即可生成。",
            )}
          </section>
        </div>
      )}

      {/* ==================== TAB 3: SPEECH TTS / CLONE / ASR ==================== */}
      {subTab === "speech" && (
        <div className="grid-2" style={{ alignItems: "start" }}>
          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconMic size={15} />
                文字转语音与声音克隆 (TTS)
              </span>
              <span className="tag ok">API: /v1/audio/speech</span>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>语音模型</span>
                <ApplePillDropdown
                  ariaLabel="语音模型"
                  fullWidth
                  value={ttsModel}
                  onChange={setTtsModel}
                  options={speechModels.map((m) => ({
                    value: m.id,
                    label: m.name,
                    subtitle: m.downloaded ? "已下载就绪" : "待下载",
                  }))}
                />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>音色选择</span>
                <ApplePillDropdown
                  ariaLabel="音色选择"
                  fullWidth
                  value={ttsVoice}
                  onChange={setTtsVoice}
                  options={(status?.voices || []).map((v) => ({
                    value: v.id,
                    label: v.name,
                    subtitle: v.kind === "cloned" ? "个人克隆音色" : "内置标准音色",
                  }))}
                />
              </div>
            </div>

            <textarea
              className="input"
              rows={5}
              value={ttsText}
              onChange={(e) => setTtsText(e.target.value)}
              placeholder="输入任意中英文文案，本地即时合成自然语音…"
              style={{ resize: "vertical", lineHeight: 1.65 }}
            />

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, alignItems: "end" }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>语速：{ttsSpeed.toFixed(2)}×</span>
                <input
                  type="range"
                  className="cosmic-slider"
                  min={0.6}
                  max={1.6}
                  step={0.05}
                  value={ttsSpeed}
                  style={{ "--attr-min": "0.6", "--attr-max": "1.6", "--control-value": String(ttsSpeed) } as React.CSSProperties}
                  onChange={(e) => setTtsSpeed(Number(e.target.value))}
                />
              </label>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>输出格式</span>
                <ApplePillDropdown
                  ariaLabel="音频输出格式"
                  fullWidth
                  value={ttsFormat}
                  onChange={(val) => setTtsFormat(val as "wav" | "mp3")}
                  options={[
                    { value: "wav", label: "WAV 无损音质" },
                    { value: "mp3", label: "MP3 轻量流媒体" },
                  ]}
                />
              </div>
            </div>

            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleSynthesize}>
              <IconPlay size={14} />
              {busy ? "正在本地合成语音…" : "立即合成并试听"}
            </button>

            {ttsResult && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 11,
                  background: "var(--ok-soft)",
                  border: "1px solid rgba(63, 115, 84, 0.25)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
                  <span style={{ color: "var(--ok)", fontWeight: 600 }}>合成就绪 · 时长 {ttsResult.duration}s</span>
                  <a href={ttsResult.blobUrl} download={`cosmic-speech.${ttsFormat}`} className="btn btn-sm" style={{ textDecoration: "none" }}>
                    <IconDownload size={12} /> 下载音频
                  </a>
                </div>
                <audio src={ttsResult.blobUrl} controls style={{ width: "100%" }} />
              </div>
            )}
          </section>

          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontWeight: 600, fontSize: 14.5 }}>3 秒零样本克隆音色库</span>
                <span className="tag cyan">TTS 与口播通用</span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <input className="input" placeholder="音色名称（如：Mark 个人原声）" value={voiceName} onChange={(e) => setVoiceName(e.target.value)} />
                <input className="input" placeholder="参考音频对应台词（可选）" value={voiceRefText} onChange={(e) => setVoiceRefText(e.target.value)} />
              </div>
              <label className="btn" style={{ cursor: "pointer", alignSelf: "flex-start" }}>
                <IconPlus size={13} /> 上传 3–15 秒参考人声 (.wav / .mp3)
                <input type="file" accept="audio/*" style={{ display: "none" }} onChange={handleUploadVoice} />
              </label>

              {(status?.voices || []).filter((v) => v.kind === "cloned").length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {(status?.voices || []).filter((v) => v.kind === "cloned").map((v) => (
                    <div
                      key={v.id}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        padding: "8px 10px",
                        borderRadius: 9,
                        background: "var(--surface-subtle)",
                        border: "1px solid var(--line)",
                        fontSize: 12.5,
                      }}
                    >
                      <span>
                        <strong>{v.name}</strong> <span style={{ color: "var(--ink-muted)", fontFamily: "var(--font-mono)", fontSize: 11 }}>({v.id})</span>
                      </span>
                      <button type="button" className="btn btn-sm" onClick={() => void api.mediaDeleteVoice(v.id).then(fetchStatus)}>
                        <IconTrash size={12} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontWeight: 600, fontSize: 14.5 }}>语音识别转文字 / SRT 字幕 (ASR)</span>
                <span className="tag ok">API: /v1/audio/transcriptions</span>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                <ApplePillDropdown
                  ariaLabel="识别语言"
                  minMenuWidth={130}
                  value={asrLang}
                  onChange={setAsrLang}
                  options={[
                    { value: "zh", label: "中文" },
                    { value: "en", label: "English" },
                    { value: "", label: "自动识别" },
                  ]}
                />
                <ApplePillDropdown
                  ariaLabel="转写格式"
                  minMenuWidth={155}
                  value={asrFormat}
                  onChange={(val) => setAsrFormat(val as "json" | "srt")}
                  options={[
                    { value: "json", label: "纯文本 JSON" },
                    { value: "srt", label: "SRT 时间轴字幕" },
                  ]}
                />
                <label className="btn btn-primary" style={{ cursor: "pointer" }}>
                  <IconMic size={13} /> 上传音频开始转写
                  <input type="file" accept="audio/*,video/*" style={{ display: "none" }} onChange={handleUploadAsr} />
                </label>
              </div>
              {asrResult && (
                <pre className="code-block scroll-area" style={{ maxHeight: 180, fontSize: 12, whiteSpace: "pre-wrap" }}>
                  {asrResult}
                </pre>
              )}
            </section>
          </div>
        </div>
      )}

      {/* ==================== TAB 4: REAL NEURAL KOUBO DIGITAL HUMAN ==================== */}
      {subTab === "avatar" && (
        <div className="grid-2" style={{ alignItems: "start" }}>
          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconAvatar size={15} />
                口播数字人
              </span>
              <span className="tag ok">/v1/digital-human/generations</span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>选择或上传主播底片（正面照片或循环底片视频）</div>
              {(status?.avatars || []).length > 0 && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(112px, 1fr))", gap: 8 }}>
                  {(status?.avatars || []).map((av) => {
                    const selected = dhAvatarId === av.id;
                    const previewUrl = `${apiBase}/api/media/avatars/${av.id}/preview`;
                    return (
                      <div
                        key={av.id}
                        onClick={() => setDhAvatarId(av.id)}
                        style={{
                          cursor: "pointer",
                          borderRadius: 10,
                          padding: 6,
                          border: selected ? "2px solid var(--accent)" : "1px solid var(--line)",
                          background: selected ? "var(--accent-soft)" : "var(--surface-subtle)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 5,
                        }}
                      >
                        {av.media_kind === "video" ? (
                          <video src={previewUrl} muted style={{ width: "100%", height: 78, objectFit: "cover", borderRadius: 7 }} />
                        ) : (
                          <img src={previewUrl} alt={av.name} style={{ width: "100%", height: 78, objectFit: "cover", borderRadius: 7 }} />
                        )}
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                          <span style={{ fontSize: 11.5, fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {av.name}
                          </span>
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 20, height: 20 }}
                            title="删除形象"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              void api.mediaDeleteAvatar(av.id).then(fetchStatus);
                            }}
                          >
                            <IconTrash size={11} />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <input
                  type="text"
                  className="input"
                  style={{ flex: 1, minWidth: 140 }}
                  placeholder="主播名称（如：白背心主播 / Mark 本人）"
                  value={newAvatarName}
                  onChange={(e) => setNewAvatarName(e.target.value)}
                />
                <label className="btn" style={{ cursor: "pointer" }}>
                  <IconPlus size={13} /> 上传人像照 / MP4底片
                  <input type="file" accept="image/*,video/mp4,video/quicktime" style={{ display: "none" }} onChange={handleUploadAvatar} />
                </label>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              <span>口播数字人模型</span>
              <ApplePillDropdown
                ariaLabel="口播数字人模型"
                fullWidth
                value={dhModel}
                onChange={setDhModel}
                options={avatarModels.map((m) => ({
                  value: m.id,
                  label: m.name,
                  subtitle: `${m.fit_note} · ${m.downloaded ? "已下载" : "待下载"}`,
                }))}
              />
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" className={`btn btn-sm ${dhInputMode === "text" ? "btn-primary" : ""}`} onClick={() => setDhInputMode("text")}>
                文本驱动（自动配音→口播）
              </button>
              <button type="button" className={`btn btn-sm ${dhInputMode === "audio" ? "btn-primary" : ""}`} onClick={() => setDhInputMode("audio")}>
                上传真实录音驱动
              </button>
            </div>

            {dhInputMode === "text" ? (
              <>
                <textarea
                  className="input"
                  rows={4}
                  placeholder="输入数字人要讲的口播台词…"
                  value={dhText}
                  onChange={(e) => setDhText(e.target.value)}
                  style={{ resize: "vertical", lineHeight: 1.6 }}
                />
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    <span>播报音色（支持克隆音）</span>
                    <ApplePillDropdown
                      ariaLabel="播报音色"
                      fullWidth
                      value={dhVoice}
                      onChange={setDhVoice}
                      options={(status?.voices || []).map((v) => ({
                        value: v.id,
                        label: v.name,
                        subtitle: v.kind === "cloned" ? "个人克隆音色" : "内置标准音色",
                      }))}
                    />
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    <span>配音模型</span>
                    <ApplePillDropdown
                      ariaLabel="配音模型"
                      fullWidth
                      value={dhTtsModel}
                      onChange={setDhTtsModel}
                      options={speechModels.map((m) => ({
                        value: m.id,
                        label: m.name,
                      }))}
                    />
                  </div>
                </div>
              </>
            ) : (
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <label className="btn" style={{ cursor: "pointer" }}>
                  <IconMic size={13} /> 选择驱动音频 (.wav / .mp3)
                  <input
                    type="file"
                    accept="audio/*"
                    style={{ display: "none" }}
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (!f) return;
                      setDhAudioDataUrl(await fileToDataUrl(f));
                      setDhAudioName(f.name);
                      setDhInputMode("audio");
                    }}
                  />
                </label>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{dhAudioName || "尚未选择音频"}</span>
              </div>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>画面比例</span>
                <ApplePillDropdown
                  ariaLabel="画面比例"
                  fullWidth
                  value={dhAspect}
                  onChange={(val) => setDhAspect(val as "9:16" | "16:9" | "1:1")}
                  options={[
                    { value: "9:16", label: "9:16 竖屏口播" },
                    { value: "16:9", label: "16:9 横屏解说" },
                    { value: "1:1", label: "1:1 方形" },
                  ]}
                />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>输出分辨率</span>
                <ApplePillDropdown
                  ariaLabel="输出分辨率"
                  fullWidth
                  value={dhResolution}
                  onChange={(val) => setDhResolution(val as "480p" | "720p" | "1080p")}
                  options={[
                    { value: "720p", label: "720p 高清" },
                    { value: "1080p", label: "1080p 超清" },
                    { value: "480p", label: "480p 极速" },
                  ]}
                />
              </div>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, cursor: "pointer" }}>
              <input type="checkbox" checked={dhAutoEject} onChange={(e) => setDhAutoEject(e.target.checked)} style={{ accentColor: "var(--accent)" }} />
              <span>生成前自动卸载文本大模型释放完整{edition === "macos" ? "统一内存" : "显存"}</span>
            </label>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="btn btn-primary" style={{ flex: 1 }} disabled={busy} onClick={handleSubmitDigitalHuman}>
                <IconPlay size={14} />
                提交神经口播数字人任务
              </button>
              <button type="button" className="btn" onClick={() => setSubTab("engines")}>
                部署口播引擎与模型
              </button>
            </div>
          </section>

          <section className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 600, fontSize: 14.5 }}>口播成片</span>
              <span className="tag">{dhTasks.length}</span>
            </div>
            {renderTaskList(
              dhTasks,
              "暂无口播成片，上传人像并初始化引擎后即可生成。",
            )}
          </section>
        </div>
      )}

      {/* ==================== TAB 5: 4 ENGINES & FULL MODEL CATALOG ==================== */}
      {subTab === "engines" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div className="grid-2">
            {(status?.engines || []).map((eng) => (
              <article key={eng.id} className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 15, color: "var(--ink)" }}>{eng.name}</div>
                    <p style={{ margin: "4px 0 0", fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.5 }}>{eng.subtitle}</p>
                  </div>
                  <span className={`tag ${eng.installed ? "ok" : eng.installing ? "cyan" : ""}`}>
                    {eng.installed ? "已就绪" : eng.installing ? `${eng.progress}%` : "待安装"}
                  </span>
                </div>

                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {eng.api_endpoints.slice(0, 3).map((ep) => (
                    <span key={ep} className="tag" style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>
                      {ep}
                    </span>
                  ))}
                </div>

                {eng.installing && (
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.max(6, eng.progress)}%` }} />
                  </div>
                )}

                {eng.error && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{eng.error}</div>}

                <div style={{ marginTop: "auto", paddingTop: 4 }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${eng.installed ? "" : "btn-primary"}`}
                    style={{ width: "100%" }}
                    disabled={busy || eng.installing}
                    onClick={() => handleInstallEngine(eng.id)}
                  >
                    <IconDownload size={13} />
                    {eng.installing ? `正在初始化 ${eng.progress}%…` : eng.installed ? "重新校验 / 修复环境" : "一键初始化独立引擎"}
                  </button>
                </div>

                {eng.logs.length > 0 && (
                  <pre className="code-block scroll-area" style={{ maxHeight: 100, fontSize: 10.5 }}>
                    {eng.logs.slice(-6).join("\n")}
                  </pre>
                )}
              </article>
            ))}
          </div>

          <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 600, fontSize: 15, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconFileText size={15} />
                全平台多模态精选模型清单（下载后自动加入模型库与 /v1/models）
              </span>
            </div>

            <div className="grid-3">
              {(status?.models || []).map((m) => (
                <article key={m.id} className="glass-card ms-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                    <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)", lineHeight: 1.4 }}>{m.name}</div>
                    <span className={`tag ${m.downloaded ? "ok" : m.downloading ? "cyan" : m.fit === "ready" ? "indigo" : ""}`}>
                      {m.downloaded ? "已就绪" : m.downloading ? "下载中…" : `${m.size_gib} GB`}
                    </span>
                  </div>
                  <p style={{ margin: 0, fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>{m.summary}</p>
                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                    <span className={`tag ${m.fit === "ready" ? "ok" : m.fit === "tight" ? "cyan" : ""}`}>{m.fit_note}</span>
                    <span className="tag">{m.license}</span>
                    {m.tags.slice(0, 2).map((tg) => (
                      <span key={tg} className="tag">{tg}</span>
                    ))}
                  </div>
                  {m.download_error && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{m.download_error}</div>}
                  <div style={{ marginTop: "auto", display: "flex", gap: 6, paddingTop: 4 }}>
                    {m.downloaded ? (
                      <>
                        <div className="tag ok" style={{ flex: 1, justifyContent: "center", padding: "6px 0" }}>
                          <IconCheck size={12} /> 权重已就绪 · API 可调用
                        </div>
                        <button type="button" className="btn btn-sm" title="删除权重" onClick={() => handleDeleteModel(m.id, m.name)}>
                          <IconTrash size={12} />
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        style={{ width: "100%" }}
                        disabled={busy || m.downloading}
                        onClick={() => handleDownloadModel(m.id)}
                      >
                        <IconDownload size={12} />
                        {m.downloading ? "后台拉取权重中…" : `一键下载模型 (${m.size_gib} GB)`}
                      </button>
                    )}
                  </div>
                </article>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
