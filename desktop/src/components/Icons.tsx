import { factoryName } from "../lib/brand";
import React, { useState } from "react";
import { hubAvatarProxyUrl } from "../lib/api";
import cosmicLogoImg from "../assets/cosmic-logo.png";
import modelscopeIcon from "../assets/vendor-icons/modelscope.svg";
import huggingfaceIcon from "../assets/vendor-icons/huggingface.svg";
import qwenIcon from "../assets/vendor-icons/qwen.svg";
import deepseekIcon from "../assets/vendor-icons/deepseek.svg";
import gemmaIcon from "../assets/vendor-icons/gemma.svg";
import metaIcon from "../assets/vendor-icons/meta.svg";
import zhipuIcon from "../assets/vendor-icons/zhipu.svg";
import mistralIcon from "../assets/vendor-icons/mistral.svg";
import minimaxIcon from "../assets/vendor-icons/minimax.svg";

interface IconProps {
  size?: number;
  className?: string;
}

/**
 * Official Cosmic Rounded-Square Brand Mark (authentic asset — 1:1 square, never stretched).
 */
export const CosmicLogo: React.FC<{ size?: number; className?: string }> = ({ size = 34, className }) => (
  <img
    src={cosmicLogoImg}
    alt={factoryName}
    width={size}
    height={size}
    className={className}
    draggable={false}
    style={{
      width: size,
      height: size,
      borderRadius: Math.round(size * 0.22),
      display: "block",
      objectFit: "cover",
      flexShrink: 0,
    }}
  />
);

const Base: React.FC<IconProps & { children: React.ReactNode }> = ({ size = 18, className, children }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.65"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    aria-hidden="true"
  >
    {children}
  </svg>
);

export const IconChat: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M21 12a8.5 8.5 0 0 1-8.5 8.5H5l-2 2 1-5A8.5 8.5 0 1 1 21 12Z" />
  </Base>
);

export const IconTerminal: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polyline points="4 17 10 11 4 5" />
    <line x1="12" y1="19" x2="20" y2="19" />
  </Base>
);

export const IconModels: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M12 3 3 8l9 5 9-5-9-5Z" />
    <path d="m3 13 9 5 9-5" />
    <path d="m3 18 9 5 9-5" />
  </Base>
);

export const IconDiscover: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="9" />
    <polygon points="16.2 7.8 14.1 14.1 7.8 16.2 9.9 9.9 16.2 7.8" />
  </Base>
);

export const IconPlugins: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="6" y="6" width="12" height="12" rx="2" />
    <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3" />
  </Base>
);

export const IconFinetune: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M12 3v3M12 18v3M3 12h3M18 12h3" />
    <path d="m5.6 5.6 2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1" />
    <circle cx="12" cy="12" r="4" />
  </Base>
);

export const IconUser: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M20 21a8 8 0 0 0-16 0" />
    <circle cx="12" cy="8" r="4" />
  </Base>
);

export const IconBolt: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
  </Base>
);

export const IconSearch: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="11" cy="11" r="7" />
    <line x1="21" y1="21" x2="16.65" y2="16.65" />
  </Base>
);

export const IconDownload: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="7 10 12 15 17 10" />
    <line x1="12" y1="15" x2="12" y2="3" />
  </Base>
);

export const IconPlay: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polygon points="6 4 20 12 6 20 6 4" />
  </Base>
);

export const IconStop: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="5" y="5" width="14" height="14" rx="2" />
  </Base>
);

export const IconTrash: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polyline points="3 6 5 6 21 6" />
    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
  </Base>
);

export const IconCopy: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="9" y="9" width="13" height="13" rx="2" />
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </Base>
);

export const IconCheck: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polyline points="20 6 9 17 4 12" />
  </Base>
);

export const IconRefresh: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polyline points="23 4 23 10 17 10" />
    <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
  </Base>
);

export const IconSend: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="22" y1="2" x2="11" y2="13" />
    <polygon points="22 2 15 22 11 13 2 9 22 2" />
  </Base>
);

export const IconX: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="18" y1="6" x2="6" y2="18" />
    <line x1="6" y1="6" x2="18" y2="18" />
  </Base>
);

export const IconPlus: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="12" y1="5" x2="12" y2="19" />
    <line x1="5" y1="12" x2="19" y2="12" />
  </Base>
);

export const IconChevronDown: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <polyline points="6 9 12 15 18 9" />
  </Base>
);

export const IconNetwork: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="5" r="2.5" />
    <circle cx="5" cy="19" r="2.5" />
    <circle cx="19" cy="19" r="2.5" />
    <line x1="10.8" y1="7.2" x2="6.2" y2="16.8" />
    <line x1="13.2" y1="7.2" x2="17.8" y2="16.8" />
    <line x1="7.5" y1="19" x2="16.5" y2="19" />
  </Base>
);

export const IconGlobe: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="9.5" />
    <path d="M2.5 12h19" />
    <path d="M12 2.5a14.5 14.5 0 0 1 0 19 14.5 14.5 0 0 1 0-19Z" />
  </Base>
);

export const IconCloud: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M17.5 19H7a5 5 0 1 1 1.2-9.85A6 6 0 0 1 19.6 11a4 4 0 0 1-2.1 8Z" />
  </Base>
);

export const IconLock: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="4" y="11" width="16" height="10" rx="2.5" />
    <path d="M8 11V7a4 4 0 0 1 8 0v4" />
  </Base>
);

export const IconShield: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
  </Base>
);

export const IconFolder: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2Z" />
  </Base>
);

export const IconCalculator: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="4" y="2" width="16" height="20" rx="2" />
    <line x1="8" y1="6" x2="16" y2="6" />
    <line x1="8" y1="11" x2="8.01" y2="11" />
    <line x1="12" y1="11" x2="12.01" y2="11" />
    <line x1="16" y1="11" x2="16.01" y2="11" />
    <line x1="8" y1="15" x2="8.01" y2="15" />
    <line x1="12" y1="15" x2="12.01" y2="15" />
    <line x1="16" y1="15" x2="16.01" y2="15" />
    <line x1="8" y1="19" x2="12" y2="19" />
    <line x1="16" y1="19" x2="16.01" y2="19" />
  </Base>
);

export const IconBot: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="3" y="8" width="18" height="11" rx="4" />
    <path d="M12 3v5" />
    <circle cx="9" cy="13.5" r="1.2" fill="currentColor" stroke="none" />
    <circle cx="15" cy="13.5" r="1.2" fill="currentColor" stroke="none" />
    <path d="M9.5 16.5h5" />
  </Base>
);

export const IconVideo: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="2.5" y="5.5" width="13.5" height="13" rx="2.5" />
    <path d="m16 10 5.5-3v10L16 14" />
  </Base>
);

export const IconMic: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="9" y="2.5" width="6" height="11" rx="3" />
    <path d="M5.5 10.5a6.5 6.5 0 0 0 13 0" />
    <line x1="12" y1="17" x2="12" y2="21.5" />
    <line x1="8.5" y1="21.5" x2="15.5" y2="21.5" />
  </Base>
);

export const IconAvatar: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="3" y="3" width="18" height="18" rx="4" />
    <circle cx="12" cy="9.5" r="3" />
    <path d="M6.8 18.5a5.5 5.5 0 0 1 10.4 0" />
  </Base>
);

export const IconImage: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="3" y="4" width="18" height="16" rx="2.5" />
    <circle cx="8.5" cy="9.5" r="1.5" />
    <path d="m21 15.5-5-4.5-6.5 6.5" />
  </Base>
);

export const IconSliders: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="4" y1="6" x2="20" y2="6" />
    <circle cx="9" cy="6" r="2" />
    <line x1="4" y1="12" x2="20" y2="12" />
    <circle cx="15" cy="12" r="2" />
    <line x1="4" y1="18" x2="20" y2="18" />
    <circle cx="11" cy="18" r="2" />
  </Base>
);

export const IconSun: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
  </Base>
);

export const IconMoon: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
  </Base>
);

export const IconLogOut: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
    <polyline points="16 17 21 12 16 7" />
    <line x1="21" y1="12" x2="9" y2="12" />
  </Base>
);

export const IconAlertTriangle: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z" />
    <line x1="12" y1="9" x2="12" y2="13" />
    <line x1="12" y1="17" x2="12.01" y2="17" />
  </Base>
);

export const IconSparkle: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="m12 3 1.9 5.6L19.5 10.5l-5.6 1.9L12 18l-1.9-5.6-5.6-1.9 5.6-1.9L12 3Z" />
  </Base>
);

export const IconCpu: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="5" y="5" width="14" height="14" rx="2" />
    <rect x="9" y="9" width="6" height="6" />
    <path d="M9 1v4M15 1v4M9 19v4M15 19v4M19 9h4M19 15h4M1 9h4M1 15h4" />
  </Base>
);

export const IconArrowUpRight: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="7" y1="17" x2="17" y2="7" />
    <polyline points="7 7 17 7 17 17" />
  </Base>
);

export const IconCamera: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2Z" />
    <circle cx="12" cy="13" r="4" />
  </Base>
);

export const IconWallet: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <rect x="2" y="5" width="20" height="14" rx="2" />
    <path d="M16 12h.01" />
    <path d="M2 9h20" />
  </Base>
);

export const IconBarChart: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <line x1="18" y1="20" x2="18" y2="10" />
    <line x1="12" y1="20" x2="12" y2="4" />
    <line x1="6" y1="20" x2="6" y2="14" />
  </Base>
);

export const IconFileText: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
    <polyline points="14 2 14 8 20 8" />
    <line x1="16" y1="13" x2="8" y2="13" />
    <line x1="16" y1="17" x2="8" y2="17" />
  </Base>
);

export const IconSettings: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="3" />
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z" />
  </Base>
);

export const IconClock: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="9" />
    <polyline points="12 7 12 12 15 14" />
  </Base>
);

export const IconDatabase: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <ellipse cx="12" cy="5" rx="8" ry="3" />
    <path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5" />
    <path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3" />
  </Base>
);

export const IconPaperclip: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
  </Base>
);

export const IconUpload: React.FC<IconProps> = (p) => (
  <Base {...p}>
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="17 8 12 3 7 8" />
    <line x1="12" y1="3" x2="12" y2="15" />
  </Base>
);

/** Official ModelScope (魔搭社区) SVG brand icon */
export const IconModelScope: React.FC<IconProps> = ({ size = 18, className }) => (
  <img
    src={modelscopeIcon}
    alt="ModelScope"
    width={size}
    height={size}
    className={className}
    draggable={false}
    style={{ width: size, height: size, display: "block", flexShrink: 0 }}
  />
);

/** Official GitHub Octocat brand icon */
export const IconGitHub: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
    <path
      fillRule="evenodd"
      clipRule="evenodd"
      d="M12 2C6.477 2 2 6.59 2 12.253c0 4.53 2.865 8.374 6.839 9.73.5.095.682-.222.682-.493 0-.243-.009-.887-.014-1.741-2.782.618-3.369-1.374-3.369-1.374-.454-1.184-1.11-1.5-1.11-1.5-.908-.636.069-.623.069-.623 1.003.072 1.531 1.055 1.531 1.055.892 1.567 2.341 1.114 2.91.852.092-.663.35-1.115.636-1.371-2.22-.259-4.555-1.138-4.555-5.066 0-1.119.389-2.034 1.029-2.75-.103-.259-.446-1.302.098-2.714 0 0 .84-.276 2.75 1.051A9.35 9.35 0 0 1 12 6.844c.85.004 1.705.118 2.504.345 1.909-1.327 2.747-1.051 2.747-1.051.546 1.412.203 2.455.1 2.714.64.716 1.028 1.631 1.028 2.75 0 3.938-2.339 4.804-4.566 5.058.359.317.678.943.678 1.901 0 1.372-.012 2.479-.012 2.816 0 .274.18.594.688.492C19.138 20.623 22 16.782 22 12.253 22 6.59 17.523 2 12 2Z"
    />
  </svg>
);

/** Official HuggingFace SVG brand icon */
export const IconHuggingFace: React.FC<IconProps> = ({ size = 18, className }) => (
  <img
    src={huggingfaceIcon}
    alt="HuggingFace"
    width={size}
    height={size}
    className={className}
    draggable={false}
    style={{ width: size, height: size, display: "block", flexShrink: 0 }}
  />
);

function detectVendor(vendor?: string, name = ""): string {
  const v = (vendor || "").toLowerCase();
  const n = (name || "").toLowerCase();
  const combined = `${v} ${n}`;

  // 1. Check authoritative repo owner / model prefix first (prevents e.g. DeepSeek-R1-Distill-Qwen matching Qwen)
  if (v.includes("deepseek") || n.startsWith("deepseek")) return "deepseek";
  if (v.includes("qwen") || n.startsWith("qwen") || n.startsWith("qwq") || n.startsWith("qvq")) return "qwen";
  if (v.includes("zhipu") || v.includes("thudm") || n.startsWith("glm") || n.startsWith("chatglm")) return "glm";
  if (v.includes("google") || n.startsWith("gemma") || n.startsWith("gemini")) return "gemma";
  if (v.includes("meta") || n.startsWith("llama")) return "llama";
  if (v.includes("mistral") || n.startsWith("mistral") || n.startsWith("mixtral") || n.startsWith("codestral")) return "mistral";
  if (v.includes("minimax") || n.startsWith("minimax")) return "minimax";

  // 2. Fallback substring match (deepseek before qwen/llama for distilled variants)
  if (combined.includes("deepseek")) return "deepseek";
  if (combined.includes("qwen") || combined.includes("qwq") || combined.includes("qvq") || combined.includes("千问")) return "qwen";
  if (combined.includes("glm") || combined.includes("chatglm") || combined.includes("zhipu") || combined.includes("智谱")) return "glm";
  if (combined.includes("gemma") || combined.includes("google") || combined.includes("gemini")) return "gemma";
  if (combined.includes("llama") || combined.includes("meta")) return "llama";
  if (combined.includes("mistral") || combined.includes("mixtral") || combined.includes("codestral")) return "mistral";
  if (combined.includes("minimax")) return "minimax";
  return "generic";
}

const VENDOR_ICON_MAP: Record<string, string> = {
  qwen: qwenIcon,
  deepseek: deepseekIcon,
  llama: metaIcon,
  gemma: gemmaIcon,
  mistral: mistralIcon,
  glm: zhipuIcon,
  minimax: minimaxIcon,
};

/**
 * Official Model Vendor Logo Tile (generous sizing, authentic brand SVGs from LobeHub Icons).
 */
export const ModelBrandIcon: React.FC<{ vendor?: string; name?: string; size?: number }> = ({
  vendor,
  name = "",
  size = 52,
}) => {
  const v = detectVendor(vendor, name);
  const iconSrc = VENDOR_ICON_MAP[v];

  if (!iconSrc) {
    return <CosmicLogo size={size} />;
  }

  return (
    <div
      className="model-brand-tile"
      style={{
        width: size,
        height: size,
        borderRadius: Math.round(size * 0.24),
        background: "var(--surface-panel)",
        border: "1px solid var(--line-strong)",
        boxShadow: "0 1px 3px rgba(25, 24, 21, 0.06)",
        display: "grid",
        placeItems: "center",
        flexShrink: 0,
        overflow: "hidden",
      }}
      aria-hidden="true"
    >
      <img
        src={iconSrc}
        alt={name || v}
        draggable={false}
        style={{
          width: Math.round(size * 0.68),
          height: Math.round(size * 0.68),
          objectFit: "contain",
          display: "block",
        }}
      />
    </div>
  );
};

export const ModelAvatar: React.FC<{ avatarUrl?: string; vendor?: string; name?: string; size?: number }> = ({
  avatarUrl,
  vendor,
  name = "",
  size = 52,
}) => {
  const [failedUrl, setFailedUrl] = useState("");
  // Prefer bundled marks for known model families. Installed models must keep
  // their identity when the hub is offline or the upstream avatar has moved.
  const bundled = VENDOR_ICON_MAP[detectVendor(vendor, name)];
  const proxied = bundled ? "" : hubAvatarProxyUrl(avatarUrl);
  if (proxied && failedUrl !== proxied) {
    return (
      <div
        className="model-avatar-lg"
        style={{ width: size, height: size, borderRadius: Math.round(size * 0.24) }}
      >
        <img
          src={proxied}
          alt={name || "Model"}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailedUrl(proxied)}
          style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
        />
      </div>
    );
  }
  return <ModelBrandIcon vendor={vendor} name={name} size={size} />;
};
