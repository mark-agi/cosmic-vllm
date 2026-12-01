import React, { useState } from "react";
import { hubAvatarProxyUrl } from "../lib/api";

interface IconProps {
  size?: number;
  className?: string;
}

/**
 * Official Cosmic Three-Bar Trademark SVG (exact brand path from CosmicAGI / CosmicAPI).
 * Never replaced with generated icons.
 */
export const CosmicLogo: React.FC<{ size?: number; className?: string }> = ({ size = 28, className }) => (
  <svg
    width={Math.round(size * 1.45)}
    height={size}
    viewBox="80 170 352 186"
    fill="none"
    className={className}
    aria-label="Cosmic Official Trademark"
  >
    <path
      fill="currentColor"
      fillRule="evenodd"
      d="M104 195H408V230H104Z M317 207H385V220H317Z M104 246H408V281H104Z M317 258H385V271H317Z M104 297H408V332H104Z M317 309H385V322H317Z"
    />
  </svg>
);

const Base: React.FC<IconProps & { children: React.ReactNode }> = ({ size = 18, className, children }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.8"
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

/** Official ModelScope geometric crystal brand icon */
export const IconModelScope: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
    <path d="M12 2.2 20.5 7v10L12 21.8 3.5 17V7L12 2.2Z" stroke="#624AFF" strokeWidth="1.7" fill="rgba(98,74,255,0.14)" />
    <path d="M7.5 15V9.2L12 12.6l4.5-3.4V15" stroke="#624AFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
    <circle cx="12" cy="15.8" r="1.35" fill="#38BDF8" />
  </svg>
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

/** Official HuggingFace geometric brand icon */
export const IconHuggingFace: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
    <circle cx="12" cy="12" r="9.2" fill="#FFD21E" stroke="#E5A900" strokeWidth="1.2" />
    <circle cx="9.2" cy="10.2" r="1.25" fill="#1F2937" />
    <circle cx="14.8" cy="10.2" r="1.25" fill="#1F2937" />
    <path d="M8.6 13.7c.9 1.6 2.1 2.3 3.4 2.3s2.5-.7 3.4-2.3" stroke="#1F2937" strokeWidth="1.65" strokeLinecap="round" />
    <path d="M5.4 15.2c.6-.7 1.7-.7 2.2.1M18.6 15.2c-.6-.7-1.7-.7-2.2.1" stroke="#B45309" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

function detectVendor(vendor?: string, name = ""): string {
  if (vendor && vendor !== "generic") return vendor.toLowerCase();
  const low = name.toLowerCase();
  if (low.includes("qwen") || low.includes("qwq") || low.includes("qvq")) return "qwen";
  if (low.includes("deepseek")) return "deepseek";
  if (low.includes("llama")) return "llama";
  if (low.includes("gemma")) return "gemma";
  if (low.includes("mistral") || low.includes("mixtral")) return "mistral";
  if (low.includes("glm") || low.includes("chatglm")) return "glm";
  if (low.includes("minimax")) return "minimax";
  return "generic";
}

export const ModelBrandIcon: React.FC<{ vendor?: string; name?: string; size?: number }> = ({
  vendor,
  name = "",
  size = 34,
}) => {
  const v = detectVendor(vendor, name);
  const palettes: Record<string, { bg: string; fg: string; ring: string; glow: string }> = {
    qwen: { bg: "linear-gradient(135deg, #5b4bff 0%, #0ea5e9 100%)", fg: "#ffffff", ring: "rgba(99,102,241,0.52)", glow: "0 6px 18px rgba(79,70,229,0.28)" },
    deepseek: { bg: "linear-gradient(135deg, #0284c7 0%, #38bdf8 100%)", fg: "#ffffff", ring: "rgba(56,189,248,0.52)", glow: "0 6px 18px rgba(2,132,199,0.28)" },
    llama: { bg: "linear-gradient(135deg, #2563eb 0%, #60a5fa 100%)", fg: "#ffffff", ring: "rgba(59,130,246,0.52)", glow: "0 6px 18px rgba(37,99,235,0.28)" },
    gemma: { bg: "linear-gradient(135deg, #059669 0%, #38bdf8 100%)", fg: "#ffffff", ring: "rgba(16,185,129,0.48)", glow: "0 6px 18px rgba(5,150,105,0.26)" },
    mistral: { bg: "linear-gradient(135deg, #f59e0b 0%, #ef4444 100%)", fg: "#ffffff", ring: "rgba(245,158,11,0.5)", glow: "0 6px 18px rgba(245,158,11,0.28)" },
    glm: { bg: "linear-gradient(135deg, #047857 0%, #06b6d4 100%)", fg: "#ffffff", ring: "rgba(6,182,212,0.48)", glow: "0 6px 18px rgba(4,120,87,0.26)" },
    minimax: { bg: "linear-gradient(135deg, #db2777 0%, #6366f1 100%)", fg: "#ffffff", ring: "rgba(236,72,153,0.48)", glow: "0 6px 18px rgba(219,39,119,0.28)" },
    generic: { bg: "linear-gradient(135deg, #0284c7 0%, #6366f1 100%)", fg: "#ffffff", ring: "rgba(56,189,248,0.46)", glow: "0 6px 18px rgba(2,132,199,0.24)" },
  };
  const pal = palettes[v] || palettes.generic;

  return (
    <div
      style={{
        width: size,
        height: size,
        borderRadius: Math.round(size * 0.28),
        background: pal.bg,
        border: `1px solid ${pal.ring}`,
        boxShadow: `${pal.glow}, inset 0 1px 0 rgba(255,255,255,0.34)`,
        color: pal.fg,
        display: "grid",
        placeItems: "center",
        flexShrink: 0,
      }}
      aria-hidden="true"
    >
      <svg width={Math.round(size * 0.58)} height={Math.round(size * 0.58)} viewBox="0 0 24 24" fill="none">
        {v === "qwen" && (
          <>
            <path d="M12 2.5 14.6 8.4 20.5 11 14.6 13.6 12 19.5 9.4 13.6 3.5 11 9.4 8.4 12 2.5Z" stroke="currentColor" strokeWidth="1.9" fill="currentColor" fillOpacity="0.16" />
            <circle cx="18.5" cy="5.5" r="1.4" fill="currentColor" />
          </>
        )}
        {v === "deepseek" && (
          <>
            <path d="M3.5 14.5c2.2-5 6.3-7.5 11.4-7 2.8.3 4.8 1.8 5.6 4.2-1.8 3.6-5.2 5.8-9.8 5.8-3 0-5.4-1.1-7.2-3Z" stroke="currentColor" strokeWidth="1.9" fill="currentColor" fillOpacity="0.15" />
            <circle cx="15" cy="11.5" r="1.3" fill="currentColor" />
          </>
        )}
        {v === "llama" && (
          <path d="M7 16c-2.5 0-4-1.7-4-4s1.6-4 4-4c2.4 0 4 2.5 5 4 1 1.5 2.6 4 5 4 2.5 0 4-1.7 4-4s-1.6-4-4-4c-2.2 0-3.7 1.8-4.5 3.1" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        )}
        {v === "gemma" && (
          <polygon points="12 2 20 8.5 12 22 4 8.5 12 2" stroke="currentColor" strokeWidth="1.9" fill="currentColor" fillOpacity="0.15" />
        )}
        {v === "mistral" && (
          <>
            <rect x="4" y="5" width="4" height="4" fill="currentColor" rx="0.8" />
            <rect x="16" y="5" width="4" height="4" fill="currentColor" rx="0.8" />
            <rect x="4" y="10" width="16" height="4" fill="currentColor" fillOpacity="0.8" rx="0.8" />
            <rect x="4" y="15" width="6" height="4" fill="currentColor" rx="0.8" />
            <rect x="14" y="15" width="6" height="4" fill="currentColor" rx="0.8" />
          </>
        )}
        {v === "glm" && (
          <>
            <polygon points="12 3 20 7.5 20 16.5 12 21 4 16.5 4 7.5" stroke="currentColor" strokeWidth="1.9" fill="currentColor" fillOpacity="0.14" />
            <circle cx="12" cy="12" r="2.6" fill="currentColor" />
          </>
        )}
        {v === "minimax" && (
          <>
            <rect x="4" y="9" width="3" height="9" rx="1.5" fill="currentColor" />
            <rect x="10.5" y="5" width="3" height="14" rx="1.5" fill="currentColor" />
            <rect x="17" y="8" width="3" height="10" rx="1.5" fill="currentColor" />
          </>
        )}
        {v === "generic" && (
          <>
            <rect x="4.5" y="4.5" width="15" height="15" rx="4" stroke="currentColor" strokeWidth="1.9" fill="currentColor" fillOpacity="0.12" />
            <circle cx="12" cy="12" r="2.8" fill="currentColor" />
          </>
        )}
      </svg>
    </div>
  );
};

export const ModelAvatar: React.FC<{ avatarUrl?: string; vendor?: string; name?: string; size?: number }> = ({
  avatarUrl,
  vendor,
  name = "",
  size = 46,
}) => {
  const [failed, setFailed] = useState(false);
  const proxied = hubAvatarProxyUrl(avatarUrl);
  if (proxied && !failed) {
    return (
      <div
        className="model-avatar-lg"
        style={{ width: size, height: size, borderRadius: Math.round(size * 0.28) }}
      >
        <img
          src={proxied}
          alt={name || "Model"}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailed(true)}
          style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
        />
      </div>
    );
  }
  return <ModelBrandIcon vendor={vendor} name={name} size={size} />;
};
