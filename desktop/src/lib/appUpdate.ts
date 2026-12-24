import type { AppEdition, AppUpdateCheckResult, AppUpdateStatus } from "../types";

const trusted = new Set(["cosmicagi.cn", "cosmicagi.online", "xn--api-o99fw79b.com", "cosmicapi.cn"]);

export function manualDownload(info: AppUpdateCheckResult | null, edition: AppEdition) {
  const item = info?.manual_update;
  if (!item || !info?.ok || info.offline || info.edition !== edition || edition === "linux" ||
      !/^\d{1,5}\.\d{1,5}\.\d{1,5}$/.test(item.version) || !/^[a-f0-9]{64}$/.test(item.sha256)) return null;
  const allowed = edition === "windows"
    ? [`CosmicFactory-Windows-${item.version}-x64-Setup.exe`, `CosmicVLLM-Windows-${item.version}-x64-Setup.exe`]
    : [`CosmicFactory-macOS-${item.version}-arm64.dmg`, `CosmicVLLM-macOS-${item.version}-arm64.dmg`];
  try {
    const { hostname } = new URL(item.url);
    return allowed.includes(item.filename) && trusted.has(hostname) &&
      item.url === `https://${hostname}/downloads/updates/${item.filename}` ? item : null;
  } catch {
    return null;
  }
}

// A stale ready file may still exist when checking a newer release. Match the
// exact offer the user selected, before asking Electron to verify it again.
export function matchesOffer(info: AppUpdateCheckResult, status: AppUpdateStatus) {
  return info.ok && !info.offline && info.has_update && !!info.download_url &&
    status.version === info.latest_version && !!info.filename && status.filename === info.filename &&
    /^[a-f0-9]{64}$/.test(info.sha256) && info.sha256 === status.sha256;
}

export function readyInstaller(info: AppUpdateCheckResult, status: AppUpdateStatus) {
  return matchesOffer(info, status) && status.status === "ready" && status.sha256_verified === true
    ? status.file_path || null : null;
}
