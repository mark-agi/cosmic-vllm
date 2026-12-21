import type { TunnelStatus } from "../types";
import { getApiBase } from "./api";

export function gatewayAddresses(status?: TunnelStatus | null) {
  const fallback = new URL(getApiBase() || "/", window.location.href).href.replace(/\/$/, "");
  const dashboard = status?.lan_dashboard_url || status?.local_dashboard_url || `${fallback}/`;
  const api = status?.connected && status.api_url
    ? status.api_url
    : status?.lan_api_url || status?.local_api_url || `${fallback}/v1`;
  let listener = "正在读取监听地址";
  if (status?.local_api_url) {
    try {
      const url = new URL(status.local_api_url);
      const port = url.port || (url.protocol === "https:" ? "443" : "80");
      const scope = status.lan_ips?.length ? "局域网监听" : "本机监听";
      listener = `${scope} :${port}`;
    } catch {
      listener = "监听地址不可用";
    }
  }
  return { dashboard, api, listener };
}
