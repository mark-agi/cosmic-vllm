/** The desktop owns one gateway child. Other processes may be using nearby ports. */
export function ownedGateway(data: unknown, version: string, launchId: string): boolean {
  if (!data || typeof data !== "object" || !/^[a-f0-9]{32}$/.test(launchId)) return false;
  const value = data as Record<string, unknown>;
  return value.ok === true && value.product === "CosmicVLLM" &&
    value.version === version && value.desktop_launch_id === launchId;
}

export async function chooseGatewayPort(preferred: number, free: (port: number) => Promise<boolean>): Promise<number> {
  if (!Number.isInteger(preferred) || preferred < 1 || preferred > 65535) throw new Error("Invalid gateway port");
  const end = Math.min(preferred + 20, 65536);
  for (let port = preferred; port < end; port++) {
    if (await free(port)) return port;
  }
  throw new Error("本地网关端口正在使用。请关闭旧版奇点工厂后重试。 / Close the earlier Cosmic Factory and retry.");
}
