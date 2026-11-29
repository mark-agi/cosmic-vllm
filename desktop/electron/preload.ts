import { contextBridge } from "electron";

function readApiBase(): string {
  const flag = process.argv.find((a) => a.startsWith("--cosmic-api="));
  return flag ? flag.slice("--cosmic-api=".length) : "http://127.0.0.1:1234";
}

contextBridge.exposeInMainWorld("cosmic", {
  apiBase: readApiBase(),
  platform: process.platform,
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
  },
});

export interface CosmicBridge {
  apiBase: string;
  platform: string;
  versions: { electron: string; chrome: string; node: string };
}
