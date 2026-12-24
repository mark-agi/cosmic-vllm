import { contextBridge, ipcRenderer } from "electron";

function readApiBase(): string {
  const flag = process.argv.find((a) => a.startsWith("--cosmic-api="));
  return flag ? flag.slice("--cosmic-api=".length) : "http://127.0.0.1:1234";
}

export interface DesktopPrefs {
  closeToTray: boolean;
  autoStart: boolean;
  supported: boolean;
}

export interface TrayStatusPayload {
  modelName?: string;
  status?: string;
  tunnelConnected?: boolean;
}

contextBridge.exposeInMainWorld("cosmic", {
  apiBase: readApiBase(),
  platform: process.platform,
  softwareUi: process.argv.includes("--cosmic-software-ui=1"),
  systemLanguage: process.argv.find((arg) => arg.startsWith("--cosmic-language="))?.slice("--cosmic-language=".length),
  openLogin: (url: string, mode?: "window" | "external"): Promise<void> => ipcRenderer.invoke("cosmic:open-login", url, mode),
  closeLoginWindow: (): Promise<void> => ipcRenderer.invoke("cosmic:close-login-window"),
  openExternal: (url: string): Promise<void> => ipcRenderer.invoke("cosmic:open-external", url),
  setTheme: (theme: "dark" | "light") => {
    ipcRenderer.send("cosmic:set-theme", theme);
  },
  getDesktopPrefs: (): Promise<DesktopPrefs> => ipcRenderer.invoke("cosmic:get-desktop-prefs"),
  setDesktopPrefs: (patch: Partial<Pick<DesktopPrefs, "closeToTray" | "autoStart">>): Promise<DesktopPrefs> =>
    ipcRenderer.invoke("cosmic:set-desktop-prefs", patch),
  updateTrayStatus: (info: TrayStatusPayload) => {
    ipcRenderer.send("cosmic:update-tray-status", info);
  },
  hideToTray: () => {
    ipcRenderer.send("cosmic:hide-to-tray");
  },
  quitApp: () => {
    ipcRenderer.send("cosmic:quit-app");
  },
  openUpdateInstaller: (filePath: string): Promise<{ ok: boolean; error?: string }> =>
    ipcRenderer.invoke("cosmic:open-update-installer", filePath),
  onNavigate: (cb: (payload: { tab: string; action?: string }) => void) => {
    const handler = (_event: Electron.IpcRendererEvent, payload: { tab: string; action?: string }) => cb(payload);
    ipcRenderer.on("cosmic:navigate", handler);
    return () => {
      ipcRenderer.removeListener("cosmic:navigate", handler);
    };
  },
  onPrefsChanged: (cb: (prefs: DesktopPrefs) => void) => {
    const handler = (_event: Electron.IpcRendererEvent, prefs: DesktopPrefs) => cb(prefs);
    ipcRenderer.on("cosmic:desktop-prefs-changed", handler);
    return () => {
      ipcRenderer.removeListener("cosmic:desktop-prefs-changed", handler);
    };
  },
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
  },
});

export interface CosmicBridge {
  apiBase: string;
  platform: string;
  softwareUi?: boolean;
  systemLanguage?: string;
  openLogin: (url: string, mode?: "window" | "external") => Promise<void>;
  closeLoginWindow: () => Promise<void>;
  openExternal: (url: string) => Promise<void>;
  setTheme: (theme: "dark" | "light") => void;
  getDesktopPrefs: () => Promise<DesktopPrefs>;
  setDesktopPrefs: (patch: Partial<Pick<DesktopPrefs, "closeToTray" | "autoStart">>) => Promise<DesktopPrefs>;
  updateTrayStatus: (info: TrayStatusPayload) => void;
  hideToTray: () => void;
  quitApp: () => void;
  openUpdateInstaller: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
  onNavigate: (cb: (payload: { tab: string; action?: string }) => void) => () => void;
  onPrefsChanged: (cb: (prefs: DesktopPrefs) => void) => () => void;
  versions: { electron: string; chrome: string; node: string };
}
