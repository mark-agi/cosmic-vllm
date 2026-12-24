import { randomBytes } from "node:crypto";
import { ownedGateway, chooseGatewayPort } from "./gateway-start";
import { authorizeDesktopLogin } from "./login-launch";
import { pathToFileURL } from "node:url";
import { verifyFile, verifyMacPublisher, verifyWindowsPublisher } from "./update-trust";
import { app, BrowserWindow, dialog, ipcMain, Menu, nativeImage, shell, Tray } from "electron";
import { ChildProcess, spawn, spawnSync } from "node:child_process";
import { chmodSync, closeSync, copyFileSync, cpSync, existsSync, lstatSync, mkdirSync, openSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { basename, delimiter, dirname, join, resolve } from "node:path";

const factoryName = () => /^zh(?:-|$)/i.test(app.getLocale()) ? "奇点工厂" : "Cosmic Factory";
const APP_VERSION = app.getVersion();
const launchId = randomBytes(16).toString("hex");
const desktopHeader = randomBytes(32).toString("hex");
const IS_DEV = !app.isPackaged;
const DEFAULT_GATEWAY_PORT = Number(process.env.COSMICVLLM_PORT || "1234");
const START_HIDDEN = process.argv.includes("--hidden") || (process.platform === "darwin" && app.isPackaged && app.getLoginItemSettings().wasOpenedAtLogin);

if (process.platform === "linux" && process.env.APPIMAGE) {
  if (app.commandLine.hasSwitch("no-sandbox")) {
    dialog.showErrorBox("奇点工厂", "无法安全启用应用沙箱，已停止启动。请使用已验证的系统安装包或联系支持。");
    app.exit(1);
  }
  app.enableSandbox();
}
function migrateLegacyUserData(): void {
  try {
    const appData = app.getPath("appData");
    const legacyDir = join(appData, "Cosmic vLLM");
    const nextDir = join(appData, "Cosmic Factory");
    if (!existsSync(legacyDir)) return;
    if (!existsSync(nextDir)) {
      try {
        renameSync(legacyDir, nextDir);
        return;
      } catch {
        try {
          cpSync(legacyDir, nextDir, {
            recursive: true,
            force: false,
            errorOnExist: false,
            filter: (src) => !basename(src).startsWith("Singleton"),
          });
          return;
        } catch {
          // Last-resort zero-data-loss guarantee: keep existing Electron userData path intact.
          app.setPath("userData", legacyDir);
          return;
        }
      }
    }
    const keyItems = ["desktop-prefs.json", "Local Storage", "Session Storage", "Partitions", "Preferences"];
    const nextHasData = keyItems.some((item) => existsSync(join(nextDir, item)));
    if (!nextHasData) {
      for (const item of keyItems) {
        const src = join(legacyDir, item);
        const dst = join(nextDir, item);
        if (existsSync(src) && !existsSync(dst)) {
          try {
            cpSync(src, dst, { recursive: true, force: false, errorOnExist: false });
          } catch {
            /* ignore locked file */
          }
        }
      }
    }
  } catch {
    /* never block startup */
  }
}

// Unify app identity to Cosmic Factory while preserving legacy Electron userData seamlessly.
app.setName("Cosmic Factory");
migrateLegacyUserData();
if (process.platform === "win32") {
  app.setAppUserModelId("ai.cosmic.vllm");
}
if (process.platform === "linux") {
  app.commandLine.appendSwitch("ozone-platform-hint", "auto");
  app.commandLine.appendSwitch("enable-font-antialiasing");
}
// On Windows & Linux workstations, disabling Electron GPU compositing prevents
// CUDA inference (V100/3080/4070/4090/5090 high-VRAM allocations) from crashing
// Chromium's GPU process into a permanent black window. Set COSMICVLLM_ENABLE_GPU_UI=1 to opt out.
const USE_SOFTWARE_UI = (process.platform === "win32" || process.platform === "linux") && process.env.COSMICVLLM_ENABLE_GPU_UI !== "1";
if (USE_SOFTWARE_UI) {
  app.disableHardwareAcceleration();
  app.commandLine.appendSwitch("js-flags", "--max-old-space-size=384");
  app.commandLine.appendSwitch("disable-gpu-shader-disk-cache");
}

// Single-instance guard: double-clicking the desktop shortcut focuses the open window
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
}

let splashWindow: BrowserWindow | null = null;
let mainWindow: BrowserWindow | null = null;
let loginWindow: BrowserWindow | null = null;
let loginAuthSessionHooked = false;
let tray: Tray | null = null;
let backend: ChildProcess | null = null;
let activeGatewayPort = DEFAULT_GATEWAY_PORT;
let lastBootstrapError = "";
let activeLogFile = "";
let isQuitting = false;

interface DesktopPrefs {
  closeToTray: boolean;
  autoStart: boolean;
}

let desktopPrefs: DesktopPrefs = {
  closeToTray: true,
  autoStart: false,
};

let trayStatus: { modelName: string; status: string; tunnelConnected: boolean } = {
  modelName: "",
  status: "idle",
  tunnelConnected: false,
};

function getDesktopPrefsPath(): string {
  return join(app.getPath("userData"), "desktop-prefs.json");
}

function loadDesktopPrefs(): DesktopPrefs {
  try {
    const p = getDesktopPrefsPath();
    if (existsSync(p)) {
      const parsed = JSON.parse(readFileSync(p, "utf-8")) as Partial<DesktopPrefs>;
      desktopPrefs = {
        closeToTray: parsed.closeToTray !== undefined ? Boolean(parsed.closeToTray) : true,
        autoStart: Boolean(parsed.autoStart),
      };
    }
  } catch {
    /* keep defaults */
  }
  return desktopPrefs;
}

function saveDesktopPrefs(next: DesktopPrefs): void {
  desktopPrefs = {
    closeToTray: Boolean(next.closeToTray),
    autoStart: Boolean(next.autoStart),
  };
  try {
    const p = getDesktopPrefsPath();
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(p, JSON.stringify(desktopPrefs, null, 2), "utf-8");
  } catch {
    /* noop */
  }
}

function applyAutoStart(enabled: boolean): void {
  try {
    if (process.platform === "darwin" || process.platform === "win32") {
      app.setLoginItemSettings({
        openAtLogin: enabled,
        args: ["--hidden"],
      });
    } else if (process.platform === "linux") {
      const autoDir = join(app.getPath("home"), ".config", "autostart");
      const desktopFile = join(autoDir, "cosmic-vllm.desktop");
      if (enabled) {
        mkdirSync(autoDir, { recursive: true });
        const execPath = process.env.APPIMAGE || process.execPath;
        const entry = [
          "[Desktop Entry]",
          "Type=Application",
          "Version=1.0",
          "Name=Cosmic Factory",
          "Name[zh_CN]=奇点工厂",
          "Comment=Cosmic Factory Local AI Workstation",
          `Exec="${execPath}" --hidden`,
          "Icon=cosmic-vllm",
          "Terminal=false",
          "Categories=Development;Science;",
          "X-GNOME-Autostart-enabled=true",
          "",
        ].join("\n");
        writeFileSync(desktopFile, entry, "utf-8");
      } else if (existsSync(desktopFile)) {
        unlinkSync(desktopFile);
      }
    }
  } catch {
    /* ignore OS permission errors in unpackaged dev sessions */
  }
}

function showMainWindow(): void {
  if (!mainWindow || mainWindow.isDestroyed()) {
    if (activeGatewayPort) createWindow(activeGatewayPort);
    return;
  }
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
  refreshTrayMenu();
}

function hideMainWindow(): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.hide();
  }
  refreshTrayMenu();
}

function resolveTrayIcon(): Electron.NativeImage {
  const candidates = [
    join(__dirname, "..", "renderer", "cosmic-logo.png"),
    join(__dirname, "..", "..", "public", "cosmic-logo.png"),
    join(__dirname, "..", "..", "build", "icon.png"),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      const img = nativeImage.createFromPath(p);
      if (!img.isEmpty()) {
        const size = process.platform === "darwin" ? 18 : 24;
        return img.resize({ width: size, height: size, quality: "best" });
      }
    }
  }
  return nativeImage.createEmpty();
}

function refreshTrayMenu(): void {
  if (!tray) return;
  const visible = Boolean(mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible());
  const statusText =
    trayStatus.status === "ready" && trayStatus.modelName
      ? `运行中：${trayStatus.modelName}`
      : trayStatus.status === "loading"
        ? "模型加载中…"
        : "待机 · 本地网关在线";
  const tunnelSuffix = trayStatus.tunnelConnected ? " · 穿透在线" : "";
  tray.setToolTip(`${factoryName()} v${APP_VERSION} · ${statusText}${tunnelSuffix}`);

  const menu = Menu.buildFromTemplate([
    { label: `${factoryName()} v${APP_VERSION}`, enabled: false },
    { label: `${statusText}${tunnelSuffix}`, enabled: false },
    { type: "separator" },
    {
      label: visible ? "隐藏到后台托盘" : "打开主窗口",
      click: () => {
        if (visible) hideMainWindow();
        else showMainWindow();
      },
    },
    {
      label: "关闭窗口后后台运行（不断网）",
      type: "checkbox",
      checked: desktopPrefs.closeToTray,
      click: (item) => {
        saveDesktopPrefs({ ...desktopPrefs, closeToTray: item.checked });
        mainWindow?.webContents.send("cosmic:desktop-prefs-changed", { ...desktopPrefs, supported: true });
        refreshTrayMenu();
      },
    },
    {
      label: "开机自动启动",
      type: "checkbox",
      checked: desktopPrefs.autoStart,
      click: (item) => {
        saveDesktopPrefs({ ...desktopPrefs, autoStart: item.checked });
        applyAutoStart(item.checked);
        mainWindow?.webContents.send("cosmic:desktop-prefs-changed", { ...desktopPrefs, supported: true });
        refreshTrayMenu();
      },
    },
    {
      label: "检查更新…",
      click: () => {
        showMainWindow();
        mainWindow?.webContents.send("cosmic:navigate", { tab: "profile", action: "check-update" });
      },
    },
    { type: "separator" },
    {
      label: "彻底退出 奇点工厂",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
}

function createTray(): void {
  if (tray) return;
  try {
    tray = new Tray(resolveTrayIcon());
    tray.on("click", () => {
      if (process.platform !== "darwin") {
        if (mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible()) {
          mainWindow.focus();
        } else {
          showMainWindow();
        }
      }
    });
    tray.on("double-click", () => showMainWindow());
    refreshTrayMenu();
  } catch {
    tray = null;
  }
}

function openExternalSafe(url: string): void {
  try {
    const parsed = new URL(url);
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password) return;
    const href = parsed.href;
    if (process.platform === "linux") {
      // On Linux (especially Ubuntu Snap Firefox/Chromium), Electron's shell.openExternal
      // inherits LD_LIBRARY_PATH / GIO_EXTRA_MODULES and resolves its Promise even when
      // the spawned browser immediately crashes. Always launch /usr/bin/xdg-open with a
      // sanitized environment first, falling back to shell.openExternal only if spawn fails.
      const cleanEnv = { ...process.env };
      delete cleanEnv.LD_LIBRARY_PATH;
      delete cleanEnv.LD_PRELOAD;
      delete cleanEnv.PYTHONHOME;
      delete cleanEnv.PYTHONPATH;
      delete cleanEnv.APPDIR;
      delete cleanEnv.APPIMAGE;
      delete cleanEnv.GIO_EXTRA_MODULES;
      delete cleanEnv.GTK_PATH;
      delete cleanEnv.QT_PLUGIN_PATH;
      try {
        if (existsSync("/usr/bin/xdg-open")) {
          const child = spawn("/usr/bin/xdg-open", [href], {
            env: cleanEnv,
            detached: true,
            stdio: "ignore",
          });
          child.on("error", () => {
            void shell.openExternal(href).catch(() => {});
          });
          child.unref();
          return;
        }
      } catch {
        /* fallback below */
      }
    }
    void shell.openExternal(href).catch(() => {});
  } catch {
    /* ignore malformed url */
  }
}

const ALLOWED_OAUTH_POPUP_HOSTS = new Set([
  "cosmicagi.cn",
  "cosmicagi.online",
  "xn--api-o99fw79b.com",
  "cosmicapi.online",
  "cosmicapi.cn",
  "open.weixin.qq.com",
  "github.com",
  "api.github.com",
]);

function closeLoginWindow(): void {
  if (loginWindow && !loginWindow.isDestroyed()) {
    loginWindow.close();
  }
  loginWindow = null;
}

function openLoginWindow(targetUrl: string): void {
  const cleanUa = (app.userAgentFallback || "")
    .replace(/\s*Electron\/\S+/g, "")
    .replace(/\s*Cosmic[^/\s]*\/\S+/g, "")
    .trim();

  if (loginWindow && !loginWindow.isDestroyed()) {
    if (loginWindow.isMinimized()) loginWindow.restore();
    loginWindow.show();
    loginWindow.focus();
    loginWindow.moveTop();
    void loginWindow.loadURL(targetUrl, cleanUa ? { userAgent: cleanUa } : undefined).catch(() => {});
    return;
  }

  const win = new BrowserWindow({
    width: 520,
    height: 740,
    minWidth: 420,
    minHeight: 560,
    parent: mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined,
    modal: false,
    show: true,
    center: true,
    title: "登录 Cosmic Factory",
    icon: resolveAppIcon(),
    autoHideMenuBar: true,
    backgroundColor: "#FFFFFF",
    webPreferences: {
      partition: "persist:cosmic-auth",
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  loginWindow = win;

  win.show();
  win.focus();
  win.moveTop();
  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      win.show();
      win.focus();
      win.moveTop();
    }
  });

  if (!loginAuthSessionHooked) {
    loginAuthSessionHooked = true;
    win.webContents.session.webRequest.onCompleted({ urls: ["http://127.0.0.1/*"] }, (details) => {
      if (
        loginWindow &&
        !loginWindow.isDestroyed() &&
        details.webContentsId === loginWindow.webContents.id &&
        details.url.startsWith(`http://127.0.0.1:${activeGatewayPort}/callback`) &&
        details.statusCode >= 200 &&
        details.statusCode < 400
      ) {
        const ref = loginWindow;
        setTimeout(() => {
          if (ref && !ref.isDestroyed()) ref.close();
          showMainWindow();
        }, 650);
      }
    });
  }

  win.webContents.setWindowOpenHandler(({ url }) => {
    try {
      const parsed = new URL(url);
      if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password) {
        return { action: "deny" };
      }
      const isPolicyPage = /^\/(terms|privacy)\b/i.test(parsed.pathname);
      if (ALLOWED_OAUTH_POPUP_HOSTS.has(parsed.hostname) && !isPolicyPage) {
        return {
          action: "allow",
          overrideBrowserWindowOptions: {
            width: 520,
            height: 700,
            parent: !win.isDestroyed() ? win : undefined,
            autoHideMenuBar: true,
            backgroundColor: "#FFFFFF",
            webPreferences: {
              partition: "persist:cosmic-auth",
              contextIsolation: true,
              nodeIntegration: false,
              sandbox: true,
            },
          },
        };
      }
      // Google OAuth (accounts.google.com) and external links open in system browser
      openExternalSafe(parsed.href);
    } catch {
      /* ignore malformed popup URL */
    }
    return { action: "deny" };
  });

  win.webContents.on("did-fail-load", (_event, errorCode, errorDescription, validatedURL, isMainFrame) => {
    // Ignore ERR_ABORTED (-3) caused by normal OAuth JS/HTTP redirects
    if (!isMainFrame || errorCode === -3 || win.isDestroyed()) return;
    if (validatedURL.startsWith("data:")) return;
    const safeDesc = String(errorDescription || `Error ${errorCode}`).replace(/[<>&"]/g, "");
    const fallbackHtml = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>登录页面加载失败</title>
<body style="margin:0;display:grid;place-items:center;min-height:100vh;padding:28px;background:#faf9f5;color:#191815;font:14px/1.6 -apple-system,PingFang SC,Microsoft YaHei UI,sans-serif;text-align:center;">
<div style="max-width:360px">
  <h2 style="margin:0 0 8px;font-size:19px">无法加载登录页面</h2>
  <p style="margin:0 0 18px;color:#666259">请检查网络或代理设置后重试，也可以返回奇点工厂主窗口点击「在默认浏览器中打开」。</p>
  <p style="margin:0 0 18px;font-size:12px;color:#9b352a;font-family:monospace">${safeDesc}</p>
  <button onclick="location.href=${JSON.stringify(targetUrl)}" style="padding:10px 22px;border:0;border-radius:999px;background:#191815;color:#fff;font-size:14px;cursor:pointer">重试加载</button>
</div></body></html>`;
    void win.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(fallbackHtml)}`).catch(() => {});
  });

  win.on("closed", () => {
    if (loginWindow === win) loginWindow = null;
  });

  void win.loadURL(targetUrl, cleanUa ? { userAgent: cleanUa } : undefined).catch(() => {});
}

function registerDesktopIpc(): void {
  ipcMain.handle("cosmic:open-external", async (_event, url: string) => {
    openExternalSafe(url);
  });

  ipcMain.handle("cosmic:open-login", async (event, url: string, mode?: "window" | "external") => {
    const frame = event.senderFrame;
    const trusted = () => !!frame && !!mainWindow && !mainWindow.isDestroyed() &&
      event.sender === mainWindow.webContents && frame === mainWindow.webContents.mainFrame;
    const target = await authorizeDesktopLogin(url, activeGatewayPort, trusted);
    if (mode === "external") {
      if (process.platform === "linux") {
        openExternalSafe(target);
      } else {
        await shell.openExternal(target);
      }
      return;
    }
    openLoginWindow(target);
  });

  ipcMain.removeHandler("cosmic:close-login-window");
  ipcMain.handle("cosmic:close-login-window", () => {
    closeLoginWindow();
  });

  ipcMain.removeHandler("cosmic:get-desktop-prefs");
  ipcMain.handle("cosmic:get-desktop-prefs", () => ({
    ...desktopPrefs,
    supported: true,
  }));

  ipcMain.removeHandler("cosmic:set-desktop-prefs");
  ipcMain.handle("cosmic:set-desktop-prefs", (_event, patch: Partial<DesktopPrefs>) => {
    const next: DesktopPrefs = {
      closeToTray: patch?.closeToTray !== undefined ? Boolean(patch.closeToTray) : desktopPrefs.closeToTray,
      autoStart: patch?.autoStart !== undefined ? Boolean(patch.autoStart) : desktopPrefs.autoStart,
    };
    const autoChanged = next.autoStart !== desktopPrefs.autoStart;
    saveDesktopPrefs(next);
    if (autoChanged) applyAutoStart(next.autoStart);
    refreshTrayMenu();
    return { ...desktopPrefs, supported: true };
  });

  ipcMain.removeAllListeners("cosmic:update-tray-status");
  ipcMain.on("cosmic:update-tray-status", (_event, info: { modelName?: string; status?: string; tunnelConnected?: boolean }) => {
    trayStatus = {
      modelName: String(info?.modelName || ""),
      status: String(info?.status || "idle"),
      tunnelConnected: Boolean(info?.tunnelConnected),
    };
    refreshTrayMenu();
  });

  ipcMain.removeAllListeners("cosmic:hide-to-tray");
  ipcMain.on("cosmic:hide-to-tray", () => hideMainWindow());

  ipcMain.removeAllListeners("cosmic:quit-app");
  ipcMain.on("cosmic:quit-app", () => {
    isQuitting = true;
    app.quit();
  });

  ipcMain.removeHandler("cosmic:open-update-installer");
  ipcMain.handle("cosmic:open-update-installer", async (_event, filePath: string) => {
    try {
      const target = resolve(String(filePath || ""));
      const allowedRoots = [
        resolve(join(app.getPath("home"), ".cosmicvllm", "updates")),
        resolve(join(findProjectRoot(), "var", "updates")),
      ];
      if (process.env.COSMICVLLM_DATA_DIR) {
        allowedRoots.push(resolve(join(process.env.COSMICVLLM_DATA_DIR, "updates")));
      }
      const allowed = allowedRoots.includes(dirname(target));
      if (!allowed || !existsSync(target) || !lstatSync(target).isFile()) {
        return { ok: false, error: "更新包路径校验未通过或文件不存在" };
      }

      const lower = target.toLowerCase();
      const status = await fetch(`http://127.0.0.1:${activeGatewayPort}/api/app/update-status`, {
        headers: { "Sec-Cosmic-Desktop": desktopHeader },
        redirect: "error",
        signal: AbortSignal.timeout(5000),
      });
      if (!status.ok) throw new Error("无法复核下载状态");
      const verified = await status.json() as {
        status: string; file_path: string; sha256: string; sha256_verified: boolean;
      };
      if (verified.status !== "ready" || verified.sha256_verified !== true || typeof verified.sha256 !== "string"
          || resolve(verified.file_path) !== target) throw new Error("当前安装包未通过服务端验证");
      await verifyFile(target, verified.sha256);

      if (process.platform === "win32" && lower.endsWith(".exe")) {
        await verifyWindowsPublisher(target);
        const error = await shell.openPath(target);
        if (error) throw new Error(error);
        return { ok: true, mode: "external-open" };
      }

      if (process.platform === "darwin" && lower.endsWith(".dmg")) {
        let appBundle: string | null = null;
        let cur = resolve(process.execPath);
        for (let i = 0; i < 8; i += 1) {
          if (cur.endsWith(".app")) {
            appBundle = cur;
            break;
          }
          const parent = dirname(cur);
          if (parent === cur) break;
          cur = parent;
        }
        if (appBundle && app.isPackaged) {
          const requirement = await verifyMacPublisher(target, appBundle);
          const helperScript = `
set -eu
PATH=/usr/bin:/bin:/usr/sbin:/sbin
PID="$1"
DMG="$2"
APP="$3"
REQ="$4"
EXPECTED="$5"
MNT="$(mktemp -d /tmp/cosmic-update.XXXXXXXX)"
cleanup() {
  hdiutil detach "$MNT" >/dev/null 2>&1 || true
  rmdir "$MNT" 2>/dev/null || true
}
trap cleanup EXIT
[ "$(shasum -a 256 "$DMG" | cut -d ' ' -f1)" = "$EXPECTED" ] || exit 4
hdiutil attach "$DMG" -mountpoint "$MNT" -noautoopen -nobrowse -readonly >/dev/null
if [ -d "$MNT/Cosmic Factory.app" ] && [ ! -L "$MNT/Cosmic Factory.app" ]; then
  SRC="$MNT/Cosmic Factory.app"
elif [ -d "$MNT/Cosmic vLLM.app" ] && [ ! -L "$MNT/Cosmic vLLM.app" ]; then
  SRC="$MNT/Cosmic vLLM.app"
else
  exit 2
fi
codesign --verify --strict --deep -R "$REQ" "$SRC"
spctl --assess --type execute "$SRC"
i=0
while kill -0 "$PID" 2>/dev/null && [ "$i" -lt 80 ]; do sleep 0.25; i=$((i+1)); done
if kill -0 "$PID" 2>/dev/null; then exit 5; fi
STAGE="$(mktemp -d "$(dirname "$APP")/.cosmic-stage.XXXXXXXX")"
NEW_APP="$STAGE/new.app"
BAK_APP="$STAGE/old.app"
ditto "$SRC" "$NEW_APP"
codesign --verify --deep --strict -R "$REQ" "$NEW_APP"
mv "$APP" "$BAK_APP"
if ! mv "$NEW_APP" "$APP"; then
  mv "$BAK_APP" "$APP"
  exit 3
fi
if ! open -n "$APP"; then
  mv "$APP" "$NEW_APP"
  mv "$BAK_APP" "$APP"
  exit 6
fi
rm -rf "$BAK_APP"
rmdir "$STAGE"
`;
          isQuitting = true;
          stopBackend();
          app.releaseSingleInstanceLock();
          const child = spawn("/bin/sh", ["-c", helperScript, "cosmicvllm-updater", String(process.pid), target, appBundle, requirement + ' and (identifier "ai.cosmic.factory" or identifier "ai.cosmic.vllm")', verified.sha256], {
            detached: true,
            stdio: "ignore",
          });
          child.unref();
          setTimeout(() => app.quit(), 250);
          return { ok: true, mode: "inplace-relaunch" };
        }
      }

      // 3. Linux: AppImage atomic replace + relaunch, or .deb elevated pkexec install + relaunch
      if (process.platform === "linux") {
        const appImagePath = (process.env.APPIMAGE || "").trim();
        if (lower.endsWith(".appimage") && appImagePath && existsSync(appImagePath)) {
          chmodSync(target, 0o755);
          const stagedTmp = `${appImagePath}.cosmic-new`;
          copyFileSync(target, stagedTmp);
          chmodSync(stagedTmp, 0o755);
          renameSync(stagedTmp, appImagePath);
          isQuitting = true;
          stopBackend();
          app.releaseSingleInstanceLock();
          const child = spawn(appImagePath, [], {
            detached: true,
            stdio: "ignore",
            env: { ...process.env, APPIMAGE: appImagePath },
          });
          child.unref();
          setTimeout(() => app.quit(), 250);
          return { ok: true, mode: "inplace-relaunch" };
        }
        if (lower.endsWith(".deb")) {
          const checkPkexec = spawnSync("which", ["pkexec"], { encoding: "utf-8" });
          if (checkPkexec.status === 0) {
            const pkCode = await new Promise<number | null>((resolveCode) => {
              try {
                const proc = spawn("pkexec", ["apt-get", "install", "-y", target], {
                  stdio: "ignore",
                });
                proc.on("error", () => resolveCode(-1));
                proc.on("close", (code) => resolveCode(code));
              } catch {
                resolveCode(-1);
              }
            });
            if (pkCode === 0) {
              isQuitting = true;
              stopBackend();
              app.releaseSingleInstanceLock();
              app.relaunch();
              app.quit();
              return { ok: true, mode: "inplace-relaunch" };
            }
            if (pkCode === 126) {
              return { ok: false, error: "已取消系统授权，更新未安装。" };
            }
          }
        }
      }

      if (process.platform !== "linux" || !lower.endsWith(".deb")) throw new Error("更新文件与本机平台不匹配");
      const errMsg = await shell.openPath(target);
      if (errMsg) {
        return {
          ok: false,
          error: `${errMsg}。你也可以在终端执行：sudo apt-get install -y "${target}"`,
        };
      }
      return { ok: true, mode: "external-open" };
    } catch (e) {
      return { ok: false, error: e instanceof Error ? e.message : String(e) };
    }
  });
}

function resolveAppIcon(): string | undefined {
  const iconFile = process.platform === "win32" ? "icon.ico" : "icon.png";
  const iconPath = join(__dirname, "..", "..", "build", iconFile);
  const fallbackIconPath = join(__dirname, "..", "..", "build", "icon.png");
  return existsSync(iconPath) ? iconPath : existsSync(fallbackIconPath) ? fallbackIconPath : undefined;
}

function loadSplashLogoDataUri(): string {
  const candidates = [
    join(__dirname, "..", "renderer", "cosmic-logo.png"),
    join(__dirname, "..", "..", "public", "cosmic-logo.png"),
    join(__dirname, "..", "..", "build", "icon.png"),
  ];
  for (const p of candidates) {
    try {
      if (existsSync(p)) {
        return `data:image/png;base64,${readFileSync(p).toString("base64")}`;
      }
    } catch {
      /* noop */
    }
  }
  return "";
}

function createSplashWindow(): void {
  if (splashWindow && !splashWindow.isDestroyed()) return;
  const logoSrc = loadSplashLogoDataUri();
  const html = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: transparent;
    font-family: "Inter", -apple-system, "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif;
    user-select: none; -webkit-app-region: drag;
  }
  .card {
    width: 100%; height: 100%;
    border-radius: 24px;
    background: #F5F5F7;
    border: 1px solid rgba(0, 0, 0, 0.08);
    box-shadow: 0 22px 54px rgba(0, 0, 0, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.96);
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 15px;
    padding: 32px 38px; color: #1D1D1F;
  }
  .logo {
    width: 68px; height: 68px; border-radius: 16px;
    display: block; object-fit: cover;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.15);
  }
  .title-row { display: flex; align-items: baseline; gap: 8px; }
  .title {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Segoe UI Variable Display", "Microsoft YaHei UI", system-ui, sans-serif;
    font-size: 23px; font-weight: 600; letter-spacing: -0.03em; color: #1D1D1F;
  }
  .ver {
    font-family: "SF Mono", "JetBrains Mono", ui-monospace, monospace;
    font-size: 11px; font-weight: 500; color: #6E6E73;
    background: rgba(0, 0, 0, 0.045); border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 999px; padding: 2px 8px;
  }
  .status { font-size: 12.5px; color: #6E6E73; text-align: center; min-height: 18px; }
  .bar { width: 100%; height: 3px; border-radius: 999px; background: rgba(0, 0, 0, 0.10); overflow: hidden; margin-top: 4px; }
  .bar > div {
    width: 36%; height: 100%; border-radius: 999px;
    background: #C96442;
    animation: slide 1.5s cubic-bezier(0.4, 0, 0.2, 1) infinite;
  }
  @keyframes slide {
    0% { transform: translateX(-115%); }
    100% { transform: translateX(300%); }
  }
</style>
</head>
<body>
  <div class="card">
    ${logoSrc ? `<img class="logo" src="${logoSrc}" alt="奇点工厂" />` : ""}
    <div class="title-row">
      <span class="title">${factoryName()}</span>
      <span class="ver">v${APP_VERSION}</span>
    </div>
    <div id="st" class="status">正在启动本地推理服务…</div>
    <div class="bar"><div></div></div>
  </div>
</body>
</html>`;

  splashWindow = new BrowserWindow({
    width: 420,
    height: 256,
    frame: false,
    transparent: process.platform === "darwin",
    resizable: false,
    movable: true,
    center: true,
    show: false,
    backgroundColor: process.platform === "darwin" ? "#00000000" : "#F5F5F7",
    icon: resolveAppIcon(),
    skipTaskbar: false,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  splashWindow.once("ready-to-show", () => splashWindow?.show());
  void splashWindow.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(html)}`);
}

function updateSplashStatus(msg: string): void {
  if (!splashWindow || splashWindow.isDestroyed()) return;
  void splashWindow.webContents
    .executeJavaScript(`var el=document.getElementById("st"); if(el) el.textContent=${JSON.stringify(msg)};`)
    .catch(() => {});
}

function closeSplashWindow(): void {
  if (splashWindow && !splashWindow.isDestroyed()) {
    splashWindow.close();
  }
  splashWindow = null;
}

function buildBackendEnv(isolatedBundled: boolean, pythonCmd?: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    COSMICVLLM_DESKTOP_LAUNCH_ID: launchId,
    COSMICVLLM_DESKTOP_HEADER: desktopHeader,
    PYTHONUNBUFFERED: "1",
    PYTHONUTF8: "1",
    PYTHONIOENCODING: "utf-8",
    PYTHONDONTWRITEBYTECODE: "1",
    COSMICVLLM_EDITION:
      process.env.COSMICVLLM_EDITION ||
      (process.platform === "darwin" ? "macos" : process.platform === "linux" ? "linux" : "windows"),
  };
  if (isolatedBundled) {
    env.PYTHONNOUSERSITE = "1";
    delete env.PYTHONHOME;
    delete env.PYTHONPATH;
    if (pythonCmd) {
      const pyDir = dirname(pythonCmd);
      if (process.platform === "win32") {
        const extraPaths = [pyDir, join(pyDir, "DLLs"), join(pyDir, "Scripts"), join(pyDir, "Library", "bin")].filter((p) =>
          existsSync(p),
        );
        const curPath = env.PATH || env.Path || "";
        env.PATH = [...extraPaths, curPath].filter(Boolean).join(delimiter);
      } else {
        const libDir = join(dirname(pyDir), "lib");
        if (existsSync(libDir)) {
          if (process.platform === "darwin") {
            const curDyld = env.DYLD_LIBRARY_PATH || "";
            env.DYLD_LIBRARY_PATH = curDyld ? `${libDir}:${curDyld}` : libDir;
          } else {
            const curLd = env.LD_LIBRARY_PATH || "";
            env.LD_LIBRARY_PATH = curLd ? `${libDir}:${curLd}` : libDir;
          }
        }
      }
    }
  }
  if (app.isPackaged) {
    if (!env.COSMICVLLM_DATA_DIR) {
      env.COSMICVLLM_DATA_DIR = join(app.getPath("home"), ".cosmicvllm");
    }
    if (!env.COSMICVLLM_UI_DIR) {
      env.COSMICVLLM_UI_DIR = join(process.resourcesPath, "backend", "desktop", "dist", "renderer");
    }
    if (process.platform === "darwin" && !env.COSMIC_LLAMACPP_BIN) {
      const metalBin = join(process.resourcesPath, "metal-core", "llama-server");
      if (existsSync(metalBin)) {
        env.COSMIC_LLAMACPP_BIN = metalBin;
      }
    }
  }
  return env;
}

function findProjectRoot(): string {
  let current = resolve(__dirname);
  for (let i = 0; i < 6; i += 1) {
    if (existsSync(join(current, "cosmicvllm", "__main__.py"))) {
      return current;
    }
    const parent = dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return resolve(__dirname, "..", "..");
}

function findBundledPython(): string | null {
  if (!app.isPackaged) return null;
  const candidate =
    process.platform === "win32"
      ? join(process.resourcesPath, "py-runtime", "python.exe")
      : join(process.resourcesPath, "py-runtime", "bin", "python3");
  return existsSync(candidate) ? candidate : null;
}

function scanCommonWindowsPythons(): string[] {
  const found: string[] = [];
  const roots = [
    join(process.env.LOCALAPPDATA || "", "Programs", "Python"),
    join(process.env.LOCALAPPDATA || "", "Python"),
    "C:\\Python313",
    "C:\\Python312",
    "C:\\Python311",
    "C:\\Python310",
    join(app.getPath("home"), "miniconda3"),
    join(app.getPath("home"), "anaconda3"),
    join(app.getPath("home"), "AppData", "Local", "miniconda3"),
    join(app.getPath("home"), "AppData", "Local", "anaconda3"),
  ];
  for (const dir of roots) {
    if (!dir || !existsSync(dir)) continue;
    const direct = join(dir, "python.exe");
    if (existsSync(direct)) {
      found.push(direct);
      continue;
    }
    for (const ver of ["Python313", "Python312", "Python311", "Python310", "pythoncore-3.12-64", "pythoncore-3.13-64", "pythoncore-3.14-64"]) {
      const sub = join(dir, ver, "python.exe");
      if (existsSync(sub)) found.push(sub);
    }
  }
  return found;
}

function isWindowsStoreStub(command: string): boolean {
  if (process.platform !== "win32") return false;
  if (command.toLowerCase().includes("windowsapps")) return true;
  if (command.includes("\\") || command.includes("/")) return false;
  try {
    const w = spawnSync("where.exe", [command], { windowsHide: true, timeout: 4000, encoding: "utf-8" });
    const lines = (w.stdout || "")
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    return lines.length > 0 && lines.every((p) => p.toLowerCase().includes("windowsapps"));
  } catch {
    return false;
  }
}

function commandExists(command: string, args: string[], isolatedBundled = false): boolean {
  if (!isolatedBundled && isWindowsStoreStub(command)) return false;
  // Retry once on cold Windows Defender scan timeouts (first launch of newly extracted python.exe)
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const res = spawnSync(command, [...args, "--version"], {
        windowsHide: true,
        timeout: isolatedBundled ? 25000 : 12000,
        encoding: "utf-8",
        env: isolatedBundled ? buildBackendEnv(true, command) : process.env,
      });
      if (!res.error && res.status === 0) {
        const out = `${res.stdout || ""} ${res.stderr || ""}`;
        return /Python\s+3\.(1[0-9]|[2-9]\d)/i.test(out);
      }
      const errCode = (res.error as NodeJS.ErrnoException | undefined)?.code;
      if (errCode !== "ETIMEDOUT" && res.signal !== "SIGTERM") {
        return false;
      }
    } catch {
      return false;
    }
  }
  return false;
}

interface PythonCandidate {
  command: string;
  args: string[];
  bundled?: boolean;
}

function pythonCandidates(): PythonCandidate[] {
  const override = process.env.COSMICVLLM_PYTHON || process.env.PYTHON;
  const isWin = process.platform === "win32";
  const out: PythonCandidate[] = [];
  if (override) out.push({ command: override, args: [] });

  // 1. Self-contained bundled Python 3.12 runtime (works on blank Windows/Linux with zero system Python!)
  const bundled = findBundledPython();
  if (bundled) out.push({ command: bundled, args: [], bundled: true });

  const root = findProjectRoot();
  const venv = isWin
    ? join(root, ".venv", "Scripts", "python.exe")
    : join(root, ".venv", "bin", "python");
  if (existsSync(venv)) out.push({ command: venv, args: [] });

  const userVenvDir = join(app.getPath("userData"), "py-venv");
  const userVenvPy = isWin ? join(userVenvDir, "Scripts", "python.exe") : join(userVenvDir, "bin", "python");
  if (existsSync(userVenvPy)) out.push({ command: userVenvPy, args: [] });

  if (isWin) {
    for (const p of scanCommonWindowsPythons()) {
      out.push({ command: p, args: [] });
    }
    out.push({ command: "python", args: [] }, { command: "py", args: ["-3"] });
  } else {
    out.push({ command: "python3", args: [] }, { command: "python", args: [] });
  }
  return out;
}

function bootstrapManagedVenv(): string | null {
  const isWin = process.platform === "win32";
  const venvDir = join(app.getPath("userData"), "py-venv");
  const venvPy = isWin ? join(venvDir, "Scripts", "python.exe") : join(venvDir, "bin", "python");
  mkdirSync(dirname(venvDir), { recursive: true });
  try {
    const st = lstatSync(venvDir);
    if (st.isSymbolicLink() && !existsSync(venvDir)) {
      unlinkSync(venvDir);
    }
  } catch {
    // venvDir does not exist yet
  }
  const bases = isWin
    ? [
        ...scanCommonWindowsPythons().map((cmd) => ({ cmd, args: [] as string[] })),
        { cmd: "python", args: [] },
        { cmd: "py", args: ["-3"] },
      ]
    : [{ cmd: "python3", args: [] }, { cmd: "python", args: [] }];
  const deps = ["fastapi", "uvicorn", "httpx", "pydantic"];
  const reasons: string[] = [];

  for (const b of bases) {
    if (!commandExists(b.cmd, b.args)) continue;

    if (!existsSync(venvPy)) {
      const mk = spawnSync(b.cmd, [...b.args, "-m", "venv", venvDir], { windowsHide: true, timeout: 60000, encoding: "utf-8" });
      if (mk.status !== 0 || !existsSync(venvPy)) {
        reasons.push(`python-venv: ${(mk.stderr || mk.stdout || `exit=${mk.status}`).trim().slice(0, 160)}`);
        const uv = spawnSync("uv", ["venv", "--python", b.cmd, venvDir], { windowsHide: true, timeout: 60000, encoding: "utf-8" });
        if (uv.status !== 0 || !existsSync(venvPy)) {
          const virt = spawnSync("virtualenv", ["-p", b.cmd, venvDir], { windowsHide: true, timeout: 60000, encoding: "utf-8" });
          if (virt.status !== 0) {
            reasons.push("virtualenv unavailable");
          }
        }
      }
    }

    if (existsSync(venvPy)) {
      const mirror = spawnSync(
        venvPy,
        ["-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", ...deps],
        { windowsHide: true, timeout: 180000, encoding: "utf-8" },
      );
      if (mirror.status === 0) return venvPy;
      const official = spawnSync(
        venvPy,
        ["-m", "pip", "install", "--quiet", "--disable-pip-version-check", ...deps],
        { windowsHide: true, timeout: 180000, encoding: "utf-8" },
      );
      if (official.status === 0) return venvPy;
      reasons.push(`pip-in-venv: ${(official.stderr || official.stdout || `exit=${official.status}`).trim().slice(0, 160)}`);
    }

    if (!isWin) {
      const userBreak = spawnSync(
        b.cmd,
        [...b.args, "-m", "pip", "install", "--user", "--break-system-packages", "--quiet", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", ...deps],
        { windowsHide: true, timeout: 180000, encoding: "utf-8" },
      );
      if (userBreak.status === 0) return b.cmd;
      const userStd = spawnSync(
        b.cmd,
        [...b.args, "-m", "pip", "install", "--user", "--quiet", ...deps],
        { windowsHide: true, timeout: 180000, encoding: "utf-8" },
      );
      if (userStd.status === 0) return b.cmd;
    }
  }
  lastBootstrapError = reasons.join(" | ");
  return null;
}

async function isBackendAlive(port: number): Promise<boolean> {
  try {
    const response = await fetch(`http://127.0.0.1:${port}/api/health`, {
      signal: AbortSignal.timeout(1500), redirect: "error", cache: "no-store",
    });
    return response.ok && ownedGateway(await response.json(), APP_VERSION, launchId);
  } catch {
    return false;
  }
}

function canBindHost(port: number, host: string): Promise<boolean> {
  return new Promise((res) => {
    const srv = createServer();
    srv.unref();
    srv.once("error", () => res(false));
    srv.once("listening", () => {
      srv.close(() => res(true));
    });
    srv.listen({ port, host, exclusive: true });
  });
}

async function isTcpPortFree(port: number): Promise<boolean> {
  return canBindHost(port, "127.0.0.1");
}

function getBackendLogPath(env: NodeJS.ProcessEnv): string {
  const dataDir = env.COSMICVLLM_DATA_DIR || join(app.getPath("home"), ".cosmicvllm");
  mkdirSync(dataDir, { recursive: true });
  return join(dataDir, "backend.log");
}

function readBackendLogTail(env: NodeJS.ProcessEnv): string {
  try {
    const p = activeLogFile || getBackendLogPath(env);
    if (!existsSync(p)) return "";
    const lines = readFileSync(p, "utf-8").trim().split(/\r?\n/);
    return lines.slice(-16).join("\n");
  } catch {
    return "";
  }
}

function spawnBackendProcess(
  command: string,
  args: string[],
  cwd: string,
  env: NodeJS.ProcessEnv,
): ChildProcess {
  // NEVER use undrained stdio: "pipe" — Windows 4KB / Linux 64KB pipe buffers deadlock uvicorn!
  let logFd: number | null = null;
  const primaryLog = getBackendLogPath(env);
  try {
    logFd = openSync(primaryLog, "w");
    activeLogFile = primaryLog;
  } catch {
    try {
      const altLog = join(dirname(primaryLog), `backend-${process.pid}.log`);
      logFd = openSync(altLog, "w");
      activeLogFile = altLog;
    } catch {
      logFd = null;
    }
  }
  try {
    return spawn(command, args, {
      cwd,
      env,
      windowsHide: true,
      stdio: logFd !== null ? ["ignore", logFd, logFd] : "ignore",
    });
  } finally {
    if (logFd !== null) {
      try {
        closeSync(logFd);
      } catch {
        // ignore
      }
    }
  }
}

async function ensureBackend(preferredPort: number): Promise<number> {
  updateSplashStatus("正在检查本地超算网关端口...");
  const port = await chooseGatewayPort(preferredPort, isTcpPortFree);

  const cwd = IS_DEV ? findProjectRoot() : join(process.resourcesPath, "backend");
  const errors: string[] = [];
  let lastEnv = buildBackendEnv(false);

  for (const cand of pythonCandidates()) {
    const isolated = Boolean(cand.bundled);
    updateSplashStatus(isolated ? "正在校验内置 Python 3.12 运行时..." : `正在检测运行环境 (${cand.command})...`);
    if (!commandExists(cand.command, cand.args, isolated)) {
      errors.push(`${cand.bundled ? "bundled-python" : cand.command}: unavailable`);
      continue;
    }
    const env = buildBackendEnv(isolated, cand.command);
    lastEnv = env;
    updateSplashStatus(`正在启动 奇点工厂 网关 (端口 ${port})...`);
    let spawnErr: string | null = null;
    const child = spawnBackendProcess(
      cand.command,
      [...cand.args, "-B", "-m", "cosmicvllm", "serve", "--host", "127.0.0.1", "--port", String(port)],
      cwd,
      env,
    );
    child.on("error", (err) => {
      spawnErr = err.message;
    });
    backend = child;
    const deadline = Date.now() + 90_000;
    while (Date.now() < deadline) {
      if (spawnErr || child.exitCode !== null) break;
      if (await isBackendAlive(port)) {
        updateSplashStatus("超算工作台已就绪，正在打开主界面...");
        return port;
      }
      await new Promise((r) => setTimeout(r, 300));
    }
    errors.push(`${cand.bundled ? "bundled-python" : cand.command}: ${spawnErr ? `error=${spawnErr}` : `exit=${child.exitCode}`}`);
    stopBackend();
  }

  // Fallback for dev/unpackaged builds where bundled runtime isn't present
  updateSplashStatus("正在自动初始化备用 Python 虚拟环境...");
  const bootstrappedPy = bootstrapManagedVenv();
  if (bootstrappedPy) {
    const env = buildBackendEnv(false, bootstrappedPy);
    lastEnv = env;
    let spawnErr: string | null = null;
    const child = spawnBackendProcess(
      bootstrappedPy,
      ["-B", "-m", "cosmicvllm", "serve", "--host", "127.0.0.1", "--port", String(port)],
      cwd,
      env,
    );
    child.on("error", (err) => {
      spawnErr = err.message;
    });
    backend = child;
    const deadline = Date.now() + 90_000;
    while (Date.now() < deadline) {
      if (spawnErr || child.exitCode !== null) break;
      if (await isBackendAlive(port)) {
        updateSplashStatus("超算工作台已就绪，正在打开主界面...");
        return port;
      }
      await new Promise((r) => setTimeout(r, 300));
    }
    errors.push(`bootstrapped(${bootstrappedPy}): ${spawnErr ? `error=${spawnErr}` : `exit=${child.exitCode}`}`);
    stopBackend();
  }

  const logTail = readBackendLogTail(lastEnv);
  throw new Error(
    "未能启动奇点工厂 后端服务：\n" +
      errors.join("\n") +
      (lastBootstrapError ? `\n[${lastBootstrapError}]` : "") +
      (logTail ? `\n\n后端日志：\n${logTail}` : ""),
  );
}

function stopBackend(): void {
  const child = backend;
  backend = null;
  if (!child || !child.pid || child.exitCode !== null) return;
  if (process.platform === "win32") {
    const killer = spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { windowsHide: true, stdio: "ignore" });
    killer.on("error", () => {});
    return;
  }
  try {
    child.kill("SIGTERM");
  } catch {
    // ignore
  }
}

function createWindow(port: number): void {
  const isWin = process.platform === "win32";
  const isMac = process.platform === "darwin";
  mainWindow = new BrowserWindow({
    width: 1460,
    height: 920,
    minWidth: 960,
    minHeight: 640,
    show: false,
    backgroundColor: "#F5F5F7",
    title: `${factoryName()} v${APP_VERSION}`,
    icon: resolveAppIcon(),
    autoHideMenuBar: true,
    ...(isWin
      ? {
          titleBarStyle: "hidden" as const,
          titleBarOverlay: {
            color: "#00000000",
            symbolColor: "#1D1D1F",
            height: 48,
          },
        }
      : isMac
        ? { titleBarStyle: "hiddenInset" as const }
        : {}),
    webPreferences: {
      preload: join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      backgroundThrottling: true,
      spellcheck: false,
      additionalArguments: [
        `--cosmic-api=http://127.0.0.1:${port}`,
        `--cosmic-language=${app.getPreferredSystemLanguages()[0] || app.getLocale()}`,
        `--cosmic-software-ui=${USE_SOFTWARE_UI ? "1" : "0"}`,
      ],
    },
  });

  ipcMain.removeAllListeners("cosmic:set-theme");
  ipcMain.on("cosmic:set-theme", (_event, nextTheme: string) => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    const isLight = nextTheme !== "dark";
    mainWindow.setBackgroundColor(isLight ? "#F5F5F7" : "#0C0C0E");
    if (process.platform === "win32" && typeof mainWindow.setTitleBarOverlay === "function") {
      try {
        mainWindow.setTitleBarOverlay({
          color: "#00000000",
          symbolColor: isLight ? "#1D1D1F" : "#F5F5F7",
          height: 54,
        });
      } catch {
        // ignore if unsupported
      }
    }
  });

  mainWindow.webContents.on("before-input-event", (event, input) => {
    if (!(input.control || input.meta) || input.type !== "keyDown" || !mainWindow) return;
    if (input.key === "=" || input.key === "+") {
      event.preventDefault();
      mainWindow.webContents.setZoomFactor(Math.min(2.2, +(mainWindow.webContents.getZoomFactor() + 0.1).toFixed(2)));
    } else if (input.key === "-") {
      event.preventDefault();
      mainWindow.webContents.setZoomFactor(Math.max(0.65, +(mainWindow.webContents.getZoomFactor() - 0.1).toFixed(2)));
    } else if (input.key === "0") {
      event.preventDefault();
      mainWindow.webContents.setZoomFactor(1.0);
    }
  });

  mainWindow.once("ready-to-show", () => {
    closeSplashWindow();
    if (!START_HIDDEN) {
      mainWindow?.show();
    }
    refreshTrayMenu();
  });
  mainWindow.on("show", () => refreshTrayMenu());
  mainWindow.on("hide", () => refreshTrayMenu());
  mainWindow.on("close", (event) => {
    if (!isQuitting && desktopPrefs.closeToTray) {
      event.preventDefault();
      mainWindow?.hide();
      refreshTrayMenu();
    }
  });
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    // Wallet and plugin links may open normally. Desktop sign-in uses the
    // dedicated, flow-bound IPC above, including the old API path.
    try {
      const t = new URL(url);
      const login = (t.hostname === "cosmicagi.cn" && t.pathname.startsWith("/connect/desktop")) ||
        (["cosmicapi.online", "xn--api-o99fw79b.com", "cosmicapi.cn"].includes(t.hostname) &&
         (t.pathname === "/sign-in" || t.pathname.includes("/desktop-auth/")));
      if (!login && !t.username && !t.password && ["http:", "https:"].includes(t.protocol)) {
        openExternalSafe(t.href);
      }
    } catch { /* Malformed popup. */ }
    return { action: "deny" };
  });

  const current = mainWindow;
  // Only the trusted top-level app can mark an opaque file:// renderer as local.
  // Browser JS cannot attach a Sec-* request header.
  const uiEntry = pathToFileURL(join(__dirname, "..", "renderer", "index.html")).href;
  const devEntry = IS_DEV ? process.env.COSMICVLLM_DEV_SERVER : undefined;
  const gateway = `http://127.0.0.1:${port}`;
  current.webContents.on("will-navigate", (event, url) => {
    if (url.split(/[?#]/, 1)[0] !== uiEntry && !(devEntry && new URL(url).origin === new URL(devEntry).origin)) {
      event.preventDefault();
    }
  });
  current.webContents.session.webRequest.onBeforeSendHeaders({ urls: ["http://127.0.0.1/*"] }, (details, callback) => {
    const headers = details.requestHeaders;
    if (!current.isDestroyed() && details.webContentsId === current.webContents.id &&
        details.url.startsWith(gateway + "/") && details.frame === current.webContents.mainFrame &&
        details.frame.url.split(/[?#]/, 1)[0] === uiEntry) {
      headers["Sec-Cosmic-Desktop"] = desktopHeader;
    }
    callback({ requestHeaders: headers });
  });
  let lastRecovery = 0;
  current.webContents.on("render-process-gone", (_event, details) => {
    if (isQuitting || current.isDestroyed() || details.reason === "clean-exit") return;
    const now = Date.now();
    if (now - lastRecovery > 60000) {
      lastRecovery = now;
      current.webContents.reload();
      return;
    }
    void dialog.showMessageBox(current, {
      type: "error", title: factoryName(), message: "工作台显示进程意外退出",
      detail: "请检查系统可用内存和显存。重新打开界面不会重复提交加载请求。",
      buttons: ["重新打开界面", "关闭"], cancelId: 1,
    }).then(({ response }) => {
      if (current.isDestroyed()) return;
      if (response === 0) current.webContents.reload();
      else current.destroy();
    });
  });
  const devUrl = devEntry;
  if (devUrl) {
    void mainWindow.loadURL(devUrl);
  } else {
    void mainWindow.loadFile(join(__dirname, "..", "renderer", "index.html"));
  }
  mainWindow.on("closed", () => {
    closeLoginWindow();
    mainWindow = null;
    refreshTrayMenu();
  });
}

if (gotSingleInstanceLock) {
  app.on("second-instance", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      showMainWindow();
    } else if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.focus();
    } else if (activeGatewayPort) {
      createWindow(activeGatewayPort);
    }
  });

  app.whenReady().then(async () => {
    loadDesktopPrefs();
    registerDesktopIpc();
    createTray();
    if (!START_HIDDEN) {
      createSplashWindow();
    }
    try {
      activeGatewayPort = await ensureBackend(DEFAULT_GATEWAY_PORT);
    } catch (err) {
      closeSplashWindow();
      dialog.showErrorBox("奇点工厂启动失败", String(err));
      isQuitting = true;
      app.quit();
      return;
    }
    createWindow(activeGatewayPort);
  });

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0 && activeGatewayPort) {
      createWindow(activeGatewayPort);
    } else if (mainWindow && !mainWindow.isDestroyed()) {
      showMainWindow();
    }
  });

  app.on("child-process-gone", (_event, details) => {
    if (isQuitting || details.type !== "GPU") return;
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.reload();
    }
  });

  app.on("window-all-closed", () => {
    if (!desktopPrefs.closeToTray && process.platform !== "darwin") {
      isQuitting = true;
      app.quit();
    }
  });
  app.on("before-quit", () => {
    isQuitting = true;
    closeLoginWindow();
    stopBackend();
  });
  app.on("will-quit", () => {
    isQuitting = true;
    if (tray) {
      tray.destroy();
      tray = null;
    }
    stopBackend();
  });
}
