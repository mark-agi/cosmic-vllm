import { app, BrowserWindow, dialog, ipcMain, shell } from "electron";
import { ChildProcess, spawn, spawnSync } from "node:child_process";
import { closeSync, existsSync, lstatSync, mkdirSync, openSync, readFileSync, unlinkSync } from "node:fs";
import { createServer } from "node:net";
import { delimiter, dirname, join, resolve } from "node:path";

const APP_VERSION = "2.5.0";
const IS_DEV = !app.isPackaged;
const DEFAULT_GATEWAY_PORT = Number(process.env.COSMICVLLM_PORT || "1234");

app.setName("CosmicVLLM");
if (process.platform === "win32") {
  app.setAppUserModelId("ai.cosmic.vllm");
}
if (process.platform === "linux") {
  app.commandLine.appendSwitch("ozone-platform-hint", "auto");
  app.commandLine.appendSwitch("enable-font-antialiasing");
}

// Single-instance guard: double-clicking the desktop shortcut focuses the open window
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
}

let splashWindow: BrowserWindow | null = null;
let mainWindow: BrowserWindow | null = null;
let backend: ChildProcess | null = null;
let activeGatewayPort = DEFAULT_GATEWAY_PORT;
let lastBootstrapError = "";
let activeLogFile = "";

function resolveAppIcon(): string | undefined {
  const iconFile = process.platform === "win32" ? "icon.ico" : "icon.png";
  const iconPath = join(__dirname, "..", "..", "build", iconFile);
  const fallbackIconPath = join(__dirname, "..", "..", "build", "icon.png");
  return existsSync(iconPath) ? iconPath : existsSync(fallbackIconPath) ? fallbackIconPath : undefined;
}

function createSplashWindow(): void {
  if (splashWindow && !splashWindow.isDestroyed()) return;
  const html = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: transparent;
    font-family: "Inter", "Segoe UI", "Microsoft YaHei UI", "PingFang SC", system-ui, sans-serif;
    user-select: none; -webkit-app-region: drag;
  }
  .card {
    width: 100%; height: 100%;
    border-radius: 22px;
    background: radial-gradient(ellipse 80% 70% at 25% 15%, rgba(56,189,248,0.22), transparent 65%),
                radial-gradient(ellipse 70% 60% at 85% 90%, rgba(99,102,241,0.18), transparent 65%),
                linear-gradient(155deg, #101930 0%, #090e1d 60%, #050812 100%);
    border: 1px solid rgba(125,211,252,0.28);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12);
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 18px;
    padding: 28px 34px; color: #f1f5f9;
  }
  .emblem {
    width: 68px; height: 68px; border-radius: 18px;
    background: linear-gradient(145deg, #1c284d 0%, #0c1327 100%);
    border: 1px solid rgba(96,165,250,0.42);
    box-shadow: 0 12px 32px rgba(14,165,233,0.28), inset 0 1px 0 rgba(255,255,255,0.18);
    display: grid; place-items: center;
  }
  .title-row { display: flex; align-items: center; gap: 8px; }
  .title { font-size: 20px; font-weight: 800; letter-spacing: -0.02em; }
  .ver {
    font-size: 11px; font-weight: 700; color: #38bdf8;
    background: rgba(56,189,248,0.14); border: 1px solid rgba(56,189,248,0.32);
    border-radius: 999px; padding: 2px 8px;
  }
  .status { font-size: 12.5px; color: #94a3b8; text-align: center; min-height: 18px; }
  .bar { width: 100%; height: 4px; border-radius: 999px; background: rgba(148,163,184,0.16); overflow: hidden; }
  .bar > div {
    width: 42%; height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #38bdf8);
    animation: slide 1.35s ease-in-out infinite;
  }
  @keyframes slide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(260%); }
  }
</style>
</head>
<body>
  <div class="card">
    <div class="emblem">
      <svg width="44" height="30" viewBox="80 170 352 186" fill="none">
        <defs>
          <linearGradient id="b" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.1"/>
            <stop offset="38%" stop-color="#60a5fa" stop-opacity="0.82"/>
            <stop offset="100%" stop-color="#ffffff" stop-opacity="1"/>
          </linearGradient>
        </defs>
        <path fill="url(#b)" fill-rule="evenodd" d="M104 195H408V230H104Z M317 207H385V220H317Z M104 246H408V281H104Z M317 258H385V271H317Z M104 297H408V332H104Z M317 309H385V322H317Z"/>
      </svg>
    </div>
    <div class="title-row">
      <span class="title">CosmicVLLM</span>
      <span class="ver">v${APP_VERSION}</span>
    </div>
    <div id="st" class="status">正在初始化本地大模型超算工作台...</div>
    <div class="bar"><div></div></div>
  </div>
</body>
</html>`;

  splashWindow = new BrowserWindow({
    width: 420,
    height: 256,
    frame: false,
    transparent: process.platform !== "linux",
    resizable: false,
    movable: true,
    center: true,
    show: false,
    backgroundColor: process.platform === "linux" ? "#090e1d" : "#00000000",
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
    PYTHONUNBUFFERED: "1",
    PYTHONUTF8: "1",
    PYTHONIOENCODING: "utf-8",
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
          const curLd = env.LD_LIBRARY_PATH || "";
          env.LD_LIBRARY_PATH = curLd ? `${libDir}:${curLd}` : libDir;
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
    const controller = new AbortController();
    const t = setTimeout(() => controller.abort(), 1500);
    const res = await fetch(`http://127.0.0.1:${port}/api/health`, { signal: controller.signal });
    clearTimeout(t);
    if (!res.ok) return false;
    const data = (await res.json().catch(() => null)) as { product?: string; ok?: boolean } | null;
    return Boolean(data && data.ok && data.product === "CosmicVLLM");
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
  // Check BOTH loopback and wildcard (prevents Windows dual-bind false positives when another service holds 127.0.0.1:1234)
  if (!(await canBindHost(port, "127.0.0.1"))) return false;
  if (!(await canBindHost(port, "0.0.0.0"))) return false;
  return true;
}

async function resolveGatewayPort(preferred: number): Promise<{ port: number; alreadyRunning: boolean }> {
  if (await isBackendAlive(preferred)) {
    return { port: preferred, alreadyRunning: true };
  }
  for (let p = preferred; p < preferred + 20; p += 1) {
    if (await isBackendAlive(p)) {
      return { port: p, alreadyRunning: true };
    }
    if (await isTcpPortFree(p)) {
      return { port: p, alreadyRunning: false };
    }
  }
  return { port: preferred, alreadyRunning: false };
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
  const resolved = await resolveGatewayPort(preferredPort);
  const port = resolved.port;
  if (resolved.alreadyRunning) {
    updateSplashStatus("检测到运行中的超算网关，正在接入...");
    return port;
  }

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
    updateSplashStatus(`正在启动 CosmicVLLM 网关 (端口 ${port})...`);
    let spawnErr: string | null = null;
    const child = spawnBackendProcess(
      cand.command,
      [...cand.args, "-m", "cosmicvllm", "serve", "--host", "0.0.0.0", "--port", String(port)],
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
      ["-m", "cosmicvllm", "serve", "--host", "0.0.0.0", "--port", String(port)],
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
    "未能启动 CosmicVLLM 后端服务：\n" +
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
    backgroundColor: "#060B16",
    title: `CosmicVLLM v${APP_VERSION}`,
    icon: resolveAppIcon(),
    autoHideMenuBar: true,
    ...(isWin
      ? {
          titleBarStyle: "hidden" as const,
          titleBarOverlay: {
            color: "#00000000",
            symbolColor: "#CBD5E1",
            height: 44,
          },
        }
      : isMac
        ? { titleBarStyle: "hiddenInset" as const }
        : {}),
    webPreferences: {
      preload: join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
      additionalArguments: [`--cosmic-api=http://127.0.0.1:${port}`],
    },
  });

  ipcMain.removeAllListeners("cosmic:set-theme");
  ipcMain.on("cosmic:set-theme", (_event, nextTheme: string) => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    const isLight = nextTheme === "light";
    mainWindow.setBackgroundColor(isLight ? "#F2F7FC" : "#060B16");
    if (process.platform === "win32" && typeof mainWindow.setTitleBarOverlay === "function") {
      try {
        mainWindow.setTitleBarOverlay({
          color: "#00000000",
          symbolColor: isLight ? "#0F172A" : "#CBD5E1",
          height: 44,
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
    mainWindow?.show();
  });
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("http://") || url.startsWith("https://")) void shell.openExternal(url);
    return { action: "deny" };
  });

  const devUrl = process.env.COSMICVLLM_DEV_SERVER;
  if (devUrl) {
    void mainWindow.loadURL(devUrl);
  } else {
    void mainWindow.loadFile(join(__dirname, "..", "renderer", "index.html"));
  }
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

if (gotSingleInstanceLock) {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    } else if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.focus();
    }
  });

  app.whenReady().then(async () => {
    createSplashWindow();
    try {
      activeGatewayPort = await ensureBackend(DEFAULT_GATEWAY_PORT);
    } catch (err) {
      closeSplashWindow();
      dialog.showErrorBox("CosmicVLLM 启动失败", String(err));
      app.quit();
      return;
    }
    createWindow(activeGatewayPort);
  });

  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") app.quit();
  });
  app.on("before-quit", stopBackend);
  app.on("will-quit", stopBackend);
}
