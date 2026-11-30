import { app, BrowserWindow, dialog, shell } from "electron";
import { ChildProcess, spawn, spawnSync } from "node:child_process";
import { closeSync, existsSync, lstatSync, mkdirSync, openSync, unlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const IS_DEV = !app.isPackaged;
const GATEWAY_PORT = Number(process.env.COSMICVLLM_PORT || "1234");

if (process.platform === "linux") {
  app.commandLine.appendSwitch("ozone-platform-hint", "auto");
  app.commandLine.appendSwitch("enable-font-antialiasing");
}

let mainWindow: BrowserWindow | null = null;
let backend: ChildProcess | null = null;
let lastBootstrapError = "";

function buildBackendEnv(): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    PYTHONUNBUFFERED: "1",
    PYTHONUTF8: "1",
  };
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

function scanCommonWindowsPythons(): string[] {
  const found: string[] = [];
  const roots = [
    join(process.env.LOCALAPPDATA || "", "Programs", "Python"),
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
    for (const ver of ["Python313", "Python312", "Python311", "Python310"]) {
      const sub = join(dir, ver, "python.exe");
      if (existsSync(sub)) found.push(sub);
    }
  }
  return found;
}

function commandExists(command: string, args: string[]): boolean {
  try {
    const res = spawnSync(command, [...args, "--version"], {
      windowsHide: true,
      timeout: 5000,
      encoding: "utf-8",
    });
    return !res.error && res.status === 0;
  } catch {
    return false;
  }
}

function pythonCandidates(): { command: string; args: string[] }[] {
  const override = process.env.COSMICVLLM_PYTHON || process.env.PYTHON;
  const isWin = process.platform === "win32";
  const out: { command: string; args: string[] }[] = [];
  if (override) out.push({ command: override, args: [] });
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
    const check = spawnSync(b.cmd, [...b.args, "--version"], { windowsHide: true, timeout: 8000, encoding: "utf-8" });
    if (check.status !== 0) continue;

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

    // Last-resort user-site install on Linux when python3-venv is missing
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
    return res.ok;
  } catch {
    return false;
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
  try {
    const dataDir = env.COSMICVLLM_DATA_DIR || join(app.getPath("home"), ".cosmicvllm");
    mkdirSync(dataDir, { recursive: true });
    logFd = openSync(join(dataDir, "backend.log"), "w");
  } catch {
    logFd = null;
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

async function ensureBackend(port: number): Promise<void> {
  if (await isBackendAlive(port)) return;
  const cwd = IS_DEV ? findProjectRoot() : join(process.resourcesPath, "backend");
  const env = buildBackendEnv();
  const errors: string[] = [];

  for (const cand of pythonCandidates()) {
    if (!commandExists(cand.command, cand.args)) {
      errors.push(`${cand.command}: not found`);
      continue;
    }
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
    const deadline = Date.now() + 25_000;
    while (Date.now() < deadline) {
      if (spawnErr || child.exitCode !== null) break;
      if (await isBackendAlive(port)) return;
      await new Promise((r) => setTimeout(r, 300));
    }
    errors.push(`${cand.command}: ${spawnErr ? `error=${spawnErr}` : `exit=${child.exitCode}`}`);
    stopBackend();
  }

  // Fresh blank machine auto-bootstrap: install minimal Python gateway deps in userData/py-venv
  const bootstrappedPy = bootstrapManagedVenv();
  if (bootstrappedPy) {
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
    const deadline = Date.now() + 25_000;
    while (Date.now() < deadline) {
      if (spawnErr || child.exitCode !== null) break;
      if (await isBackendAlive(port)) return;
      await new Promise((r) => setTimeout(r, 300));
    }
    errors.push(`bootstrapped(${bootstrappedPy}): ${spawnErr ? `error=${spawnErr}` : `exit=${child.exitCode}`}`);
    stopBackend();
  }
  const hint =
    process.platform === "linux"
      ? "\n\nUbuntu/Debian 空白系统请先安装: sudo apt install -y python3-venv python3-pip"
      : process.platform === "win32"
        ? "\n\nWindows 空白系统请先安装 Python 3.10+ (https://www.python.org/downloads/windows/ 或运行 winget install Python.Python.3.12)，安装时勾选 Add python.exe to PATH。"
        : "";
  throw new Error(
    "未能启动 CosmicVLLM 后端服务（需要 Python 3.10+ 运行环境）：\n" +
      errors.join("\n") +
      (lastBootstrapError ? `\n[${lastBootstrapError}]` : "") +
      hint,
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

function createWindow(): void {
  const iconPath = join(__dirname, "..", "..", "build", "icon.png");
  mainWindow = new BrowserWindow({
    width: 1460,
    height: 920,
    minWidth: 960,
    minHeight: 640,
    show: false,
    backgroundColor: "#F2F7FC",
    title: "CosmicVLLM v2.2.0",
    icon: existsSync(iconPath) ? iconPath : undefined,
    autoHideMenuBar: true,
    webPreferences: {
      preload: join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
      additionalArguments: [`--cosmic-api=http://127.0.0.1:${GATEWAY_PORT}`],
    },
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

  mainWindow.once("ready-to-show", () => mainWindow?.show());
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

app.whenReady().then(async () => {
  try {
    await ensureBackend(GATEWAY_PORT);
  } catch (err) {
    dialog.showErrorBox("CosmicVLLM 启动失败", String(err));
    app.quit();
    return;
  }
  createWindow();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
app.on("before-quit", stopBackend);
app.on("will-quit", stopBackend);
