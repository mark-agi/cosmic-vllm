#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const desktopDir = path.resolve(__dirname, "../..");

export function ensureUtf8Bom(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) return;
  const bom = Buffer.from([0xef, 0xbb, 0xbf]);
  fs.writeFileSync(filePath, Buffer.concat([bom, buf]));
  console.log(`  • [installer] Applied UTF-8 BOM to ${path.basename(filePath)} for PowerShell 5.1 CJK compatibility`);
}

export function findSevenZipHost() {
  const envPath = (process.env.ELECTRON_BUILDER_7ZIP_PATH || "").trim();
  if (envPath && fs.existsSync(envPath)) return envPath;
  const candidates = [
    path.join(desktopDir, "node_modules/7zip-bin/mac/arm64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/mac/x64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/linux/x64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/win/x64/7za.exe"),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  const cacheBases = [
    path.join(os.homedir(), "Library/Caches/electron-builder/7zip"),
    path.join(os.homedir(), ".cache/electron-builder/7zip"),
    path.join(process.env.LOCALAPPDATA || "", "electron-builder/Cache/7zip"),
  ];
  for (const cacheBase of cacheBases) {
    if (!cacheBase || !fs.existsSync(cacheBase)) continue;
    for (const entry of fs.readdirSync(cacheBase)) {
      const exe = path.join(cacheBase, entry, "bin", process.platform === "win32" ? "7za.exe" : "7za");
      if (fs.existsSync(exe)) return exe;
    }
  }
  return null;
}

export function findWinSevenZipExe() {
  const envExe = (process.env.COSMIC_WIN_7ZA_EXE || "").trim();
  if (envExe && fs.existsSync(envExe)) return envExe;
  const direct = path.join(desktopDir, "node_modules/7zip-bin/win/x64/7za.exe");
  if (fs.existsSync(direct)) return direct;
  const cacheBases = [
    path.join(os.homedir(), "Library/Caches/electron-builder/7zip"),
    path.join(os.homedir(), ".cache/electron-builder/7zip"),
    path.join(process.env.LOCALAPPDATA || "", "electron-builder/Cache/7zip"),
  ];
  for (const cacheBase of cacheBases) {
    if (!cacheBase || !fs.existsSync(cacheBase)) continue;
    for (const entry of fs.readdirSync(cacheBase)) {
      if (!entry.includes("win")) continue;
      const exe = path.join(cacheBase, entry, "bin", "7za.exe");
      if (fs.existsSync(exe)) return exe;
    }
  }
  if (process.platform === "win32") {
    const host = findSevenZipHost();
    if (host && host.toLowerCase().endsWith(".exe")) return host;
  }
  return null;
}

export function findMakensis() {
  const localWinExe = "C:\\Program Files (x86)\\NSIS\\makensis.exe";
  if (process.platform === "win32" && fs.existsSync(localWinExe)) {
    return { bin: localWinExe, nsisDir: path.dirname(localWinExe) };
  }
  const cacheBases = [
    path.join(os.homedir(), "Library/Caches/electron-builder/nsis"),
    path.join(os.homedir(), ".cache/electron-builder/nsis"),
    path.join(process.env.LOCALAPPDATA || "", "electron-builder/Cache/nsis"),
  ];
  for (const cacheBase of cacheBases) {
    if (!cacheBase || !fs.existsSync(cacheBase)) continue;
    for (const entry of fs.readdirSync(cacheBase)) {
      const nsisDir = path.join(cacheBase, entry);
      if (process.platform === "win32") {
        const winBin = path.join(nsisDir, "makensis.exe");
        if (fs.existsSync(winBin)) return { bin: winBin, nsisDir };
      } else if (process.platform === "darwin") {
        const macBin = path.join(nsisDir, "mac", "makensis");
        if (fs.existsSync(macBin)) return { bin: macBin, nsisDir };
      } else if (process.platform === "linux") {
        const linuxBin = path.join(nsisDir, "linux", "makensis");
        if (fs.existsSync(linuxBin)) return { bin: linuxBin, nsisDir };
      }
    }
  }
  return { bin: "makensis", nsisDir: undefined };
}

export function parseArgs(argv) {
  const opts = {
    unsignedLocal: process.env.COSMIC_ALLOW_UNSIGNED_INSTALLER === "1",
    signedStage: process.env.COSMIC_SIGNED_STAGE === "1",
    dryRun: false,
    skipBuild: false,
    skipPack: false,
    unpackedDir: "",
    stageDir: "",
    outFile: "",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--unsigned-local") opts.unsignedLocal = true;
    else if (a === "--dry-run") opts.dryRun = true;
    else if (a === "--skip-build") opts.skipBuild = true;
    else if (a === "--skip-pack") opts.skipPack = true;
    else if (a === "--unpacked-dir" && argv[i + 1]) opts.unpackedDir = path.resolve(argv[++i]);
    else if (a === "--stage-dir" && argv[i + 1]) opts.stageDir = path.resolve(argv[++i]);
    else if (a === "--out-file" && argv[i + 1]) opts.outFile = path.resolve(argv[++i]);
    else throw new Error(`Unknown option: ${a}`);
  }
  return opts;
}

export async function buildWinInstaller(rawOpts = {}) {
  const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, "package.json"), "utf8"));
  const version = pkg.version;
  const opts = {
    unsignedLocal: Boolean(rawOpts.unsignedLocal),
    signedStage: Boolean(rawOpts.signedStage),
    dryRun: Boolean(rawOpts.dryRun),
    skipBuild: Boolean(rawOpts.skipBuild),
    skipPack: Boolean(rawOpts.skipPack),
  };

  if (!opts.unsignedLocal && !opts.signedStage && !opts.dryRun) {
    throw new Error(
      "Refusing to build an unsigned Windows release installer. Use `npm run package:win` on the Windows signing worker, or pass `--unsigned-local` / `COSMIC_ALLOW_UNSIGNED_INSTALLER=1` for local smoke testing.",
    );
  }

  const releaseDir = path.join(desktopDir, "release");
  const unpackedDir = rawOpts.unpackedDir || path.join(releaseDir, "win-unpacked");
  const stageDir = rawOpts.stageDir || path.join(releaseDir, ".installer-stage");
  const payload7z = path.join(stageDir, "app-payload.7z");
  const outExe = rawOpts.outFile || path.join(releaseDir, `CosmicFactory-Windows-${version}-x64-Setup.exe`);
  const ps1Path = path.join(__dirname, "CosmicInstallerUI.ps1");
  const nsiPath = path.join(__dirname, "CosmicSetup.nsi");
  const winSevenZip = findWinSevenZipExe() || path.join(desktopDir, "node_modules/7zip-bin/win/x64/7za.exe");

  ensureUtf8Bom(ps1Path);
  const { bin: makensis, nsisDir } = findMakensis();
  const nsisArgs = [
    `-DAPP_VERSION=${version}`,
    `-DOUT_FILE=${outExe}`,
    `-DSTAGE_DIR=${stageDir}`,
    `-DSEVENZIP_EXE=${winSevenZip}`,
    nsiPath,
  ];

  if (opts.dryRun) {
    return {
      ok: true,
      dryRun: true,
      unsignedLocal: opts.unsignedLocal,
      version,
      unpackedDir,
      stageDir,
      outExe,
      makensis,
      nsisArgs,
      ps1Path,
      nsiPath,
      sevenZipHost: findSevenZipHost(),
      winSevenZip: fs.existsSync(winSevenZip) ? winSevenZip : null,
    };
  }

  console.log(`\n=== Building 奇点工厂 (Cosmic Factory) v${version} Custom Frameless Warm Alabaster Windows Installer ===`);

  // 1. Build renderer + Electron main
  if (!opts.skipBuild && !opts.skipPack) {
    console.log("  • [1/4] Building desktop renderer & Electron main...");
    execFileSync(process.platform === "win32" ? "npm.cmd" : "npm", ["run", "build"], { cwd: desktopDir, stdio: "inherit" });
  }

  // 2. Pack win-unpacked cleanly via electron-builder (runs afterPack.cjs -> injects official Cosmic icon.ico & VersionInfo)
  if (!opts.skipPack) {
    console.log("  • [2/4] Packaging win-unpacked directory with electron-builder...");
    fs.rmSync(unpackedDir, { recursive: true, force: true });
    const ebArgs = ["--win", "dir", "--x64", "--publish", "never"];
    const ebEnv = { ...process.env };
    if (opts.unsignedLocal) {
      ebEnv.CSC_IDENTITY_AUTO_DISCOVERY = "false";
      ebArgs.push("-c.win.forceCodeSigning=false", "-c.win.signExecutable=false");
      if (process.platform !== "win32") {
        ebArgs.push("-c.win.signAndEditExecutable=false");
      }
    }
    execFileSync(
      path.join(desktopDir, "node_modules/.bin/electron-builder"),
      ebArgs,
      { cwd: desktopDir, env: ebEnv, stdio: "inherit" },
    );
  }

  if (!fs.existsSync(unpackedDir)) {
    throw new Error(`Missing win-unpacked directory at ${unpackedDir}`);
  }

  // Hard payload integrity gate: refuse to package a hollow installer missing Electron or Python runtime!
  const expectedExeName = `${pkg.build?.productName || "Cosmic Factory"}.exe`;
  const electronExe = path.join(unpackedDir, expectedExeName);
  const pyExe = path.join(unpackedDir, "resources", "py-runtime", "python.exe");
  const backendInit = path.join(unpackedDir, "resources", "backend", "cosmicvllm", "__init__.py");
  const appAsar = path.join(unpackedDir, "resources", "app.asar");
  const appPkg = path.join(unpackedDir, "resources", "app", "package.json");
  if (!fs.existsSync(electronExe) || fs.statSync(electronExe).size < 50 * 1024 * 1024) {
    throw new Error(
      `Invalid win-unpacked payload: missing or truncated Electron executable at ${electronExe} (expected >= 50 MB). Run without --skip-pack so electron-builder bundles the full Windows x64 Electron binary.`,
    );
  }
  if (!fs.existsSync(appAsar) && !fs.existsSync(appPkg)) {
    throw new Error(`Invalid win-unpacked payload: missing resources/app.asar or resources/app/package.json in ${unpackedDir}`);
  }
  if (!fs.existsSync(pyExe)) {
    throw new Error(`Invalid win-unpacked payload: missing bundled Windows Python runtime at ${pyExe}`);
  }
  if (!fs.existsSync(backendInit)) {
    throw new Error(`Invalid win-unpacked payload: missing backend package at ${backendInit}`);
  }

  // 3. Compress win-unpacked -> app-payload.7z (LZMA2, multithreaded)
  console.log("  • [3/4] Compressing win-unpacked into app-payload.7z...");
  fs.rmSync(stageDir, { recursive: true, force: true });
  fs.mkdirSync(stageDir, { recursive: true });
  let sevenZip = findSevenZipHost();
  if (!sevenZip) {
    const { createRequire } = await import("node:module");
    const req = createRequire(import.meta.url);
    const ebPkg = req.resolve("electron-builder/package.json", { paths: [desktopDir] });
    const libPkg = req.resolve("app-builder-lib/package.json", { paths: [path.dirname(ebPkg)] });
    const { getPath7za } = req(path.join(path.dirname(libPkg), "out/toolsets/7zip.js"));
    sevenZip = await getPath7za();
  }
  if (!sevenZip) {
    throw new Error("Could not locate host 7za executable.");
  }
  const resolvedWinSevenZip = fs.existsSync(winSevenZip)
    ? winSevenZip
    : (process.platform === "win32" ? sevenZip : winSevenZip);
  const compiledNsisArgs = [
    `-DAPP_VERSION=${version}`,
    `-DOUT_FILE=${outExe}`,
    `-DSTAGE_DIR=${stageDir}`,
    `-DSEVENZIP_EXE=${resolvedWinSevenZip}`,
    nsiPath,
  ];
  execFileSync(sevenZip, ["a", "-t7z", "-mx=7", "-mmt=on", payload7z, "."], {
    cwd: unpackedDir,
    stdio: "inherit",
  });

  // 4. Compile custom frameless Warm Alabaster NSIS bootstrapper -> CosmicFactory-Windows-<ver>-x64-Setup.exe
  console.log(`  • [4/4] Compiling frameless Warm Alabaster Windows Setup.exe (${path.basename(outExe)})...`);
  fs.rmSync(outExe, { force: true });
  let resolvedMakensis = makensis;
  let resolvedNsisDir = nsisDir;
  if (!resolvedNsisDir && resolvedMakensis === "makensis") {
    try {
      const { createRequire } = await import("node:module");
      const req = createRequire(import.meta.url);
      const ebPkg = req.resolve("electron-builder/package.json", { paths: [desktopDir] });
      const libPkg = req.resolve("app-builder-lib/package.json", { paths: [path.dirname(ebPkg)] });
      const { getMakeNsisPath } = req(path.join(path.dirname(libPkg), "out/toolsets/windows.js"));
      const nsisTool = await getMakeNsisPath();
      if (nsisTool && nsisTool.path) {
        resolvedMakensis = nsisTool.path;
        resolvedNsisDir = path.dirname(path.dirname(nsisTool.path));
      }
    } catch {
      /* fallback to PATH makensis */
    }
  }
  const nsisEnv = { ...process.env };
  if (resolvedNsisDir) nsisEnv.NSISDIR = resolvedNsisDir;
  execFileSync(resolvedMakensis, compiledNsisArgs, { cwd: __dirname, env: nsisEnv, stdio: "inherit" });

  fs.rmSync(stageDir, { recursive: true, force: true });

  if (!fs.existsSync(outExe)) {
    throw new Error(`Expected installer output missing: ${outExe}`);
  }

  const stat = fs.statSync(outExe);
  const sha = crypto.createHash("sha256").update(fs.readFileSync(outExe)).digest("hex");
  console.log(`\n✓ Built: ${outExe}`);
  console.log(`  Size : ${(stat.size / 1024 / 1024).toFixed(2)} MB (${stat.size} bytes)`);
  console.log(`  SHA256: ${sha}\n`);
  return { ok: true, dryRun: false, version, outExe, size: stat.size, sha256: sha };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const opts = parseArgs(process.argv.slice(2));
  const res = await buildWinInstaller(opts);
  if (opts.dryRun) {
    console.log(JSON.stringify(res, null, 2));
  }
}
