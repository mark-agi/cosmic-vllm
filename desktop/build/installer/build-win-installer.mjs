#!/usr/bin/env node
import { execFileSync } from "node:child_process";

// Retired unsigned bootstrapper. Do not produce unsigned release artifacts.
throw new Error("Use npm run package:win on the Windows signing worker.");
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const desktopDir = path.resolve(__dirname, "../..");
const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, "package.json"), "utf8"));
const version = pkg.version;

const releaseDir = path.join(desktopDir, "release");
const unpackedDir = path.join(releaseDir, "win-unpacked");
const stageDir = path.join(releaseDir, ".installer-stage");
const payload7z = path.join(stageDir, "app-payload.7z");
const outExe = path.join(releaseDir, `CosmicVLLM-Windows-${version}-x64-Setup.exe`);
const ps1Path = path.join(__dirname, "CosmicInstallerUI.ps1");

function ensureUtf8Bom(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) return;
  const bom = Buffer.from([0xef, 0xbb, 0xbf]);
  fs.writeFileSync(filePath, Buffer.concat([bom, buf]));
  console.log(`  • [installer] Applied UTF-8 BOM to ${path.basename(filePath)} for PowerShell 5.1 CJK compatibility`);
}

function findSevenZipHost() {
  const candidates = [
    path.join(desktopDir, "node_modules/7zip-bin/mac/arm64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/mac/x64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/linux/x64/7za"),
    path.join(desktopDir, "node_modules/7zip-bin/win/x64/7za.exe"),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Could not find host 7za binary in node_modules/7zip-bin");
}

function findMakensis() {
  const cacheBase = path.join(os.homedir(), "Library/Caches/electron-builder/nsis");
  if (fs.existsSync(cacheBase)) {
    for (const entry of fs.readdirSync(cacheBase)) {
      const nsisDir = path.join(cacheBase, entry);
      const macBin = path.join(nsisDir, "mac", "makensis");
      if (fs.existsSync(macBin)) return { bin: macBin, nsisDir };
      const linuxBin = path.join(nsisDir, "linux", "makensis");
      if (fs.existsSync(linuxBin) && process.platform === "linux") return { bin: linuxBin, nsisDir };
    }
  }
  return { bin: "makensis", nsisDir: undefined };
}

console.log(`\n=== Building Cosmic vLLM v${version} Custom Frameless Warm Alabaster Windows Installer ===`);
ensureUtf8Bom(ps1Path);

// 1. Build renderer + Electron main
console.log("  • [1/4] Building desktop renderer & Electron main...");
execFileSync("npm", ["run", "build"], { cwd: desktopDir, stdio: "inherit" });

// 2. Pack win-unpacked cleanly via electron-builder (runs afterPack.cjs -> injects official Cosmic icon.ico & VersionInfo)
console.log("  • [2/4] Packaging win-unpacked directory with electron-builder...");
fs.rmSync(unpackedDir, { recursive: true, force: true });
execFileSync(
  path.join(desktopDir, "node_modules/.bin/electron-builder"),
  ["--win", "dir", "--x64"],
  { cwd: desktopDir, stdio: "inherit" },
);

if (!fs.existsSync(unpackedDir)) {
  throw new Error(`Missing win-unpacked directory at ${unpackedDir}`);
}

// 3. Compress win-unpacked -> app-payload.7z (LZMA2, multithreaded)
console.log("  • [3/4] Compressing win-unpacked into app-payload.7z...");
fs.rmSync(stageDir, { recursive: true, force: true });
fs.mkdirSync(stageDir, { recursive: true });
const sevenZip = findSevenZipHost();
execFileSync(sevenZip, ["a", "-t7z", "-mx=7", "-mmt=on", payload7z, "."], {
  cwd: unpackedDir,
  stdio: "inherit",
});

// 4. Compile custom frameless Warm Alabaster NSIS bootstrapper -> CosmicVLLM-Windows-3.1.0-x64-Setup.exe
console.log("  • [4/4] Compiling frameless Warm Alabaster Windows Setup.exe...");
fs.rmSync(outExe, { force: true });
const { bin: makensis, nsisDir } = findMakensis();
const nsisEnv = { ...process.env };
if (nsisDir) nsisEnv.NSISDIR = nsisDir;
execFileSync(
  makensis,
  [
    `-DAPP_VERSION=${version}`,
    `-DOUT_FILE=${outExe}`,
    `-DSTAGE_DIR=${stageDir}`,
    `-DSEVENZIP_EXE=${path.join(desktopDir, "node_modules/7zip-bin/win/x64/7za.exe")}`,
    path.join(__dirname, "CosmicSetup.nsi"),
  ],
  { cwd: __dirname, env: nsisEnv, stdio: "inherit" },
);

fs.rmSync(stageDir, { recursive: true, force: true });

if (!fs.existsSync(outExe)) {
  throw new Error(`Expected installer output missing: ${outExe}`);
}

const stat = fs.statSync(outExe);
const sha = crypto.createHash("sha256").update(fs.readFileSync(outExe)).digest("hex");
console.log(`\n✓ Built: ${outExe}`);
console.log(`  Size : ${(stat.size / 1024 / 1024).toFixed(2)} MB (${stat.size} bytes)`);
console.log(`  SHA256: ${sha}\n`);
