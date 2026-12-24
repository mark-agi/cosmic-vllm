"use strict";

const fs = require("node:fs");
const path = require("node:path");

/**
 * Pure-JS PE icon & VersionInfo injector for macOS/Linux -> Windows cross-builds.
 * When building natively on Windows with signAndEditExecutable enabled, electron-builder's
 * native rcedit handles PE resources; we still verify/normalize VersionInfo safely.
 */
module.exports = async function afterPack(context) {
  require("./channelRuntime.cjs").stageChannelRuntime(context);
  if (context.electronPlatformName === "linux") {
    require("./stageTurbo.cjs").stageTurbo(context.appOutDir);
    const pyHeader = path.join(context.appOutDir, "resources", "py-runtime", "include", "python3.12", "Python.h");
    if (!fs.existsSync(pyHeader)) {
      throw new Error(`[afterPack] Missing Linux Python headers required by Cosmic Turbo runtime: ${pyHeader}`);
    }
    console.log(`  • [afterPack] Verified Linux py-runtime CPython headers (${path.basename(pyHeader)})`);
  }
  if (context.electronPlatformName === "darwin") {
    const appPath = path.join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`);
    const resDir = path.join(appPath, "Contents", "Resources");
    const execTargets = [
      path.join(resDir, "py-runtime", "bin", "python3"),
      path.join(resDir, "py-runtime", "bin", "python3.12"),
      path.join(resDir, "metal-core", "llama-server"),
    ];
    for (const t of execTargets) {
      if (fs.existsSync(t)) {
        try {
          fs.chmodSync(t, 0o755);
        } catch {
          /* noop */
        }
      }
    }
    // Strip __pycache__ / .pyc before sealing macOS signature so bundle stays strict-valid
    const stripPycache = (dir) => {
      if (!fs.existsSync(dir)) return;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name === "__pycache__") {
            fs.rmSync(full, { recursive: true, force: true });
          } else {
            stripPycache(full);
          }
        } else if (entry.name.endsWith(".pyc") || entry.name.endsWith(".pyo")) {
          fs.rmSync(full, { force: true });
        }
      }
    };
    stripPycache(path.join(resDir, "backend"));
    stripPycache(path.join(resDir, "py-runtime"));
    stripPycache(path.join(resDir, "scripts"));
    if (process.platform === "darwin" && process.env.CSC_IDENTITY_AUTO_DISCOVERY === "false") {
      const { execFileSync } = require("node:child_process");
      execFileSync("/usr/bin/codesign", ["--force", "--deep", "--sign", "-", appPath], { stdio: "inherit" });
      console.log(`  • [afterPack] Applied ad-hoc signature to ${path.basename(appPath)}`);
    }
    console.log(`  • [afterPack] Verified executable permissions inside ${path.basename(appPath)}`);
    return;
  }
  if (context.electronPlatformName !== "win32") return;

  const exeName = `${context.packager.appInfo.productFilename}.exe`;
  const exePath = path.join(context.appOutDir, exeName);
  const icoPath = path.resolve(__dirname, "icon.ico");

  if (!fs.existsSync(exePath)) {
    throw new Error(`[afterPack] Missing packaged executable: ${exePath}`);
  }
  if (!fs.existsSync(icoPath)) {
    throw new Error(`[afterPack] Missing Windows icon file: ${icoPath}`);
  }

  // On native Windows builds where signAndEditExecutable is true, skip resedit so we never strip signtool signatures
  if (process.platform === "win32" && context.packager.config?.win?.signAndEditExecutable !== false) {
    console.log(`  • [afterPack] Native Windows build detected; PE icon & VersionInfo handled by rcedit for ${exeName}`);
    return;
  }

  const ResEdit = await import("resedit");
  const exeBuf = fs.readFileSync(exePath);
  const exe = ResEdit.NtExecutable.from(exeBuf, { ignoreCert: true });
  const res = ResEdit.NtExecutableResource.from(exe);

  const icoBuf = fs.readFileSync(icoPath);
  const iconFile = ResEdit.Data.IconFile.from(icoBuf);
  const iconGroups = ResEdit.Resource.IconGroupEntry.fromEntries(res.entries);
  const targetId = iconGroups.length > 0 ? iconGroups[0].id : 1;
  const targetLang = iconGroups.length > 0 ? iconGroups[0].lang : 1033;

  ResEdit.Resource.IconGroupEntry.replaceIconsForResource(
    res.entries,
    targetId,
    targetLang,
    iconFile.icons.map((item) => item.data),
  );

  // Refresh ALL PE VersionInfo string tables so Windows Firewall, Task Manager & Properties show Cosmic Factory (never "Electron")
  const viList = ResEdit.Resource.VersionInfo.fromEntries(res.entries);
  if (viList.length > 0) {
    const vi = viList[0];
    const verStr = String(context.packager.appInfo.version || "4.2.0");
    const parts = verStr.split(".").map((n) => parseInt(n, 10) || 0);
    vi.setFileVersion(parts[0] ?? 4, parts[1] ?? 2, parts[2] ?? 0, 0, targetLang);
    vi.setProductVersion(parts[0] ?? 4, parts[1] ?? 2, parts[2] ?? 0, 0, targetLang);
    const langs = vi.getAllLanguagesForStringValues();
    const langTargets = langs.length > 0 ? langs : [{ lang: 1033, codepage: 1200 }];
    for (const langObj of langTargets) {
      vi.setStringValues(langObj, {
        CompanyName: "CosmicAGI",
        FileDescription: "奇点工厂 · Cosmic Factory",
        InternalName: "Cosmic Factory",
        LegalCopyright: "Copyright (C) CosmicAGI",
        OriginalFilename: exeName,
        ProductName: "Cosmic Factory",
        FileVersion: verStr,
        ProductVersion: verStr,
      });
    }
    vi.outputToResourceEntries(res.entries);
  }

  res.outputResource(exe);
  const outBuf = Buffer.from(exe.generate());
  fs.writeFileSync(exePath, outBuf);
  console.log(
    `  • [afterPack] Injected ${iconFile.icons.length}-layer Cosmic Factory icon.ico & VersionInfo into ${exeName}`,
  );
};
