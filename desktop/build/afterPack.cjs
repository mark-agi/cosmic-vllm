"use strict";

const fs = require("node:fs");
const path = require("node:path");

/**
 * Pure-JS PE icon & VersionInfo injector for macOS -> Windows cross-builds.
 * Runs automatically via electron-builder afterPack hook with zero Wine dependency.
 */
module.exports = async function afterPack(context) {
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

  // Also refresh PE VersionInfo metadata so Task Manager & Properties show CosmicVLLM
  const viList = ResEdit.Resource.VersionInfo.fromEntries(res.entries);
  if (viList.length > 0) {
    const vi = viList[0];
    const verStr = String(context.packager.appInfo.version || "2.2.0");
    const parts = verStr.split(".").map((n) => parseInt(n, 10) || 0);
    vi.setFileVersion(parts[0] || 2, parts[1] || 2, parts[2] || 0, 0, targetLang);
    vi.setProductVersion(parts[0] || 2, parts[1] || 2, parts[2] || 0, 0, targetLang);
    const langs = vi.getAllLanguagesForStringValues();
    const langObj = langs.length > 0 ? langs[0] : { lang: 1033, codepage: 1200 };
    vi.setStringValues(langObj, {
      CompanyName: "CosmicAGI",
      FileDescription: "CosmicVLLM Local Multi-Engine AI Workstation",
      InternalName: "CosmicVLLM",
      LegalCopyright: "Copyright (C) CosmicAGI",
      OriginalFilename: exeName,
      ProductName: "CosmicVLLM",
      FileVersion: verStr,
      ProductVersion: verStr,
    });
    vi.outputToResourceEntries(res.entries);
  }

  res.outputResource(exe);
  const outBuf = Buffer.from(exe.generate());
  fs.writeFileSync(exePath, outBuf);
  console.log(
    `  • [afterPack] Injected ${iconFile.icons.length}-layer Cosmic+vLLM icon.ico & VersionInfo into ${exeName}`,
  );
};
