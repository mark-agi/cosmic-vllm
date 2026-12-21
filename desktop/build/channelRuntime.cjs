"use strict";

// Add the same pure Python wheels to all three targets without modifying (or
// executing anything from) the target runtime. This also works for cross-builds.
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

function hostPython() {
  if (process.env.COSMIC_BUILD_PYTHON) return process.env.COSMIC_BUILD_PYTHON;
  const host = { darwin: "mac", linux: "linux", win32: "win" }[process.platform];
  const cached = path.resolve(__dirname, "../.py-runtime-cache", host,
    process.platform === "win32" ? "python.exe" : "bin/python3.12");
  return fs.existsSync(cached) ? cached : process.platform === "win32" ? "python" : "python3";
}

function stageChannelRuntime(context) {
  const target = context.electronPlatformName;
  if (!["darwin", "linux", "win32"].includes(target)) throw new Error("Unsupported runtime platform");
  const out = fs.realpathSync(context.appOutDir);
  const resources = target === "darwin"
    ? path.join(out, context.packager.appInfo.productFilename + ".app", "Contents", "Resources")
    : path.join(out, "resources");
  const site = path.join(resources, "py-runtime",
    target === "win32" ? "Lib" : "lib/python3.12", "site-packages");
  if (!fs.existsSync(path.join(site, "httpx", "__init__.py")) ||
      !fs.realpathSync(site).startsWith(out + path.sep)) {
    throw new Error("Expected a bundled HTTPX runtime inside the packaged app");
  }
  const lock = path.resolve(__dirname, "../../scripts/requirements-channel.txt");
  const source = process.env.COSMIC_CHANNEL_WHEELHOUSE;
  const staging = fs.mkdtempSync(path.join(out, ".channel-"));
  try {
    execFileSync(hostPython(), [
      "-BI", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input",
      "install", "--no-deps", "--no-compile", "--no-cache-dir", "--require-hashes",
      "--only-binary=:all:", "--python-version", "3.12", "--platform", "any", "--abi", "none",
      "--implementation", "py", "--target", staging, "-r", lock,
      ...(source ? ["--no-index", "--find-links", fs.realpathSync(source)]
        : ["--index-url", "https://pypi.org/simple"]),
    ], { stdio: "inherit", timeout: 120000 });
    const pins = [...fs.readFileSync(lock, "utf8").matchAll(/^(h2|hpack|hyperframe)==([\d.]+) /gm)];
    if (new Set(pins.map(pin => pin[1])).size !== 3 || pins.length !== 3 ||
        pins.some(([, name, version]) =>
          !fs.existsSync(path.join(staging, name, "__init__.py")) ||
          !fs.existsSync(path.join(staging, name + "-" + version + ".dist-info", "METADATA")))) {
      throw new Error("Incomplete HTTP/2 runtime");
    }
    // Keep the distribution metadata and licenses. Drop stale metadata only
    // for the three bundles we just validated, never in the build cache.
    for (const entry of fs.readdirSync(site)) {
      if (/^(h2|hpack|hyperframe)(-[\d.]+\.dist-info)?$/.test(entry)) {
        fs.rmSync(path.join(site, entry), { recursive: true });
      }
    }
    for (const [, name, version] of pins) {
      for (const entry of [name, name + "-" + version + ".dist-info"]) {
        fs.renameSync(path.join(staging, entry), path.join(site, entry));
      }
    }
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

module.exports = { stageChannelRuntime };
