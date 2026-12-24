import test from "node:test";
import assert from "node:assert/strict";
import { manualDownload, matchesOffer, readyInstaller } from "../src/lib/appUpdate.ts";

const digest = "f".repeat(64);
const release = {
  ok: true, current_version: "4.1.3", latest_version: "4.1.5", edition: "linux",
  has_update: true, filename: "factory.deb", sha256: digest,
  download_url: "https://cosmicagi.cn/downloads/updates/factory.deb",
};
const ready = {
  version: "4.1.5", filename: "factory.deb", sha256: digest, status: "ready",
  file_path: "/tmp/factory.deb", sha256_verified: true,
};

test("Only a verified file matching the offer selected by the user can launch", () => {
  assert.equal(readyInstaller(release, ready), ready.file_path);
  assert.equal(matchesOffer(release, { ...ready, status: "downloading" }), true);
});
for (const [key, value] of Object.entries({
  version: "4.1.1", filename: "older.deb", sha256: "b".repeat(64),
  sha256_verified: false, file_path: "", status: "error",
})) test("Do not install stale or incomplete download with different " + key, () => {
  assert.equal(readyInstaller(release, { ...ready, [key]: value }), null);
});
for (const [key, value] of Object.entries({ has_update: false, offline: true, ok: false, download_url: "" })) {
  test("Do not reuse ready installer for inactive offer · " + key, () => {
    assert.equal(readyInstaller({ ...release, [key]: value }, ready), null);
  });
}

for (const [edition, filename] of [
  ["windows", "CosmicFactory-Windows-4.1.5-x64-Setup.exe"],
  ["macos", "CosmicFactory-macOS-4.1.5-arm64.dmg"],
  ["windows", "CosmicVLLM-Windows-4.1.5-x64-Setup.exe"],
  ["macos", "CosmicVLLM-macOS-4.1.5-arm64.dmg"],
]) {
  const url = "https://cosmicagi.cn/downloads/updates/" + filename;
  const preview = { version: "4.1.5", filename, sha256: digest, url };
  const info = { ...release, has_update: false, edition, manual_update: preview };
  test(edition + " · official manual link only", () => {
    assert.equal(manualDownload(info, edition)?.url, url);
    const cn = url.replace("cosmicagi.cn", "xn--api-o99fw79b.com");
    assert.equal(manualDownload({ ...info, manual_update: { ...preview, url: cn } }, edition)?.url, cn);
    assert.equal(manualDownload(info, "linux"), null);
    assert.equal(manualDownload({ ...info, offline: true }, edition), null);
    assert.equal(readyInstaller(info, ready), null);
  });
  for (const [title, override] of [
    ["non-HTTPS", { url: url.replace("https:", "http:") }],
    ["untrusted host", { url: url.replace("cosmicagi.cn", "cosmicagi.cn.invalid") }],
    ["query", { url: url + "?redirect=a" }], ["credentials", { url: url.replace("//", "//user@") }],
    ["filename", { filename: "../other.exe" }], ["digest", { sha256: "f" }],
    ["version", { version: "4.1.6" }], ["broken URL", { url: "malformed" }],
  ]) test(edition + " · hide invalid preview with " + title, () => {
    assert.equal(manualDownload({ ...info, manual_update: { ...preview, ...override } }, edition), null);
  });
}
