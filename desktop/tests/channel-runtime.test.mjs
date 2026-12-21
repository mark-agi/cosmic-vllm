import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { stageChannelRuntime } from "../build/channelRuntime.cjs";

const wheels = process.env.COSMIC_CHANNEL_WHEELHOUSE;

function fixture(t, platform) {
  const appOutDir = fs.mkdtempSync(path.join(os.tmpdir(), "factory-runtime-"));
  t.after(() => fs.rmSync(appOutDir, {recursive: true, force: true}));
  const context = { appOutDir, electronPlatformName: platform, packager: {appInfo: {productFilename: "QA Factory"}} };
  const site = path.join(appOutDir, platform === "darwin" ? "QA Factory.app/Contents/Resources" : "resources",
    "py-runtime", platform === "win32" ? "Lib" : "lib/python3.12", "site-packages");
  fs.mkdirSync(path.join(site, "httpx"), {recursive: true});
  fs.writeFileSync(path.join(site, "httpx", "__init__.py"), "# preserve");
  fs.mkdirSync(path.join(site, "h2-1.0.0.dist-info"));
  fs.mkdirSync(path.join(site, "h2-tools"));
  return {context, site};
}

test("never creates a runtime when the packaged HTTPX dependency is missing", (t) => {
  const {context, site} = fixture(t, "darwin");
  fs.unlinkSync(path.join(site, "httpx", "__init__.py"));
  assert.throws(() => stageChannelRuntime(context), /bundled HTTPX/);
});

test("a runtime symlink cannot point at the host's cache", {skip: process.platform === "win32"}, t => {
  const {context, site} = fixture(t, "linux");
  const other = fixture(t, "linux");
  fs.renameSync(site, site + "-old");
  fs.symlinkSync(other.site, site);
  assert.throws(() => stageChannelRuntime(context), /bundled HTTPX/);
  assert.ok(fs.existsSync(path.join(other.site, "h2-1.0.0.dist-info")));
});

for (const platform of ["darwin", "linux", "win32"]) {
  test("stage pinned pure Python wheels in the " + platform + " layout", {skip: !wheels}, (t) => {
    const {context, site} = fixture(t, platform);
    stageChannelRuntime(context);
    if (platform === "darwin") stageChannelRuntime(context);
    assert.equal(fs.readFileSync(path.join(site, "httpx", "__init__.py"), "utf8"), "# preserve");
    assert.ok(fs.existsSync(path.join(site,"h2-tools")));
    assert.ok(!fs.existsSync(path.join(site, "h2-1.0.0.dist-info")));
    for (const name of ["h2", "hpack", "hyperframe"]) {
      assert.ok(fs.existsSync(path.join(site, name, "__init__.py")));
      const meta = fs.readdirSync(site).filter(s => s.startsWith(name+"-") && s.endsWith(".dist-info"));
      assert.equal(meta.length, 1);
      assert.ok(fs.existsSync(path.join(site, meta[0], "METADATA")));
      assert.ok(fs.readdirSync(path.join(site, meta[0])).some(s => /^license/i.test(s)));
    }
    assert.ok(!fs.readdirSync(context.appOutDir).some(file => file.startsWith(".channel-")));
  });
}

test("reject a damaged offline wheel and preserve the original runtime", {skip: !wheels}, (t) => {
  const {context, site} = fixture(t, "linux");
  const local = fs.mkdtempSync(path.join(context.appOutDir, "wheels-"));
  for (const wheel of fs.readdirSync(wheels).filter(s => s.endsWith("-py3-none-any.whl"))) {
    fs.copyFileSync(path.join(wheels, wheel), path.join(local, wheel));
    if (wheel.startsWith("hyperframe-")) fs.appendFileSync(path.join(local, wheel), "test-damage");
  }
  process.env.COSMIC_CHANNEL_WHEELHOUSE = local;
  t.after(() => {process.env.COSMIC_CHANNEL_WHEELHOUSE = wheels;});
  assert.throws(() => stageChannelRuntime(context), /Command failed/);
  assert.ok(fs.existsSync(path.join(site, "h2-1.0.0.dist-info")));
  assert.ok(!fs.existsSync(path.join(site, "hpack")));
  assert.ok(!fs.readdirSync(context.appOutDir).some(file => file.startsWith(".channel-")));
});
