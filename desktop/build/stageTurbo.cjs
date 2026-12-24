"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");

// Keep the Linux wheel out of Windows and macOS resources. Never execute
// target code during a cross-build. Runtime verifies this pin again.
const file = "freetoken-0.2.5-cp312-cp312-manylinux_2_27_x86_64.whl";
const sha = "bdb0dc434e6bb62f2c731df9af63e24145c65c5b350f2617241b7c1250cab39f";
function stageTurbo(appOutDir) {
  const root = fs.realpathSync(appOutDir);
  const output = path.join(root, "resources", "scripts", "runtime-wheels");
  if (!fs.realpathSync(path.dirname(output)).startsWith(root + path.sep)) throw Error("Invalid resources path");
  const src = path.join(__dirname, "linux-wheels", file);
  const data = fs.readFileSync(src);
  if (createHash("sha256").update(data).digest("hex") !== sha) throw Error("Cosmic Turbo runtime package digest mismatch");
  fs.mkdirSync(output, {recursive:true});
  if (fs.realpathSync(output) !== output) throw Error("Invalid wheel destination");
  const dst = path.join(output, file);
  if (fs.existsSync(dst)) {
    if (!fs.lstatSync(dst).isFile() || !fs.readFileSync(dst).equals(data)) throw Error("Unexpected wheel in output");
  } else fs.writeFileSync(dst, data, {flag:"wx", mode:0o644});
  return dst;
}
module.exports = { stageTurbo };
