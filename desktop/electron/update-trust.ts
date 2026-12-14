import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, lstatSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";

const execute = promisify(execFile);

export async function verifyFile(path: string, expected: string) {
  if (!lstatSync(path).isFile() || !/^[0-9a-f]{64}$/.test(expected)) throw new Error("无法核验更新文件");
  const hash = createHash("sha256");
  for await (const bytes of createReadStream(path)) hash.update(bytes);
  if (hash.digest("hex") !== expected) throw new Error("SHA-256 复验失败，请重新下载");
}

export async function verifyWindowsPublisher(path: string) {
  const script = [
    "$ErrorActionPreference = 'Stop'",
    "$current = Get-AuthenticodeSignature -LiteralPath $env:COSMIC_CURRENT_EXE",
    "$next = Get-AuthenticodeSignature -LiteralPath $env:COSMIC_INSTALLER",
    "if ($current.Status -ne 'Valid' -or $next.Status -ne 'Valid' -or !$next.TimeStamperCertificate) {exit 2}",
    "if (!$current.SignerCertificate -or !$next.SignerCertificate -or $current.SignerCertificate.Subject -cne $next.SignerCertificate.Subject) {exit 3}",
  ].join("\n");
  const ps = join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  try {
    await execute(ps, ["-NoProfile", "-NonInteractive", "-Command", script], {
      env: { ...process.env, COSMIC_INSTALLER: path, COSMIC_CURRENT_EXE: process.execPath },
      timeout: 60000,
    });
  } catch {
    throw new Error("安装包签名、时间戳或发布者未通过系统验证，已停止更新");
  }
}

export async function verifyMacPublisher(dmg: string, currentApp: string) {
  try {
    const { stderr } = await execute("/usr/bin/codesign", ["-dv", "--verbose=4", currentApp]);
    const team = stderr.match(/^TeamIdentifier=([A-Z0-9]{10})$/m)?.[1];
    if (!team) throw new Error("缺少有效团队标识");
    const requirement = 'anchor apple generic and certificate leaf[subject.OU] = "' + team + '" and certificate leaf[field.1.2.840.113635.100.6.1.13] exists';
    await execute("/usr/bin/codesign", ["--verify", "--strict", "-R", requirement, dmg], { timeout: 90000 });
    await execute("/usr/sbin/spctl", ["--assess", "--type", "open", "--context", "context:primary-signature", dmg], { timeout: 90000 });
    return requirement;
  } catch {
    throw new Error("磁盘映像未通过 Apple 分发签名、团队或系统验证，已停止更新");
  }
}
